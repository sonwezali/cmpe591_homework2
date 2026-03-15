import os
import numpy as np
import random
import matplotlib.pyplot as plt
from collections import namedtuple, deque
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from homework2 import Hw2Env

plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14,
                      "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})

config = {
    "gamma": 0.99,
    "epsilon": 0.9,
    "eps_decay_period": 2500,
    "min_epsilon": 0.05,
    "learning_rate": 0.0001,
    "batch_size": 128,
    "update_freq": 4,
    "tau": 0.005,
    "buffer_length": 20000,
    "n_actions": 8,
    "episode_num": 2500,
}

device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "cpu"
)

Transition = namedtuple("Transition", ("state", "action", "next_state", "reward"))

class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

class DQN_MLP(nn.Module):
    def __init__(self, n_actions, input_dim=6):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.ln1 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, 256)
        self.ln2 = nn.LayerNorm(256)
        self.fc3 = nn.Linear(256, 128)
        self.ln3 = nn.LayerNorm(128)
        self.fc4 = nn.Linear(128, n_actions)

    def forward(self, x):
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        x = F.relu(self.ln3(self.fc3(x)))
        x = self.fc4(x)
        return x

env = Hw2Env(n_actions=config["n_actions"], render_mode="offscreen")

def get_state(env_instance):
    return torch.tensor(env_instance.high_level_state(), dtype=torch.float32, device=device).unsqueeze(0)

policy_net = DQN_MLP(config["n_actions"]).to(device)
target_net = DQN_MLP(config["n_actions"]).to(device)
target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.AdamW(policy_net.parameters(), lr=config["learning_rate"], amsgrad=True)
memory = ReplayMemory(config["buffer_length"])

steps_done = 0

def select_action(state, episode):
    sample = random.random()
    # Linear decay over episodes
    eps_threshold = max(config["min_epsilon"],
                        config["epsilon"] - (config["epsilon"] - config["min_epsilon"]) * (episode / config["eps_decay_period"]))
    if sample > eps_threshold:
        with torch.no_grad():
            return policy_net(state).max(1).indices.view(1, 1)
    else:
        return torch.tensor([[random.randint(0, config["n_actions"] - 1)]], device=device, dtype=torch.long)

episode_losses = []

def plot_rewards(show_result=False):
    plt.figure(1)
    plt.clf()
    rewards = torch.tensor(episode_rewards, dtype=torch.float)
    plt.title("Result" if show_result else "Training...")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.plot(rewards.numpy(), alpha=0.3, label="Episode reward")
    if len(rewards) >= 50:
        means = rewards.unfold(0, 50, 1).mean(1).view(-1)
        means = torch.cat((torch.zeros(49), means))
        plt.plot(means.numpy(), label="Avg50")
    plt.legend()
    plt.tight_layout()

def plot_rps(show_result=False):
    plt.figure(2)
    plt.clf()
    rps = torch.tensor(episode_rps, dtype=torch.float)
    plt.title("Result" if show_result else "Training...")
    plt.xlabel("Episode")
    plt.ylabel("Reward Per Step (RPS)")
    plt.plot(rps.numpy(), alpha=0.3, label="Episode RPS")
    if len(rps) >= 50:
        means = rps.unfold(0, 50, 1).mean(1).view(-1)
        means = torch.cat((torch.zeros(49), means))
        plt.plot(means.numpy(), label="Avg50")
    plt.legend()
    plt.tight_layout()

def train():
    if len(memory) < config["batch_size"]:
        return  # memory does not contain enough samples
    replays = memory.sample(config["batch_size"])
    # The below line is a bit complicated. However, what it does is
    # firstly, unpacking the replays via `*` and then zipping their
    # elements. Hence, creating:
    # (all_state, all_action, all_next_state, all_reward)
    batch = Transition(*zip(*replays))

    non_final_state_mask = torch.tensor([s is not None for s in batch.next_state], device=device, dtype=torch.bool)
    non_final_next_state = torch.cat([s for s in batch.next_state if s is not None])
    state_batch  = torch.cat(batch.state)
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)

    Q_values = policy_net(state_batch).gather(1, action_batch)  # Return only the taken actions

    next_state_values = torch.zeros(config["batch_size"], device=device)
    with torch.no_grad():  # Do not update the target net
        # Use policy_net to select action and target_net to evaluate
        policy_max = policy_net(non_final_next_state).max(1).indices
        next_state_values[non_final_state_mask] = target_net(non_final_next_state).gather(1, policy_max.unsqueeze(1)).squeeze(1)
    expected_Q_values = (config["gamma"] * next_state_values) + reward_batch

    criterion = nn.SmoothL1Loss()  # Huber Loss with delta = 1
    loss      = criterion(Q_values, expected_Q_values.unsqueeze(1))

    optimizer.zero_grad()
    loss.backward()

    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 50)  # Grad clipping to prevent grad explosion
    optimizer.step()

    # Soft update
    with torch.no_grad():
        for target_param, policy_param in zip(target_net.parameters(), policy_net.parameters()):
            target_param.data.copy_(config["tau"] * policy_param.data + (1.0 - config["tau"]) * target_param.data)

    return loss.item()

episode_rewards = []
episode_steps_list = []
episode_rps = []

for episode in tqdm(range(config["episode_num"]), desc="Training"):
    env.reset()
    state = get_state(env)
    done = False
    episode_return = 0.0
    episode_steps = 0
    episode_loss_sum = 0.0
    episode_train_count = 0

    while not done:
        action = select_action(state, episode)

        next_state_raw, reward, is_terminal, is_truncated = env.step(action.item())
        done = is_terminal or is_truncated

        reward_tensor = torch.tensor([reward], device=device)

        if is_terminal:
            next_state = None
        else:
            next_state = get_state(env)

        memory.push(state, action, next_state, reward_tensor)
        state = next_state

        if steps_done % config["update_freq"] == 0:
            loss = train()
            if loss is not None:
                episode_loss_sum += loss
                episode_train_count += 1

        steps_done += 1
        episode_return += reward
        episode_steps += 1

    avg_loss = episode_loss_sum / episode_train_count if episode_train_count > 0 else 0.0
    episode_losses.append(avg_loss)
    episode_rewards.append(episode_return)
    episode_steps_list.append(episode_steps)
    rps = episode_return / episode_steps if episode_steps > 0 else 0.0
    episode_rps.append(rps)

    if len(episode_rewards) >= 50:
        running_avg = np.mean(episode_rewards[-50:])
    else:
        running_avg = np.mean(episode_rewards)

    plot_rewards()
    plot_rps()
    tqdm.write(f"Episode={episode}, reward={episode_return:.4f}, avg50={running_avg:.4f}, loss={avg_loss:.4f}, rps={rps:.4f}")

plot_rewards(show_result=True)
plot_rps(show_result=True)
plt.ioff()
plt.show()

os.makedirs("models", exist_ok=True)
torch.save(policy_net.state_dict(), "models/model.pth")
print("Model saved to models/model.pth")

# # Final episode with GUI (I removed this for submission. I wanted to see how they perform finally)
# env_gui = Hw2Env(n_actions=config["n_actions"], render_mode="gui")
# env_gui.reset()
# state = get_state(env_gui)
# done = False
# 
# while not done:
#     with torch.no_grad():
#         action = policy_net(state).max(1).indices.view(1, 1)
#     next_state_raw, reward, is_terminal, is_truncated = env_gui.step(action.item())
#     done = is_terminal or is_truncated
#     if not done:
#         state = get_state(env_gui)
