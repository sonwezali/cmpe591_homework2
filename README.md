# CmpE591 - Homework 2

I implemented a Double DQN for the homework. The networks are 4-layer MLPs (6 -> 256 -> 256 -> 128 -> 8) with LayerNorm and ReLU activations. All runs train for 2500 episodes.

Three configurations are compared below. Parameters that differ from the base (using the parameters shared on Moodle) run are marked in **bold**.

| Parameter | Base | Eps Decay 2500 | Buffer Length 20000 |
|---|---|---|---|
| `eps_decay_period` | 10000 | **2500** | **2500** |
| `buffer_length` | 10000 | 10000 | **20000** |
| `gamma` | 0.99 | 0.99 | 0.99 |
| `epsilon` | 0.9 | 0.9 | 0.9 |
| `min_epsilon` | 0.05 | 0.05 | 0.05 |
| `learning_rate` | 0.0001 | 0.0001 | 0.0001 |
| `batch_size` | 128 | 128 | 128 |
| `update_freq` | 4 | 4 | 4 |

---

## Agent 1: Base Configuration

### Results

<img src="imgs/reward_episode_base.png" width="100%"/>

<img src="imgs/rps_episode_base.png" width="100%"/>

The base agent learns too slowly. The Avg50 (moving average over the last 50 episodes) reward is around **5-10** and the Avg50 RPS stays around **0.10-0.18** throughout training. Individual episodes occasionally spike to 25-40, but the average remains low. There is a very gradual upward trend visible toward the end of training, but the agent has not converged within 2500 episodes.

### Discussion

I think that the primary bottleneck in this configuration is the slow epsilon decay. With `eps_decay_period=10000`, but only 2500 training episodes, epsilon only decays from 0.9 to roughly 0.69 by the end of training. This means the agent is still taking random actions 69% of the time at episode 2500. The agent never gets the chance to exploit, resulting in low average returns despite its Q-network likely having learned useful value estimates.

---

## Agent 2: Faster Epsilon Decay

**Changed parameter:** `eps_decay_period`: 10000 -> **2500**

| eps_decay_period | buffer_length |
|---|---|
| **2500** | 10000 |

### Results

<img src="imgs/reward_episode_eps_decay_2500.png" width="100%"/>

<img src="imgs/rps_episode_eps_decay_2500.png" width="100%"/>

Performance improves drastically. The Avg50 reward climbs steadily throughout training, reaching approximately **28-30** by episode 2500. The Avg50 RPS rises from ~0.1 to approximately **0.50-0.60**. Both curves illustrate a consistent upward trend that has not yet fully plateaued, suggesting the agent could benefit from additional training. However, due to weakness of my hardware I decided not to exceed 2500 steps.

### Discussion

Matching the decay period to the total number of episodes ensures that epsilon reaches `min_epsilon=0.05` right at the end of training. This allows the agent to transition smoothly from exploration to exploitation over the full training. In the early episodes, the agent still explores broadly, by mid-training, it begins to rely more on its learned Q-values, and by the final episodes, it is almost fully greedy. This transition should be what drives improvement curve seen in the plots.

---

## Agent 3: Faster Epsilon Decay + Larger Replay Buffer

**Changed parameters:** `eps_decay_period`: 10000 -> **2500**, `buffer_length`: 10000 -> **20000**

| eps_decay_period | buffer_length |
|---|---|
| **2500** | **20000** |

### Results

<img src="imgs/reward_episode_buffer_length_20000.png" width="100%"/>

<img src="imgs/rps_episode_buffer_length_20000.png" width="100%"/>

I thought that a replay buffer with length of 10,000 might be small for 125,000 steps (2500 episodes * 50 steps/episode). This agent performs similar to Agent 2, with the Avg50 reward reaching approximately **28-31** and Avg50 RPS reaching **0.50-0.60** by the end of training. The learning curve is very similar in shape. Toward the final episodes, there may be a marginal improvement over Run 2, but the difference is small.

### Discussion

Doubling the replay buffer from 10,000 to 20,000 provides a larger pool of past transitions for sampling, providing a decrease in correlation between training samples, which can stabilize learning. However, the effect here is modest compared to the epsilon decay change. I am not sure if this indicates that even a buffer of 10,000 is enough for this configuration or even a buffer of 20,000 is not enough to see an improvement. This needs further research and at least 2 more runs.

## Note on Reward and Learned Behavior

The environment's reward function is defined as:

$$r = \frac{1}{\max(100 \cdot \lVert \mathbf{p}_{ee} - \mathbf{p}_{obj} \rVert, \; 1)} + \frac{1}{\max(100 \cdot \lVert \mathbf{p}_{obj} - \mathbf{p}_{goal} \rVert, \; 1)}$$

The first term rewards the end-effector for being close to the object, and the second term rewards the object for being close to the goal. Although both terms are present, the agent primarily learns to maximize the first term by staying near the object, without learning to push it toward the goal. This is likely because the first term is much easier to optimize: the agent has direct control over its end-effector position, whereas moving the object toward the goal requires a sequence of actions. As a result, the agents' behaviors are not satisfactory although the agent appears to have learned a policy.

A potential improvement would be to weight the object-to-goal term more heavily, so that pushing the object toward the goal is more strongly favored over simply staying near it. This could encourage the agent to learn the more difficult but task-relevant manipulation behavior.
