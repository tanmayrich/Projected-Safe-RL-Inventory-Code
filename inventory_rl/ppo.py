from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class RolloutBatch:
    flat_obs: torch.Tensor
    demand_hist: torch.Tensor
    node_feats: torch.Tensor
    actions: torch.Tensor
    logprobs: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    values: torch.Tensor
    next_values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


class RolloutBuffer:
    def __init__(self):
        self.flat_obs = []
        self.demand_hist = []
        self.node_feats = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.dones = []
        self.values = []
        self.next_values = []

    def add(self, flat_obs, demand_hist, node_feats, action, logprob, reward, done, value, next_value):
        self.flat_obs.append(np.asarray(flat_obs, dtype=np.float32))
        self.demand_hist.append(np.asarray(demand_hist, dtype=np.float32))
        self.node_feats.append(np.asarray(node_feats, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.logprobs.append(np.asarray(logprob, dtype=np.float32))
        self.rewards.append(float(reward))
        self.dones.append(float(done))
        self.values.append(float(value))
        self.next_values.append(float(next_value))

    def compute(self, gamma: float, gae_lambda: float, device: str = "cpu") -> RolloutBatch:
        rewards = np.asarray(self.rewards, dtype=np.float32)
        dones = np.asarray(self.dones, dtype=np.float32)
        values = np.asarray(self.values, dtype=np.float32)
        next_values = np.asarray(self.next_values, dtype=np.float32)

        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * next_values[t] * (1.0 - dones[t]) - values[t]
            gae = delta + gamma * gae_lambda * (1.0 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + values

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return RolloutBatch(
            flat_obs=torch.tensor(np.asarray(self.flat_obs), dtype=torch.float32, device=device),
            demand_hist=torch.tensor(np.asarray(self.demand_hist), dtype=torch.float32, device=device),
            node_feats=torch.tensor(np.asarray(self.node_feats), dtype=torch.float32, device=device),
            actions=torch.tensor(np.asarray(self.actions), dtype=torch.float32, device=device),
            logprobs=torch.tensor(np.asarray(self.logprobs), dtype=torch.float32, device=device),
            rewards=torch.tensor(rewards, dtype=torch.float32, device=device),
            dones=torch.tensor(dones, dtype=torch.float32, device=device),
            values=torch.tensor(values, dtype=torch.float32, device=device),
            next_values=torch.tensor(next_values, dtype=torch.float32, device=device),
            advantages=torch.tensor(advantages, dtype=torch.float32, device=device),
            returns=torch.tensor(returns, dtype=torch.float32, device=device),
        )


def iterate_minibatches(batch_size: int, total_size: int):
    idx = np.arange(total_size)
    np.random.shuffle(idx)
    for start in range(0, total_size, batch_size):
        yield idx[start:start + batch_size]
