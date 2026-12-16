from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta


class DemandTransformer(nn.Module):
    def __init__(self, history_len: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.history_len = history_len
        self.d_model = d_model
        self.input_proj = nn.Linear(1, d_model)
        self.pos = nn.Parameter(torch.zeros(history_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, hist: torch.Tensor) -> torch.Tensor:
        # hist: [B, H]
        x = hist.unsqueeze(-1)               # [B, H, 1]
        x = self.input_proj(x)               # [B, H, D]
        x = x + self.pos.unsqueeze(0)        # [B, H, D]
        z = self.encoder(x)                  # [B, H, D]
        return z[:, -1, :]                   # [B, D]


class ChainGNNCritic(nn.Module):
    def __init__(self, num_nodes: int, node_feat_dim: int, hidden: int = 64):
        super().__init__()
        self.num_nodes = num_nodes
        self.self1 = nn.Linear(node_feat_dim, hidden)
        self.nei1 = nn.Linear(node_feat_dim, hidden)
        self.self2 = nn.Linear(hidden, hidden)
        self.nei2 = nn.Linear(hidden, hidden)
        self.value_head = nn.Linear(hidden, 1)

    def _neighbor_sum(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        left = torch.zeros_like(x)
        right = torch.zeros_like(x)
        left[:, 1:, :] = x[:, :-1, :]
        right[:, :-1, :] = x[:, 1:, :]
        return left + right

    def forward(self, node_feats: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.self1(node_feats) + self.nei1(self._neighbor_sum(node_feats)))
        h = torch.relu(self.self2(h) + self.nei2(self._neighbor_sum(h)))
        g = h.mean(dim=1)
        return self.value_head(g).squeeze(-1)


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_nodes: int,
        node_feat_dim: int,
        actor_hidden: int = 128,
        critic_hidden: int = 128,
        use_transformer: bool = True,
        transformer_d_model: int = 64,
        transformer_nhead: int = 4,
        transformer_layers: int = 2,
        gnn_hidden: int = 64,
        history_len: int = 16,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.use_transformer = use_transformer

        self.obs_mlp = nn.Sequential(
            nn.Linear(obs_dim, actor_hidden),
            nn.ReLU(),
            nn.Linear(actor_hidden, actor_hidden),
            nn.ReLU(),
        )

        if use_transformer:
            self.transformer = DemandTransformer(
                history_len=history_len,
                d_model=transformer_d_model,
                nhead=transformer_nhead,
                num_layers=transformer_layers,
            )
            policy_in = actor_hidden + transformer_d_model
        else:
            self.transformer = None
            policy_in = actor_hidden + history_len

        self.alpha_head = nn.Sequential(
            nn.Linear(policy_in, actor_hidden),
            nn.ReLU(),
            nn.Linear(actor_hidden, action_dim),
        )
        self.beta_head = nn.Sequential(
            nn.Linear(policy_in, actor_hidden),
            nn.ReLU(),
            nn.Linear(actor_hidden, action_dim),
        )

        self.critic = ChainGNNCritic(num_nodes=num_nodes, node_feat_dim=node_feat_dim, hidden=gnn_hidden)

    def policy_features(self, flat_obs: torch.Tensor, demand_hist: torch.Tensor) -> torch.Tensor:
        z_obs = self.obs_mlp(flat_obs)
        if self.transformer is not None:
            z_dem = self.transformer(demand_hist)
        else:
            z_dem = demand_hist
        return torch.cat([z_obs, z_dem], dim=-1)

    def action_dist(self, flat_obs: torch.Tensor, demand_hist: torch.Tensor) -> Beta:
        z = self.policy_features(flat_obs, demand_hist)
        alpha = F.softplus(self.alpha_head(z)) + 1.0
        beta = F.softplus(self.beta_head(z)) + 1.0
        return Beta(alpha, beta)

    def value(self, node_feats: torch.Tensor) -> torch.Tensor:
        return self.critic(node_feats)

    def act(self, flat_obs: torch.Tensor, demand_hist: torch.Tensor, max_order: float):
        dist = self.action_dist(flat_obs, demand_hist)
        raw = dist.rsample()                               # [B, A] in (0,1)
        action = raw * max_order
        logprob = dist.log_prob(raw).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, logprob, entropy

    def evaluate_actions(self, flat_obs: torch.Tensor, demand_hist: torch.Tensor, actions: torch.Tensor, max_order: float):
        dist = self.action_dist(flat_obs, demand_hist)
        scaled = torch.clamp(actions / max_order, 1e-6, 1.0 - 1e-6)
        logprob = dist.log_prob(scaled).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return logprob, entropy
