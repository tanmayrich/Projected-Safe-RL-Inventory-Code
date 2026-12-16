from __future__ import annotations

import yaml
import torch

from inventory_rl.env import MultiEchelonInventoryEnv
from inventory_rl.models import ActorCritic
from inventory_rl.utils import set_seed


with open("config_base.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

set_seed(int(cfg["seed"]))
env = MultiEchelonInventoryEnv(cfg["env"], seed=int(cfg["seed"]))
obs, _ = env.reset(seed=int(cfg["seed"]))

model = ActorCritic(
    obs_dim=env.obs_dim,
    action_dim=env.N,
    num_nodes=env.N,
    node_feat_dim=env.node_feat_dim,
    actor_hidden=int(cfg["model"]["actor_hidden"]),
    critic_hidden=int(cfg["model"]["critic_hidden"]),
    use_transformer=bool(cfg["model"]["use_transformer"]),
    transformer_d_model=int(cfg["model"]["transformer_d_model"]),
    transformer_nhead=int(cfg["model"]["transformer_nhead"]),
    transformer_layers=int(cfg["model"]["transformer_layers"]),
    gnn_hidden=int(cfg["model"]["gnn_hidden"]),
    history_len=env.history_len,
)

flat = torch.tensor(obs["flat"], dtype=torch.float32).unsqueeze(0)
hist = torch.tensor(obs["customer_demand_hist"], dtype=torch.float32).unsqueeze(0)
nodes = torch.tensor(obs["node_features"], dtype=torch.float32).unsqueeze(0)

action, logprob, entropy = model.act(flat, hist, max_order=env.max_order)
value = model.value(nodes)
next_obs, reward, done, info = env.step(action.squeeze(0).detach().numpy())

print("Smoke test passed")
print("Action shape:", tuple(action.shape))
print("Value shape:", tuple(value.shape))
print("Reward:", reward)
print("Done:", done)
print("Fill rate:", info["fill_rate"])
