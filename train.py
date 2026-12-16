from __future__ import annotations

import argparse
from pathlib import Path
import yaml
import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.optim import Adam

from inventory_rl.env import MultiEchelonInventoryEnv
from inventory_rl.models import ActorCritic
from inventory_rl.ppo import RolloutBuffer, iterate_minibatches
from inventory_rl.utils import set_seed, ensure_dir


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config_base.yaml")
    return parser.parse_args()


def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def tensorize_obs(obs: dict, device: str):
    flat = torch.tensor(obs["flat"], dtype=torch.float32, device=device).unsqueeze(0)
    hist = torch.tensor(obs["customer_demand_hist"], dtype=torch.float32, device=device).unsqueeze(0)
    nodes = torch.tensor(obs["node_features"], dtype=torch.float32, device=device).unsqueeze(0)
    return flat, hist, nodes


def main():
    args = parse_args()
    cfg = load_cfg(args.config)
    set_seed(int(cfg["seed"]))

    device = str(cfg["train"].get("device", "cpu"))
    out_dir = ensure_dir(Path("outputs") / cfg["experiment_name"])

    env = MultiEchelonInventoryEnv(cfg["env"], seed=int(cfg["seed"]))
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
    ).to(device)

    actor_params = list(model.obs_mlp.parameters()) + list(model.alpha_head.parameters()) + list(model.beta_head.parameters())
    if model.transformer is not None:
        actor_params += list(model.transformer.parameters())

    actor_opt = Adam(actor_params, lr=float(cfg["train"]["actor_lr"]))
    critic_opt = Adam(model.critic.parameters(), lr=float(cfg["train"]["critic_lr"]))

    rollout_steps = int(cfg["train"]["rollout_steps"])
    total_updates = int(cfg["train"]["total_updates"])
    gamma = float(cfg["train"]["gamma"])
    gae_lambda = float(cfg["train"]["gae_lambda"])
    clip_ratio = float(cfg["train"]["clip_ratio"])
    train_epochs = int(cfg["train"]["train_epochs"])
    minibatch_size = int(cfg["train"]["minibatch_size"])
    entropy_coef = float(cfg["train"]["entropy_coef"])
    value_coef = float(cfg["train"]["value_coef"])
    max_grad_norm = float(cfg["train"]["max_grad_norm"])
    save_every = int(cfg["train"]["save_every"])

    metrics = []
    obs, info = env.reset(seed=int(cfg["seed"]))
    episode_count = 0

    for update in range(1, total_updates + 1):
        buffer = RolloutBuffer()
        completed_episode_infos = []

        for _ in range(rollout_steps):
            flat_t, hist_t, node_t = tensorize_obs(obs, device)
            with torch.no_grad():
                action_t, logprob_t, _ = model.act(flat_t, hist_t, max_order=env.max_order)
                value_t = model.value(node_t)

            action_np = action_t.squeeze(0).cpu().numpy()
            next_obs, reward, done, step_info = env.step(action_np)

            with torch.no_grad():
                next_flat_t, next_hist_t, next_node_t = tensorize_obs(next_obs, device)
                next_value_t = model.value(next_node_t)
                if done:
                    next_value_t[:] = 0.0

            buffer.add(
                flat_obs=obs["flat"],
                demand_hist=obs["customer_demand_hist"],
                node_feats=obs["node_features"],
                action=action_np,
                logprob=logprob_t.cpu().numpy(),
                reward=reward,
                done=done,
                value=value_t.item(),
                next_value=next_value_t.item(),
            )

            obs = next_obs
            if done:
                episode_count += 1
                completed_episode_infos.append(step_info)
                env.update_service_penalty(step_info["episode_fill_rate"])
                obs, _ = env.reset(seed=int(cfg["seed"]) + episode_count)

        batch = buffer.compute(gamma=gamma, gae_lambda=gae_lambda, device=device)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_minibatches = 0

        n = batch.flat_obs.shape[0]
        for _ in range(train_epochs):
            for idx in iterate_minibatches(minibatch_size, n):
                idx_t = torch.tensor(idx, dtype=torch.long, device=device)
                mb_flat = batch.flat_obs[idx_t]
                mb_hist = batch.demand_hist[idx_t]
                mb_nodes = batch.node_feats[idx_t]
                mb_actions = batch.actions[idx_t]
                mb_old_logp = batch.logprobs[idx_t]
                mb_adv = batch.advantages[idx_t]
                mb_ret = batch.returns[idx_t]

                new_logp, entropy = model.evaluate_actions(mb_flat, mb_hist, mb_actions, max_order=env.max_order)
                ratio = torch.exp(new_logp - mb_old_logp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * mb_adv
                actor_loss = -torch.mean(torch.min(surr1, surr2)) - entropy_coef * torch.mean(entropy)

                values = model.value(mb_nodes)
                critic_loss = value_coef * torch.mean((mb_ret - values) ** 2)

                actor_opt.zero_grad()
                actor_loss.backward(retain_graph=True)
                nn.utils.clip_grad_norm_(actor_params, max_grad_norm)
                actor_opt.step()

                critic_opt.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(model.critic.parameters(), max_grad_norm)
                critic_opt.step()

                total_actor_loss += float(actor_loss.item())
                total_critic_loss += float(critic_loss.item())
                total_entropy += float(torch.mean(entropy).item())
                total_minibatches += 1

        if completed_episode_infos:
            mean_episode_reward = float(np.mean([x["episode_reward"] for x in completed_episode_infos]))
            mean_fill_rate = float(np.mean([x["episode_fill_rate"] for x in completed_episode_infos]))
            mean_capacity_viol = float(np.mean([x["episode_capacity_violations"] for x in completed_episode_infos]))
        else:
            mean_episode_reward = np.nan
            mean_fill_rate = np.nan
            mean_capacity_viol = np.nan

        row = {
            "update": update,
            "episodes_completed": episode_count,
            "mean_episode_reward": mean_episode_reward,
            "mean_fill_rate": mean_fill_rate,
            "mean_capacity_violations": mean_capacity_viol,
            "service_penalty": env.service_penalty,
            "actor_loss": total_actor_loss / max(1, total_minibatches),
            "critic_loss": total_critic_loss / max(1, total_minibatches),
            "entropy": total_entropy / max(1, total_minibatches),
        }
        metrics.append(row)
        print(
            f"update={update:03d} | reward={row['mean_episode_reward']:.3f} | "
            f"fill={row['mean_fill_rate']:.3f} | viol={row['mean_capacity_violations']:.3f} | "
            f"lambda={row['service_penalty']:.3f}"
        )

        pd.DataFrame(metrics).to_csv(out_dir / "training_metrics.csv", index=False)
        if update % save_every == 0:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "update": update,
                    "service_penalty": env.service_penalty,
                },
                out_dir / f"model_update_{update}.pt",
            )

    final_path = out_dir / "final_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "update": total_updates,
            "service_penalty": env.service_penalty,
        },
        final_path,
    )
    print(f"Saved final model to: {final_path}")


if __name__ == "__main__":
    main()
