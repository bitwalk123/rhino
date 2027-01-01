import random
import time
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro

import envs  # "MyTradingEnv-MA3-VWAP-v0" を Gymnasium に登録
from utils_dqn_ma3_vwap import MaskedReplayBuffer, QNetwork, load_datasets


@dataclass
class Args:
    exp_name: str = "dqn_my_trading"
    env_id: str = "MyTradingEnv-MA3-VWAP-v0"
    seed: int = 42
    cuda: bool = True
    data_dir: str = "data"
    train_ratio: float = 0.8
    save_path: str = "models/dqn_my_trading.pt"

    total_timesteps: int = 1_500_000
    learning_rate: float = 3e-4
    buffer_size: int = 200_000
    event_buffer_size: int = 20_000
    event_batch_ratio: float = 0.25
    gamma: float = 0.99
    tau: float = 1.0
    target_network_frequency: int = 1000
    batch_size: int = 256
    start_e: float = 1.0
    end_e: float = 0.02
    exploration_fraction: float = 0.4
    learning_starts: int = 10_000
    train_frequency: int = 4
    eval_interval: int = 100_000


def linear_schedule(start_e: float, end_e: float, duration: int, t: int) -> float:
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


@torch.no_grad()
def evaluate_datasets(
    env: gym.Env,
    q_network: QNetwork,
    datasets: list[tuple[str, pd.DataFrame]],
    device: torch.device,
) -> dict[str, float]:
    """与えられた全データセットで greedy 推論し、平均成績を返す"""
    q_network.eval()
    ep_rewards: list[float] = []
    hit_counts = 0
    miss_counts = 0
    waste_counts = 0

    for _, df in datasets:
        obs, info = env.reset(options={"df": df})
        done = False
        total_r = 0.0

        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            q_vals = q_network(obs_t).squeeze(0)
            mask_t = torch.as_tensor(info["action_mask"], dtype=torch.bool, device=device)
            masked_q = q_vals.masked_fill(~mask_t, -1e9)
            action = int(torch.argmax(masked_q).item())

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_r += reward

            if reward > 0.5:
                hit_counts += 1
            elif reward < -0.5:
                miss_counts += 1
            elif reward < -0.1:
                waste_counts += 1

        ep_rewards.append(total_r)

    q_network.train()
    n_days = len(datasets)
    return {
        "mean_reward": float(np.mean(ep_rewards)),
        "min_reward": float(np.min(ep_rewards)),
        "max_reward": float(np.max(ep_rewards)),
        "hits_per_day": hit_counts / n_days,
        "misses_per_day": miss_counts / n_days,
        "wastes_per_day": waste_counts / n_days,
    }


def main() -> None:
    args = tyro.cli(Args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    print(f"使用デバイス: {device} | 環境: {args.env_id}")

    train_datasets, test_datasets = load_datasets(args.data_dir, args.train_ratio)
    print(f"データ読み込み完了 | 訓練用: {len(train_datasets)} 日分 | 未知テスト用: {len(test_datasets)} 日分")

    env = gym.make(args.env_id)
    eval_env = gym.make(args.env_id)

    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(env.action_space.n)
    print(f"観測次元: {obs_dim} | 行動数: {action_dim}")

    q_network = QNetwork(obs_dim, action_dim).to(device)
    target_network = QNetwork(obs_dim, action_dim).to(device)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)

    rb = MaskedReplayBuffer(
        capacity=args.buffer_size,
        event_capacity=args.event_buffer_size,
        obs_dim=obs_dim,
        action_dim=action_dim,
        device=device,
    )

    train_idx = int(rng.integers(0, len(train_datasets)))
    current_name, current_df = train_datasets[train_idx]
    obs, info = env.reset(seed=args.seed, options={"df": current_df})

    episode_num = 0
    ep_reward = 0.0
    ep_hits = 0
    ep_misses = 0
    ep_wastes = 0
    recent_rewards: list[float] = []
    start_time = time.time()

    best_eval_reward = -float("inf")
    best_save_path = Path(args.save_path).with_name(
        f"{Path(args.save_path).stem}_best{Path(args.save_path).suffix}"
    )

    for global_step in range(1, args.total_timesteps + 1):
        epsilon = linear_schedule(
            args.start_e,
            args.end_e,
            int(args.exploration_fraction * args.total_timesteps),
            global_step,
        )

        mask = info["action_mask"]
        if rng.random() < epsilon:
            valid_actions = np.flatnonzero(mask)
            action = int(rng.choice(valid_actions))
        else:
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                q_values = q_network(obs_t).squeeze(0)
                mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device)
                masked_q_values = q_values.masked_fill(~mask_t, -1e9)
                action = int(torch.argmax(masked_q_values).item())

        next_obs, reward, terminated, truncated, next_info = env.step(action)
        done = terminated or truncated

        ep_reward += reward
        if reward > 0.5:
            ep_hits += 1
        elif reward < -0.5:
            ep_misses += 1
        elif reward < -0.1:
            ep_wastes += 1

        rb.add(
            obs=obs,
            next_obs=next_obs,
            action=action,
            reward=reward,
            done=done,
            next_mask=next_info["action_mask"],
        )

        obs = next_obs
        info = next_info

        if done:
            episode_num += 1
            recent_rewards.append(ep_reward)
            if len(recent_rewards) > 20:
                recent_rewards.pop(0)

            if episode_num % 10 == 0:
                sps = int(global_step / (time.time() - start_time))
                print(
                    f"[Step {global_step:7,d} | Ep {episode_num:3d} ({current_name})] "
                    f"直近20Ep平均報酬: {np.mean(recent_rewards):7.2f} | "
                    f"今回: {ep_reward:6.2f} (的中:{ep_hits} 見逃:{ep_misses} 無駄:{ep_wastes}) | "
                    f"eps: {epsilon:.3f} | SPS: {sps}"
                )

            train_idx = int(rng.integers(0, len(train_datasets)))
            current_name, current_df = train_datasets[train_idx]
            obs, info = env.reset(options={"df": current_df})
            ep_reward = 0.0
            ep_hits = 0
            ep_misses = 0
            ep_wastes = 0

        if global_step > args.learning_starts and global_step % args.train_frequency == 0:
            # 学習率を後半に向けて 10% まで線形減衰
            frac = 1.0 - (global_step - 1.0) / args.total_timesteps
            lr_now = args.learning_rate * max(0.1, frac)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_now

            data = rb.sample(args.batch_size, args.event_batch_ratio, rng)

            with torch.no_grad():
                next_q_values = target_network(data["next_observations"])
                next_masked_q = next_q_values.masked_fill(~data["next_masks"], -1e9)
                target_max, _ = next_masked_q.max(dim=1)
                td_target = data["rewards"].flatten() + args.gamma * target_max * (
                    1.0 - data["dones"].flatten()
                )

            old_val = q_network(data["observations"]).gather(1, data["actions"]).squeeze(1)
            loss = F.smooth_l1_loss(old_val, td_target)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=1.0)
            optimizer.step()

        if global_step % args.target_network_frequency == 0:
            for target_param, q_param in zip(target_network.parameters(), q_network.parameters()):
                target_param.data.copy_(
                    args.tau * q_param.data + (1.0 - args.tau) * target_param.data
                )

        if global_step % args.eval_interval == 0:
            eval_res = evaluate_datasets(eval_env, q_network, test_datasets, device)
            print("-" * 80)
            print(
                f"★ [未知データ評価 @ Step {global_step:,d}] "
                f"平均報酬: {eval_res['mean_reward']:6.2f} "
                f"(最小: {eval_res['min_reward']:6.2f} / 最大: {eval_res['max_reward']:6.2f}) | "
                f"1日平均 的中: {eval_res['hits_per_day']:.2f}回 / "
                f"見逃し: {eval_res['misses_per_day']:.2f}回 / "
                f"無駄打ち: {eval_res['wastes_per_day']:.2f}回"
            )
            if eval_res["mean_reward"] > best_eval_reward:
                best_eval_reward = eval_res["mean_reward"]
                best_save_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": q_network.state_dict(),
                        "obs_dim": obs_dim,
                        "action_dim": action_dim,
                        "args": vars(args),
                    },
                    best_save_path,
                )
                print(f"  >>> 過去最高スコア更新！ [{best_save_path}] に保存しました。")
            print("-" * 80)

    save_file = Path(args.save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": q_network.state_dict(),
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "args": vars(args),
        },
        save_file,
    )
    print(f"学習完了！モデルを [{save_file}] に保存しました。")

    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
