from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """5次元観測 [spread, spread_diff, pos_short, pos_none, pos_long] から 3行動のQ値を出力"""

    def __init__(self, obs_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MaskedReplayBuffer:
    """行動マスク対応 ＆ スパースな重要イベント優先サンプリング機能付きリプレイバッファ"""

    def __init__(
        self,
        capacity: int,
        event_capacity: int,
        obs_dim: int,
        action_dim: int,
        device: torch.device,
    ) -> None:
        self.capacity = capacity
        self.event_capacity = event_capacity
        self.device = device

        # 通常バッファ（全ステップの経験）
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.int64)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.next_masks = np.ones((capacity, action_dim), dtype=np.bool_)
        self.ptr = 0
        self.size = 0

        # 重要イベントバッファ（クロス発生時の +1.0 / -1.0 の経験のみ蓄積）
        self.ev_obs = np.zeros((event_capacity, obs_dim), dtype=np.float32)
        self.ev_next_obs = np.zeros((event_capacity, obs_dim), dtype=np.float32)
        self.ev_actions = np.zeros((event_capacity, 1), dtype=np.int64)
        self.ev_rewards = np.zeros((event_capacity, 1), dtype=np.float32)
        self.ev_dones = np.zeros((event_capacity, 1), dtype=np.float32)
        self.ev_next_masks = np.ones((event_capacity, action_dim), dtype=np.bool_)
        self.ev_ptr = 0
        self.ev_size = 0

    def add(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        next_mask: np.ndarray,
    ) -> None:
        self.obs[self.ptr] = obs
        self.next_obs[self.ptr] = next_obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = float(done)
        self.next_masks[self.ptr] = next_mask
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

        if abs(reward) >= 0.99:
            self.ev_obs[self.ev_ptr] = obs
            self.ev_next_obs[self.ev_ptr] = next_obs
            self.ev_actions[self.ev_ptr] = action
            self.ev_rewards[self.ev_ptr] = reward
            self.ev_dones[self.ev_ptr] = float(done)
            self.ev_next_masks[self.ev_ptr] = next_mask
            self.ev_ptr = (self.ev_ptr + 1) % self.event_capacity
            self.ev_size = min(self.ev_size + 1, self.event_capacity)

    def sample(
        self,
        batch_size: int,
        event_ratio: float,
        rng: np.random.Generator,
    ) -> dict[str, torch.Tensor]:
        if self.ev_size >= 32 and event_ratio > 0.0:
            n_ev = int(batch_size * event_ratio)
            n_norm = batch_size - n_ev

            idx_norm = rng.integers(0, self.size, size=n_norm)
            idx_ev = rng.integers(0, self.ev_size, size=n_ev)

            obs = np.concatenate([self.obs[idx_norm], self.ev_obs[idx_ev]], axis=0)
            next_obs = np.concatenate([self.next_obs[idx_norm], self.ev_next_obs[idx_ev]], axis=0)
            actions = np.concatenate([self.actions[idx_norm], self.ev_actions[idx_ev]], axis=0)
            rewards = np.concatenate([self.rewards[idx_norm], self.ev_rewards[idx_ev]], axis=0)
            dones = np.concatenate([self.dones[idx_norm], self.ev_dones[idx_ev]], axis=0)
            next_masks = np.concatenate([self.next_masks[idx_norm], self.ev_next_masks[idx_ev]], axis=0)
        else:
            idx = rng.integers(0, self.size, size=batch_size)
            obs = self.obs[idx]
            next_obs = self.next_obs[idx]
            actions = self.actions[idx]
            rewards = self.rewards[idx]
            dones = self.dones[idx]
            next_masks = self.next_masks[idx]

        return {
            "observations": torch.as_tensor(obs, device=self.device),
            "next_observations": torch.as_tensor(next_obs, device=self.device),
            "actions": torch.as_tensor(actions, device=self.device),
            "rewards": torch.as_tensor(rewards, device=self.device),
            "dones": torch.as_tensor(dones, device=self.device),
            "next_masks": torch.as_tensor(next_masks, device=self.device),
        }


def load_datasets(
    data_dir: str,
    train_ratio: float,
) -> tuple[list[tuple[str, pd.DataFrame]], list[tuple[str, pd.DataFrame]]]:
    """data_dir 内の 9984_*.csv を日付順に読み込み、訓練用とテスト用に分割する"""
    paths = sorted(Path(data_dir).glob("9984_*.csv"))
    if not paths:
        raise FileNotFoundError(f"{data_dir}/9984_*.csv が見つかりません。")

    all_data: list[tuple[str, pd.DataFrame]] = []
    for p in paths:
        df = pd.read_csv(p, index_col="datetime", parse_dates=True)
        all_data.append((p.name, df))

    split_idx = max(1, int(len(all_data) * train_ratio))
    train_data = all_data[:split_idx]
    test_data = all_data[split_idx:] if split_idx < len(all_data) else all_data[-5:]
    return train_data, test_data
