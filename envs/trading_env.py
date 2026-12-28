from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from funcs.conv import position_to_onehot
from structs.app_enum import ActionType, PositionType


class MyTradingEnv(gym.Env):
    """乖離率（spread）と変化量（spread_diff）からクロス売買を学習する環境"""

    metadata = {"render_modes": ["human"]}

    # ====== マスク処理関連 ======
    MASK_HOLD_ONLY = np.array([True, False, False], dtype=np.bool_)
    # 取りうるアクション: HOLD, BUY, SELL
    MASK_ALL = np.array([True, True, True], dtype=np.bool_)
    # 取りうるアクション: HOLD, SELL
    MASK_LONG = np.array([True, False, True], dtype=np.bool_)
    # 取りうるアクション: HOLD, BUY
    MASK_SHORT = np.array([True, True, False], dtype=np.bool_)

    POSITION_MASKS = {
        # 建玉なし
        PositionType.NONE: MASK_ALL,
        # LONG
        PositionType.LONG: MASK_LONG,
        # SHORT
        PositionType.SHORT: MASK_SHORT,
    }

    def __init__(
        self,
        csv_path: str | Path = "data/9984_20261225.csv",
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.csv_path = Path(csv_path)
        self.render_mode = render_mode

        # 寄り付き直後の3分間（2秒足 × 90ステップ）をウォームアップ期間とする
        self.PERIOD_WARMUP: int = 90

        # CSVデータの読み込み
        df = pd.read_csv(self.csv_path, index_col="datetime")
        self.timestamps = df.index.to_numpy()
        self.features = df[["spread", "spread_diff"]].to_numpy(dtype=np.float32)
        self.max_rows: int = len(self.features) - 1

        # 行動空間: 0=HOLD, 1=BUY, 2=SELL
        self.action_space = spaces.Discrete(len(ActionType))

        # 観測空間: [spread, spread_diff, pos_short, pos_none, pos_long]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(5,),
            dtype=np.float32,
        )

        # 内部状態
        self.row: int = 0
        self.position: PositionType = PositionType.NONE

    def get_masks(self) -> np.ndarray:
        """
        行動マスク
        【マスク】
        - ウォーミングアップ期間 → 強制 HOLD
        - ナンピン取引の禁止

        :return: mask
        """
        if self.row < self.PERIOD_WARMUP:
            # ウォーミングアップ期間 → 強制 HOLD
            return self.MASK_HOLD_ONLY

        try:
            return self.POSITION_MASKS[self.position]
        except KeyError:
            raise TypeError(f"Unknown PositionType: {self.position}")

    def _get_obs(self) -> np.ndarray:
        feat = self.features[self.row]
        pos_onehot = position_to_onehot(self.position)
        return np.concatenate([feat, pos_onehot], dtype=np.float32)

    def _get_info(self) -> dict[str, Any]:
        return {
            "row": self.row,
            "timestamp": str(self.timestamps[self.row]),
            "position": self.position.name,
            "action_mask": self.get_masks(),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.row = 0
        self.position = PositionType.NONE
        return self._get_obs(), self._get_info()

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = ActionType(int(action))
        mask = self.get_masks()

        reward = 0.0

        # マスク外の禁止行動が選ばれた場合
        if not mask[act.value]:
            reward = -1.0
        # ウォームアップ期間中（mask により HOLD のみ許可されている）
        elif self.row < self.PERIOD_WARMUP:
            reward = 0.0
        else:
            # 現在の行と1行前の乖離率を取得してクロス判定
            curr_spread = float(self.features[self.row, 0])
            prev_spread = float(self.features[self.row - 1, 0])

            is_golden_cross = (prev_spread <= 0.0) and (curr_spread > 0.0)
            is_dead_cross = (prev_spread >= 0.0) and (curr_spread < 0.0)

            # 1. 報酬計算（愚直なクロス売買の教師信号）
            if is_golden_cross:
                if act == ActionType.BUY:
                    reward = 1.0  # ゴールデンクロスで買い（新規またはショート決済）
                else:
                    reward = -1.0  # 見逃しペナルティ
            elif is_dead_cross:
                if act == ActionType.SELL:
                    reward = 1.0  # デッドクロスで売り（新規またはロング決済）
                else:
                    reward = -1.0  # 見逃しペナルティ
            else:
                if act == ActionType.HOLD:
                    reward = 0.0
                else:
                    reward = -0.2  # クロスしていない場面での無駄な売買ペナルティ

            # 2. ポジション状態の更新（ノーポジ経由）
            if act == ActionType.BUY:
                if self.position == PositionType.NONE:
                    self.position = PositionType.LONG
                elif self.position == PositionType.SHORT:
                    self.position = PositionType.NONE
            elif act == ActionType.SELL:
                if self.position == PositionType.NONE:
                    self.position = PositionType.SHORT
                elif self.position == PositionType.LONG:
                    self.position = PositionType.NONE

        # 次のステップへ進める
        self.row += 1
        terminated = self.row >= self.max_rows
        truncated = False

        return self._get_obs(), reward, terminated, truncated, self._get_info()
