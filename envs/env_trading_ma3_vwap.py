from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from funcs.conv import position_to_onehot
from structs.app_enum import ActionType, PositionType


class MyTradingEnv(gym.Env):
    """エージェントから渡された時系列 DataFrame に基づき MA3 / VWAP クロス売買をシミュレートする環境"""

    metadata = {"render_modes": ["human"]}

    FEATURE_COLS = [
        "spread_ma3_prev",
        "spread_ma3_curr",
        "spread_ma3_diff",
        "spread_vwap_prev",
        "spread_vwap_curr",
        "spread_vwap_diff",
    ]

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

    def __init__(self, render_mode: str | None = None) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.PERIOD_WARMUP: int = 90

        # 行動空間: 0=HOLD, 1=BUY, 2=SELL
        self.action_space = spaces.Discrete(len(ActionType))

        # 観測空間: 特徴量 6次元 + 建玉 One-Hot 3次元 = 計 9次元
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(9,),
            dtype=np.float32,
        )

        # エピソードごとのデータ（reset で注入される）
        self.timestamps: pd.DatetimeIndex = pd.DatetimeIndex([])
        self.features: np.ndarray = np.empty((0, len(self.FEATURE_COLS)), dtype=np.float32)
        self.max_rows: int = 0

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
        ts = self.timestamps[self.row]
        return {
            "row": self.row,
            "timestamp": ts.isoformat(),
            "position": self.position.name,
            "action_mask": self.get_masks().copy(),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        if options is not None and "df" in options:
            df = options["df"]
            if not isinstance(df, pd.DataFrame):
                raise TypeError(
                    "options['df'] は pandas.DataFrame である必要があります。",
                )
            if not isinstance(df.index, pd.DatetimeIndex):
                raise TypeError(
                    "DataFrame のインデックスは pd.DatetimeIndex である必要があります。",
                )
            if not set(self.FEATURE_COLS).issubset(df.columns):
                missing = sorted(set(self.FEATURE_COLS) - set(df.columns))
                raise ValueError(
                    f"DataFrame に必要な列が不足しています: {missing}",
                )

            self.timestamps = df.index
            self.features = df[self.FEATURE_COLS].to_numpy(dtype=np.float32)

        if len(self.features) <= self.PERIOD_WARMUP:
            raise ValueError(
                "有効なエピソードデータがセットされていません。"
                "reset(options={'df': df}) で十分な長さの DataFrame を渡してください。",
            )

        self.max_rows = len(self.features) - 1
        self.row = 0
        self.position = PositionType.NONE

        return self._get_obs(), self._get_info()

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = ActionType(int(action))
        mask = self.get_masks()

        # マスク外の不正アクションはエージェント側のバグとして即座に検知・停止する
        if not mask[act.value]:
            raise ValueError(
                f"Invalid action {act.name} at row={self.row} "
                f"(position={self.position.name}, mask={mask})",
            )

        if self.row < self.PERIOD_WARMUP:
            reward = 0.0
        else:
            spread_ma3_prev = float(self.features[self.row, 0])
            spread_ma3_curr = float(self.features[self.row, 1])
            spread_vwap_prev = float(self.features[self.row, 3])
            spread_vwap_curr = float(self.features[self.row, 4])

            is_ma3_gc = (spread_ma3_prev <= 0.0) and (spread_ma3_curr > 0.0)
            is_ma3_dc = (spread_ma3_prev >= 0.0) and (spread_ma3_curr < 0.0)
            is_vwap_gc = (spread_vwap_prev <= 0.0) and (spread_vwap_curr > 0.0)
            is_vwap_dc = (spread_vwap_prev >= 0.0) and (spread_vwap_curr < 0.0)

            raw_gc = is_ma3_gc or is_vwap_gc
            raw_dc = is_ma3_dc or is_vwap_dc

            # 同一ステップで GC と DC が同時に発生して矛盾した場合は相殺（シグナルなし扱い）
            is_golden_cross = raw_gc and not raw_dc
            is_dead_cross = raw_dc and not raw_gc

            # 1. 報酬計算（ドテンなし・厳格クロス基準）
            if is_golden_cross:
                if self.position in (PositionType.SHORT, PositionType.NONE):
                    reward = 1.0 if act == ActionType.BUY else -1.0
                else:
                    reward = 0.0 if act == ActionType.HOLD else -1.0
            elif is_dead_cross:
                if self.position in (PositionType.LONG, PositionType.NONE):
                    reward = 1.0 if act == ActionType.SELL else -1.0
                else:
                    reward = 0.0 if act == ActionType.HOLD else -1.0
            else:
                reward = 0.0 if act == ActionType.HOLD else -0.2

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

        self.row += 1
        terminated = self.row >= self.max_rows
        truncated = False

        return self._get_obs(), reward, terminated, truncated, self._get_info()
