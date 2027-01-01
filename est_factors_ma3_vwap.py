from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

import envs  # "MyTradingEnv-MA3-VWAP-v0" を Gymnasium に登録


def estimate_scale_factors(
    data_dir: str = "data",
    train_ratio: float = 0.8,
    env_id: str = "MyTradingEnv-MA3-VWAP-v0",
    target_p95: float = 1.5,
) -> dict[str, float]:
    """訓練データ（前半80%）から PERIOD_WARMUP 除外後のスケールファクターを見積もる"""
    # 環境から PERIOD_WARMUP を取得（ハードコードを防ぐ）
    env = gym.make(env_id)
    warmup_period: int = env.unwrapped.PERIOD_WARMUP
    env.close()

    paths = sorted(Path(data_dir).glob("9984_*.csv"))
    if not paths:
        raise FileNotFoundError(f"{data_dir}/9984_*.csv が見つかりません。")

    split_idx = max(1, int(len(paths) * train_ratio))
    train_paths = paths[:split_idx]

    dfs: list[pd.DataFrame] = []
    for p in train_paths:
        df = pd.read_csv(p, index_col="datetime", parse_dates=True)
        # ウォーミングアップ期間（0 〜 PERIOD_WARMUP - 1 行目）を除外
        if len(df) > warmup_period:
            dfs.append(df.iloc[warmup_period:])

    df_train = pd.concat(dfs, axis=0)

    target_cols = [
        "spread_ma3_curr",
        "spread_ma3_diff",
        "spread_vwap_curr",
        "spread_vwap_diff",
    ]

    print(
        f"=== ゼロベース スケールファクター見積もり "
        f"（対象: {len(dfs)}日分 / PERIOD_WARMUP={warmup_period} 除外 / 目標 P95 = {target_p95}） ==="
    )
    print(f"有効総ステップ数: {len(df_train):,} 行（1日平均: {len(df_train) / len(dfs):.1f} 行）\n")

    recommended_factors: dict[str, float] = {}
    for col in target_cols:
        abs_series = df_train[col].abs()
        p50 = float(np.percentile(abs_series, 50))
        p95 = float(np.percentile(abs_series, 95))
        p99 = float(np.percentile(abs_series, 99))
        max_v = float(abs_series.max())

        k = target_p95 / p95
        recommended_factors[col] = k

        print(
            f"{col:<18} | P50: {p50:.6f} | P95: {p95:.6f} | P99: {p99:.6f} | max: {max_v:.6f} "
            f"=> 推奨乗数 k = {k:.4f}"
        )

    return recommended_factors


if __name__ == "__main__":
    estimate_scale_factors()
