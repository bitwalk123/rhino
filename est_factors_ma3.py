from pathlib import Path

import numpy as np
import pandas as pd


def estimate_scale_factors(
    data_dir: str = "data",
    train_ratio: float = 0.8,
    target_p95: float = 1.5,
) -> dict[str, float]:
    paths = sorted(Path(data_dir).glob("9984_*.csv"))
    if not paths:
        raise FileNotFoundError(f"{data_dir}/9984_*.csv が見つかりません。")

    split_idx = max(1, int(len(paths) * train_ratio))
    train_paths = paths[:split_idx]

    dfs: list[pd.DataFrame] = []
    for p in train_paths:
        df = pd.read_csv(p, index_col="datetime", parse_dates=True)
        dfs.append(df)

    df_train = pd.concat(dfs, axis=0)

    target_cols = [
        "spread_ma3_curr",
        "spread_ma3_diff",
    ]

    print(
        f"=== ゼロベース スケールファクター見積もり "
        f"（対象: {len(dfs)}日分 / 目標 P95 = {target_p95}） ==="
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
