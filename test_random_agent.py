from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

import envs  # "MyTradingEnv" を Gymnasium に登録するために必須


def run_random_episodes(
    df: pd.DataFrame,
    env_id: str = "MyTradingEnv",
    num_episodes: int = 100,
    use_action_mask: bool = True,
    seed: int = 42,
) -> dict[str, float]:
    """指定された DataFrame とエピソード数でランダム行動を実行し、報酬と行動の統計を返す"""
    env = gym.make(env_id)
    rng = np.random.default_rng(seed)

    episode_rewards: list[float] = []
    action_counts = np.zeros(env.action_space.n, dtype=np.int64)
    step_reward_values: list[float] = []

    for ep in range(num_episodes):
        # エージェント側から options={"df": df} でデータを渡す
        obs, info = env.reset(seed=seed + ep, options={"df": df})
        done = False
        total_reward = 0.0

        while not done:
            if use_action_mask:
                # info["action_mask"] で True になっている行動からのみ均等にサンプリング
                mask = info["action_mask"]
                valid_actions = np.flatnonzero(mask)
                action = int(rng.choice(valid_actions))
            else:
                # マスクを無視して全アクション (0, 1, 2) から完全ランダム選択
                action = int(env.action_space.sample())

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            total_reward += reward
            action_counts[action] += 1
            step_reward_values.append(reward)

        episode_rewards.append(total_reward)

    env.close()

    rewards_arr = np.array(episode_rewards, dtype=np.float64)
    step_rewards_arr = np.array(step_reward_values, dtype=np.float64)
    unique_rewards, reward_freqs = np.unique(step_rewards_arr, return_counts=True)

    mode_label = (
        "マスク適用ランダム（有効行動のみ）"
        if use_action_mask
        else "完全ランダム（マスク無視）"
    )
    print(f"=== {mode_label} ({num_episodes} エピソード) ===")
    print(
        f"エピソード累積報酬 | 平均: {rewards_arr.mean():8.2f} | "
        f"標準偏差: {rewards_arr.std():6.2f}",
    )
    print(
        f"                   | 最小: {rewards_arr.min():8.2f} | "
        f"最大:     {rewards_arr.max():8.2f}",
    )
    print(
        f"アクション内訳     | HOLD: {action_counts[0]:,} | "
        f"BUY: {action_counts[1]:,} | SELL: {action_counts[2]:,}",
    )
    print("ステップ報酬の分布 :")
    for val, freq in zip(unique_rewards, reward_freqs):
        ratio = freq / len(step_rewards_arr) * 100
        print(f"  報酬 {val:+5.2f} : {freq:8,} 回 ({ratio:5.2f}%)")
    print()

    return {
        "mean": float(rewards_arr.mean()),
        "std": float(rewards_arr.std()),
        "min": float(rewards_arr.min()),
        "max": float(rewards_arr.max()),
    }


if __name__ == "__main__":
    csv_path = Path("data/9984_20261225.csv")

    # エージェント側で datetime 列を DatetimeIndex として読み込む
    df_train = pd.read_csv(
        csv_path,
        index_col="datetime",
        parse_dates=True,
    )

    # 1. 行動マスクを有効にしたランダムエージェント（学習前のベースライン）
    run_random_episodes(df=df_train, num_episodes=100, use_action_mask=True)

    # 2. マスクを無視した完全ランダムエージェント（ペナルティ動作確認用）
    # run_random_episodes(df=df_train, num_episodes=20, use_action_mask=False)
