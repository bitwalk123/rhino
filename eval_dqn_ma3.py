from pathlib import Path

import gymnasium as gym
import pandas as pd
import torch

import envs  # "MyTradingEnv" を登録
from utils_dqn_ma3 import QNetwork, load_datasets
from structs.app_enum import ActionType
from train_dqn_ma3 import evaluate_datasets


@torch.no_grad()
def inspect_single_day(
    env: gym.Env,
    q_network: QNetwork,
    filename: str,
    df: pd.DataFrame,
    device: torch.device,
) -> None:
    """1日分のデータに対して推論を実行し、売買イベントとクロス発生のズレを詳細出力する"""
    q_network.eval()
    obs, info = env.reset(options={"df": df})
    done = False
    total_reward = 0.0

    print(f"\n=== 詳細トレードログ: {filename} ===")
    print(
        f"{'時刻':<22} | {'行動':<4} | {'建玉':<5} | "
        f"{'prev':>8} | {'curr':>8} | {'diff':>8} | {'報酬':>6} | 備考"
    )
    print("-" * 96)

    while not done:
        spread_ma3_prev = float(obs[0])
        spread_ma3_curr = float(obs[1])
        spread_ma3_diff = float(obs[2])
        timestamp = info["timestamp"]
        prev_pos = info["position"]

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        q_vals = q_network(obs_t).squeeze(0)
        mask_t = torch.as_tensor(info["action_mask"], dtype=torch.bool, device=device)
        masked_q = q_vals.masked_fill(~mask_t, -1e9)
        action = int(torch.argmax(masked_q).item())
        act_name = ActionType(action).name

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward

        if action != ActionType.HOLD.value or abs(reward) > 1e-6:
            note = ""
            if reward > 0.5:
                note = "★ クロス的中！"
            elif reward < -0.5:
                note = "× クロス見逃し / 逆行"
            elif reward < -0.1:
                note = "△ クロス外売買（無駄打ち）"

            print(
                f"{timestamp[:19]:<22} | {act_name:<4} | {prev_pos:<5} | "
                f"{spread_ma3_prev:+8.4f} | {spread_ma3_curr:+8.4f} | {spread_ma3_diff:+8.4f} | "
                f"{reward:+6.2f} | {note}"
            )

    print("-" * 96)
    print(f"合計累積報酬: {total_reward:+.2f}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path("models/dqn_my_trading_best.pt")

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    q_network = QNetwork(checkpoint["obs_dim"], checkpoint["action_dim"]).to(device)
    q_network.load_state_dict(checkpoint["model_state_dict"])

    _, test_datasets = load_datasets(data_dir="data", train_ratio=0.8)
    env = gym.make("MyTradingEnv-MA3-v0")

    res = evaluate_datasets(env, q_network, test_datasets, device)
    print("=== 未知テストデータ全体の推論結果 ===")
    print(f"対象日数          : {len(test_datasets)} 日")
    print(
        f"エピソード平均報酬: {res['mean_reward']:+.2f} "
        f"(最小: {res['min_reward']:+.2f} / 最大: {res['max_reward']:+.2f})"
    )
    print(f"1日平均 クロス的中: {res['hits_per_day']:.2f} 回")
    print(f"1日平均 見逃し    : {res['misses_per_day']:.2f} 回")
    print(f"1日平均 無駄打ち  : {res['wastes_per_day']:.2f} 回")

    latest_name, latest_df = test_datasets[-1]
    inspect_single_day(env, q_network, latest_name, latest_df, device)

    env.close()


if __name__ == "__main__":
    main()
