from pathlib import Path

import gymnasium as gym
import pandas as pd
import torch

import envs  # "MyTradingEnv-MA3-VWAP-v0" を Gymnasium に登録
from structs.app_enum import ActionType
from train_dqn_ma3_vwap import evaluate_datasets
from utils_dqn_ma3_vwap import QNetwork, load_datasets


def detect_cross_label(
    ma3_prev: float,
    ma3_curr: float,
    vwap_prev: float,
    vwap_curr: float,
) -> str:
    """観測値から発生しているクロス種別（MA3 / VWAP / BOTH）を判定する"""
    is_ma3_gc = (ma3_prev <= 0.0) and (ma3_curr > 0.0)
    is_ma3_dc = (ma3_prev >= 0.0) and (ma3_curr < 0.0)
    is_vwap_gc = (vwap_prev <= 0.0) and (vwap_curr > 0.0)
    is_vwap_dc = (vwap_prev >= 0.0) and (vwap_curr < 0.0)

    raw_gc = is_ma3_gc or is_vwap_gc
    raw_dc = is_ma3_dc or is_vwap_dc
    if raw_gc and raw_dc:
        return "CONFLICT"

    tags: list[str] = []
    if is_ma3_gc:
        tags.append("MA3:GC")
    elif is_ma3_dc:
        tags.append("MA3:DC")

    if is_vwap_gc:
        tags.append("VWAP:GC")
    elif is_vwap_dc:
        tags.append("VWAP:DC")

    return "+".join(tags)


@torch.no_grad()
def inspect_single_day(
    env: gym.Env,
    q_network: QNetwork,
    filename: str,
    df: pd.DataFrame,
    device: torch.device,
) -> None:
    """1日分のデータに対して推論を実行し、MA3/VWAPの数値とクロス発生のズレを詳細出力する"""
    q_network.eval()
    obs, info = env.reset(options={"df": df})
    done = False
    total_reward = 0.0

    print(f"\n=== 詳細トレードログ: {filename} ===")
    print(
        f"{'時刻':<19} | {'行動':<4} | {'建玉':<5} | "
        f"{'ma3_p':>7} | {'ma3_c':>7} | {'ma3_d':>7} | "
        f"{'vwap_p':>7} | {'vwap_c':>7} | {'vwap_d':>7} | "
        f"{'報酬':>6} | 備考"
    )
    print("-" * 134)

    while not done:
        ma3_prev = float(obs[0])
        ma3_curr = float(obs[1])
        ma3_diff = float(obs[2])
        vwap_prev = float(obs[3])
        vwap_curr = float(obs[4])
        vwap_diff = float(obs[5])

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
            cross_tag = detect_cross_label(ma3_prev, ma3_curr, vwap_prev, vwap_curr)
            tag_str = f" [{cross_tag}]" if cross_tag else ""

            note = ""
            if reward > 0.5:
                note = f"★ クロス的中！{tag_str}"
            elif reward < -0.5:
                note = f"× クロス見逃し / 逆行{tag_str}"
            elif reward < -0.1:
                note = "△ クロス外売買（無駄打ち）"

            print(
                f"{timestamp[:19]:<19} | {act_name:<4} | {prev_pos:<5} | "
                f"{ma3_prev:+7.4f} | {ma3_curr:+7.4f} | {ma3_diff:+7.4f} | "
                f"{vwap_prev:+7.4f} | {vwap_curr:+7.4f} | {vwap_diff:+7.4f} | "
                f"{reward:+6.2f} | {note}"
            )

    print("-" * 134)
    print(f"合計累積報酬: {total_reward:+.2f}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path("models/dqn_my_trading_best.pt")

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    q_network = QNetwork(checkpoint["obs_dim"], checkpoint["action_dim"]).to(device)
    q_network.load_state_dict(checkpoint["model_state_dict"])

    _, test_datasets = load_datasets(data_dir="data", train_ratio=0.8)
    env = gym.make("MyTradingEnv-MA3-VWAP-v0")

    res = evaluate_datasets(env, q_network, test_datasets, device)
    print("=== 未知テストデータ全体の推論結果 [MyTradingEnv-MA3-VWAP-v0] ===")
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
