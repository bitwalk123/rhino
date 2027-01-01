import io
import re
from pathlib import Path

import pandas as pd
import requests
import urllib3
from bs4 import BeautifulSoup

# 自己署名証明書の警告を非表示にする
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

url_base = (
    "https://192.168.0.36/~bitwalk/MyProjects/kabuto_data/doe/doe-090/technicals/"
)
code = "9984"
dir_output = Path("data")
file_pattern = re.compile(r"^ticks_(\d{8})_0000\.csv$")


def get_csv_files(url: str) -> list[tuple[str, str]]:
    """指定URL直下の ticks_YYYYMMDD_0000.csv 一覧から (ファイル名, YYYYMMDD) のリストをソートして返す"""
    res = requests.get(url, verify=False)
    res.raise_for_status()
    soup = BeautifulSoup(res.text, "html.parser")

    files: list[tuple[str, str]] = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        m = file_pattern.match(href)
        if m:
            files.append((href, m.group(1)))

    return sorted(files)


# 出力先ディレクトリが存在しない場合は作成（すでに存在する場合は何もしない）
dir_output.mkdir(parents=True, exist_ok=True)

csv_files = get_csv_files(url_base)
print(f"対象ファイル数: {len(csv_files)} 件")

# テスト時は csv_files[-1:] に絞る（全件取得時は csv_files に変更）
for filename, yyyymmdd in csv_files:
    key_date = f"{yyyymmdd[:4]}/{yyyymmdd[4:6]}/{yyyymmdd[6:8]}"
    file_date = f"{code}_{yyyymmdd}.csv"
    url_file = f"{url_base}{filename}"

    csv_res = requests.get(url_file, verify=False)
    csv_res.raise_for_status()
    df = pd.read_csv(
        io.StringIO(csv_res.text),
        index_col=0,
    )
    # UNIXエポック秒を日本時間 (JST) の DatetimeIndex に変換（タイムゾーンなし表記に統一）
    df.index = pd.to_datetime(df.index, unit="s", utc=True).tz_convert(
        "Asia/Tokyo",
    ).tz_localize(None)
    print(f"[{key_date}] 読み込み完了: {len(df)} 行")

    # === 特徴量の加工処理 ===
    FACTOR_SPREAD_MA3 = 75.0
    FACTOR_SPREAD_MA3_DIFF = 30000.0
    FACTOR_SPREAD_VWAP = 50.0
    FACTOR_SPREAD_VWAP_DIFF = 30000.0
    CLIP_LIMIT = 10.0

    # 1. 生の乖離率と1ステップ差分を算出（ゼロ除算・無限大対策込み）
    raw_ma3 = ((df["ma1"] - df["ma3"]) / df["ma3"]).replace([float("inf"), float("-inf")], 0.0).fillna(0.0)
    raw_ma3_diff = raw_ma3.diff().fillna(0.0)

    raw_vwap = ((df["ma1"] - df["vwap"]) / df["vwap"]).replace([float("inf"), float("-inf")], 0.0).fillna(0.0)
    raw_vwap_diff = raw_vwap.diff().fillna(0.0)

    # 2. スケールファクターの適用と外れ値クリッピング
    df["spread_ma3_curr"] = (raw_ma3 * FACTOR_SPREAD_MA3).clip(-CLIP_LIMIT, CLIP_LIMIT)
    df["spread_ma3_prev"] = df["spread_ma3_curr"].shift(1).bfill()
    df["spread_ma3_diff"] = (raw_ma3_diff * FACTOR_SPREAD_MA3_DIFF).clip(-CLIP_LIMIT, CLIP_LIMIT)

    df["spread_vwap_curr"] = (raw_vwap * FACTOR_SPREAD_VWAP).clip(-CLIP_LIMIT, CLIP_LIMIT)
    df["spread_vwap_prev"] = df["spread_vwap_curr"].shift(1).bfill()
    df["spread_vwap_diff"] = (raw_vwap_diff * FACTOR_SPREAD_VWAP_DIFF).clip(-CLIP_LIMIT, CLIP_LIMIT)

    # 必要な列だけを選択して出力
    cols_selected = [
        "price",
        "spread_ma3_prev", "spread_ma3_curr", "spread_ma3_diff",
        "spread_vwap_prev", "spread_vwap_curr", "spread_vwap_diff",
    ]
    df1 = df[cols_selected]
    df1.index.name = "datetime"

    print(df1)
    print(df1.describe())

    # CSVファイルとして保存（以前と同一）
    path_output = dir_output / file_date
    df1.to_csv(path_output)
    print(f"[{path_output}] に保存しました。")
