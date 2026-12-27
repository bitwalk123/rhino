import io

import pandas as pd
import requests
import urllib3
from bs4 import BeautifulSoup

# 自己署名証明書の警告を非表示にする
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

base_url = "https://192.168.0.36/~bitwalk/MyProjects/kabuto_data/tmp/"
target_file = "9984_technicals.csv"


def get_subdirs(url: str) -> list[str]:
    """指定URL直下のサブディレクトリ名一覧をソートして返す"""
    res = requests.get(url, verify=False)
    res.raise_for_status()
    soup = BeautifulSoup(res.text, "html.parser")
    return sorted(
        [
            a["href"].rstrip("/")
            for a in soup.find_all("a", href=True)
            if a["href"].endswith("/")
               and not a["href"].startswith(("?", "/", "http"))
               and a["href"] != "../"
        ],
    )


# dfs: dict[str, pd.DataFrame] = {}

# 年 → 月 → 日の順にループ
years = get_subdirs(base_url)
for y in years:
    url_year = f"{base_url}{y}/"
    months = get_subdirs(url_year)
    for m in months:
        url_month = f"{url_year}{m}/"
        days = get_subdirs(url_month)

        # テスト時は days[-1:] に絞る（全件取得時は days に変更）
        for d in days[-1:]:
            date_key = f"{y}/{m}/{d}"
            file_url = f"{url_month}{d}/{target_file}"

            # HEADリクエストでファイルの存在確認
            head_res = requests.head(file_url, verify=False)
            if head_res.status_code == 200:
                csv_res = requests.get(file_url, verify=False)
                csv_res.raise_for_status()
                df = pd.read_csv(
                    io.StringIO(csv_res.text),
                    index_col=0,
                    parse_dates=True,
                )
                # dfs[date_key] = df
                # print(df)
                df["spread"] = (df["ma1"] - df["ma3"]) / df["ma3"] * 100
                df["spread_diff"] = df["spread"].diff().fillna(0.0) * 300
                df1 = df[["spread", "spread_diff"]]
                print(df1.describe())
                print(f"[{date_key}] 読み込み完了: {len(df)} 行")
            else:
                print(
                    f"[{date_key}] {target_file} が見つかりません (status: "
                    f"{head_res.status_code})",
                )
