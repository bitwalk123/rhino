import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import pandas as pd
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import matplotlib.dates as mdates

    dir_data = Path("data")
    dir_output = Path("output")
    dir_output.mkdir(parents=True, exist_ok=True)
    name_ticker_date = "9984_20261225"
    name_csv = dir_data / f"{name_ticker_date}.csv"
    name_png = dir_output / f"{name_ticker_date}.png"

    df = pd.read_csv(name_csv, index_col=0)
    df.index = pd.to_datetime(df.index)
    print(df)
    return df, fm, mdates, name_csv, name_png, plt


@app.cell
def _(fm, plt):
    FONT_PATH = "fonts/RictyDiminished-Regular.ttf"
    fm.fontManager.addfont(FONT_PATH)

    # FontPropertiesオブジェクト生成（名前の取得のため）
    font_prop = fm.FontProperties(fname=FONT_PATH)
    font_prop.get_name()

    plt.rcParams["font.family"] = font_prop.get_name()
    plt.rcParams["font.size"] = 11


@app.cell
def _(df, mdates, name_csv, name_png, plt):
    _fig, _ax = plt.subplots(figsize=(9, 3))

    # 特定の列（例: "price"）をプロット
    _ax.plot(df["spread"], zorder=10, linewidth=1, label="spread")
    _ax.plot(df["spread_diff"], zorder=5, linewidth=1, label="spread_diff")
    # y=0 に横線を引く
    _ax.axhline(0, color="black", zorder=0, linewidth=0.9)


    _ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))  # 例: 09:00, 10:00

    # x軸のラベルを水平（0度）に設定
    _ax.tick_params(axis="x", rotation=0)

    _ax.grid(True)
    _ax.legend()
    _ax.set_title(name_csv)

    _fig.tight_layout()
    _fig.savefig(name_png)

    plt.show()


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
