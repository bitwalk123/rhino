import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    name_csv = "data/9984_20261225.csv"
    df = pd.read_csv(name_csv, index_col=0)
    df.index = pd.to_datetime(df.index)
    print(df)

    _fig, _ax = plt.subplots(figsize=(9, 3))

    # 特定の列（例: "price"）をプロット
    _ax.plot(df["spread"], zorder=10, label="spread")
    _ax.plot(df["spread_diff"], zorder=5, label="spread_diff")

    _ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))  # 例: 09:00, 10:00

    # x軸のラベルを水平（0度）に設定
    _ax.tick_params(axis="x", rotation=0)

    _ax.grid(True)
    _ax.legend()
    _ax.set_title(name_csv)

    _fig.tight_layout()

    plt.show()


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
