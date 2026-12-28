from gymnasium.envs.registration import register

register(
    id="MyTradingEnv",
    entry_point="envs.trading_env:MyTradingEnv",
    kwargs={"csv_path": "data/9984_20261225.csv"},
)
