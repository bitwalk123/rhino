from gymnasium.envs.registration import register

register(
    id="MyTradingEnv",
    entry_point="envs.trading_env:MyTradingEnv",
)
