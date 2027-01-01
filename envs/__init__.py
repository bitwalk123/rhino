from gymnasium.envs.registration import register

register(
    id="MyTradingEnv-MA3-v0",
    entry_point="envs.env_trading_ma3:MyTradingEnv",
)

register(
    id="MyTradingEnv-MA3-VWAP-v0",
    entry_point="envs.env_trading_ma3_vwap:MyTradingEnv",
)
