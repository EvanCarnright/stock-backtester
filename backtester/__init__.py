from .engine import BacktestConfig, BacktestResult, compare, run_backtest
from .strategies import (
    REGISTRY,
    BollingerReversion,
    BuyAndHold,
    Momentum,
    RSIMeanReversion,
    SMACrossover,
)

__all__ = [
    "REGISTRY",
    "BacktestConfig",
    "BacktestResult",
    "BollingerReversion",
    "BuyAndHold",
    "Momentum",
    "RSIMeanReversion",
    "SMACrossover",
    "compare",
    "run_backtest",
]

__version__ = "0.3.0"
