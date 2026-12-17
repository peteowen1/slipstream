"""slipstream — Formula 1 rating, multi-stage race forecasting & market-beating odds engine."""

from .safety_car import (
    SafetyCarModel,
    SafetyCarQuote,
    build_safety_car_forecast,
    fit_market_logit_shift,
    price_safety_car_market,
    recalibrate_market_prob,
)

__version__ = "0.1.0"

__all__ = [
    "SafetyCarModel",
    "SafetyCarQuote",
    "build_safety_car_forecast",
    "fit_market_logit_shift",
    "price_safety_car_market",
    "recalibrate_market_prob",
    "__version__",
]
