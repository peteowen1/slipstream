"""slipstream — Formula 1 rating, multi-stage race forecasting & market-beating odds engine."""

from .safety_car import (
    SafetyCarModel,
    SafetyCarQuote,
    build_safety_car_forecast,
    fit_market_logit_shift,
    price_safety_car_market,
    recalibrate_market_prob,
)
from .weather import (
    CIRCUIT_TO_SPORTWEATHER_VENUE,
    compute_f1_weather_physics,
    fetch_race_weather,
    fetch_race_weather_safe,
    lookup_f1_circuit,
    resolve_sportweather_venue_name,
)

__version__ = "0.1.0"

__all__ = [
    "CIRCUIT_TO_SPORTWEATHER_VENUE",
    "SafetyCarModel",
    "SafetyCarQuote",
    "build_safety_car_forecast",
    "compute_f1_weather_physics",
    "fetch_race_weather",
    "fetch_race_weather_safe",
    "fit_market_logit_shift",
    "lookup_f1_circuit",
    "price_safety_car_market",
    "recalibrate_market_prob",
    "resolve_sportweather_venue_name",
    "__version__",
]
