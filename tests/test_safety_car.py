"""Unit and anti-leakage tests for slipstream.safety_car (Full Safety Car, VSC excluded)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from slipstream.safety_car import (
    DEFAULT_MARKET_LOGIT_SHIFT,
    SafetyCarModel,
    build_safety_car_forecast,
    fit_market_logit_shift,
    power_devig_two_way,
    price_safety_car_market,
    recalibrate_market_prob,
)


def test_power_devig_two_way_coherent():
    py, pn = power_devig_two_way(1.40, 3.30)
    assert abs((py + pn) - 1.0) < 1e-9
    assert 0.68 < py < 0.72
    assert 0.28 < pn < 0.32
    with pytest.raises(ValueError):
        power_devig_two_way(1.0, 2.0)


def test_prior_physical_monotonicity():
    mod = SafetyCarModel()
    # Rain must increase Full Safety Car probability
    p_dry = mod.predict_proba_prior("silverstone", season=2027, is_wet=0.0)
    p_wet = mod.predict_proba_prior("silverstone", season=2027, is_wet=1.0)
    assert p_wet > p_dry + 0.08

    # High-chaos street circuits must exceed low-SC permanent aero circuits
    p_baku = mod.predict_proba_prior("baku", season=2027, is_wet=0.0)
    p_barca = mod.predict_proba_prior("catalunya", season=2027, is_wet=0.0)
    assert p_baku > p_barca + 0.10

    # Modern VSC-substitution era (2027) must sit below pre-2023 era
    p_old = mod.predict_proba_prior("bahrain", season=2021, is_wet=0.0)
    p_mod = mod.predict_proba_prior("bahrain", season=2027, is_wet=0.0)
    assert p_mod < p_old


def test_recalibrate_market_prob_removes_vsc_chaos_bias():
    # Typical Betfair closing market ~70% Yes -> recalibrated strictly lower (~54%)
    p_recal = recalibrate_market_prob(0.70, logit_shift=DEFAULT_MARKET_LOGIT_SHIFT)
    assert 0.50 < p_recal < 0.58

    # Strictly causal shift fitter recovers negative shift when market overprices Yes
    rng = np.random.default_rng(7)
    p_mkt = np.full(80, 0.70)
    y_sc = (rng.random(80) < 0.45).astype(float)
    shift = fit_market_logit_shift(y_sc, p_mkt)
    assert shift < -0.5


def test_price_safety_car_market_flags_overpriced_yes_as_no_bet():
    # Betfair typical Singapore/Canada style line: Yes @ 1.35, No @ 3.70 (~73% Yes)
    q = price_safety_car_market(p_model_yes=0.50, odds_yes=1.35, odds_no=3.70, commission=0.02)
    assert q.recommended_side == "No"
    assert q.edge_pp > 20.0
    assert q.ev_pct > 50.0
    assert 0.0 < q.q_kelly_pct <= 5.0
    assert q.vsc_excluded is True

    # Fair market (~50/50 at 2.00 / 2.00) should Pass
    q_fair = price_safety_car_market(p_model_yes=0.50, odds_yes=2.00, odds_no=2.00, commission=0.02)
    assert q_fair.recommended_side == "Pass"
    assert q_fair.q_kelly_pct == 0.0


def test_causal_fit_and_forecast_coherence():
    rng = np.random.default_rng(42)
    n = 60
    circuits = ["monaco", "baku", "catalunya", "hungaroring", "bahrain", "silverstone"]
    rows = []
    for i in range(n):
        cid = circuits[i % len(circuits)]
        is_st = 1.0 if cid in ("monaco", "baku") else 0.0
        wet = 1.0 if (i % 7 == 0) else 0.0
        p_true = 0.40 + 0.18 * is_st + 0.15 * wet
        rows.append(
            {
                "season": 2023 + (i // 20),
                "round": (i % 20) + 1,
                "circuit_id": cid,
                "circ_sc_rate": 0.45 + 0.25 * is_st,
                "circ_is_street": is_st,
                "is_wet": wet,
                "mean_est_dnf": 0.09,
                "has_full_sc": int(rng.random() < p_true),
                "p_mkt_yes": 0.70,
            }
        )
    df = pd.DataFrame(rows)
    mod = SafetyCarModel().fit(df, target_col="has_full_sc", p_mkt_col="p_mkt_yes")
    assert mod.is_fitted
    assert mod.n_train_races == n
    assert mod.market_logit_shift < -0.2

    blk = build_safety_car_forecast("albert_park", season=2027, is_wet=0.0, model=mod)
    assert len(blk) == 2
    assert {r["selection"] for r in blk} == {"Yes", "No"}
    assert abs(sum(r["p_model"] for r in blk) - 1.0) < 1e-6
    assert all(r["vsc_excluded"] is True for r in blk)
    assert all(r["registry_id"] == "slipstream_f1_safety_car" for r in blk)
