"""Rest-of-year forecast and full-year outlook.

Units are forecast per product line with Holt-Winters exponential smoothing
(damped additive trend, multiplicative yearly seasonality). Revenue and cost of
goods follow from the forecast units at the average actual unit price and unit
cost of the last three closed months, so recent price pressure and cost
surcharges carry into the outlook.

The method is checked with a backtest: the model is fitted without the last
six closed months, forecasts them, and its error is compared with a seasonal
naive baseline (same month last year, scaled by the year-to-date growth).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

BACKTEST_MONTHS = 6


def _monthly_units(actuals: pd.DataFrame) -> pd.DataFrame:
    """Units by month (rows) and product (columns)."""
    wide = actuals.pivot_table(index="month", columns="product", values="units", aggfunc="sum")
    wide.index = pd.DatetimeIndex(wide.index, freq="MS")
    return wide


def _holt_winters(series: pd.Series, horizon: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            series, trend="add", damped_trend=True, seasonal="mul", seasonal_periods=12
        ).fit(optimized=True)
        return np.asarray(model.forecast(horizon))


def _seasonal_naive(series: pd.Series, horizon: int) -> np.ndarray:
    """Same month last year, scaled by the growth of the last 12 months over the 12 before."""
    growth = series.iloc[-12:].sum() / series.iloc[-24:-12].sum()
    last_year = series.iloc[-12:].to_numpy()
    return np.array([last_year[h % 12] for h in range(horizon)]) * growth


def _mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(predicted - actual) / actual))


def backtest(actuals: pd.DataFrame, months: int = BACKTEST_MONTHS) -> pd.DataFrame:
    """Mean absolute percentage error per product for Holt-Winters and the naive baseline."""
    units = _monthly_units(actuals)
    rows = []
    for product in units.columns:
        series = units[product]
        train, test = series.iloc[:-months], series.iloc[-months:].to_numpy()
        rows.append({
            "product": product,
            "holt_winters_mape": _mape(test, _holt_winters(train, months)),
            "seasonal_naive_mape": _mape(test, _seasonal_naive(train, months)),
        })
    out = pd.DataFrame(rows).set_index("product")
    total = units.sum(axis=1)
    train, test = total.iloc[:-months], total.iloc[-months:].to_numpy()
    out.loc["Total"] = [_mape(test, _holt_winters(train, months)),
                        _mape(test, _seasonal_naive(train, months))]
    return out


def rest_of_year(actuals: pd.DataFrame, plan_year: int) -> pd.DataFrame:
    """Forecast units, revenue and cogs per product for the open months of the plan year."""
    units = _monthly_units(actuals)
    last_month = units.index.max()
    horizon = 12 - last_month.month if last_month.year == plan_year else 0
    if horizon == 0:
        return pd.DataFrame(columns=["month", "product", "units", "revenue", "cogs"])

    recent = actuals[actuals["month"] > last_month - pd.DateOffset(months=3)]
    unit_econ = recent.groupby("product")[["revenue", "cogs", "units"]].sum()
    unit_price = unit_econ["revenue"] / unit_econ["units"]
    unit_cost = unit_econ["cogs"] / unit_econ["units"]

    months = pd.date_range(last_month + pd.DateOffset(months=1), periods=horizon, freq="MS")
    rows = []
    for product in units.columns:
        fc = _holt_winters(units[product], horizon)
        for month, u in zip(months, fc):
            rows.append({
                "month": month,
                "product": product,
                "units": round(float(u)),
                "revenue": float(u) * unit_price[product],
                "cogs": float(u) * unit_cost[product],
            })
    return pd.DataFrame(rows)


def full_year_outlook(actuals: pd.DataFrame, plan: pd.DataFrame, forecast: pd.DataFrame,
                      plan_year: int) -> pd.DataFrame:
    """Year-to-date actuals plus forecast, against the full-year plan, by product."""
    ytd = actuals[actuals["month"].dt.year == plan_year]
    cols = ["revenue", "cogs"]
    out = pd.DataFrame({
        "plan_rev": plan.groupby("product")["revenue"].sum(),
        "ytd_rev": ytd.groupby("product")["revenue"].sum(),
        "fc_rev": forecast.groupby("product")["revenue"].sum() if len(forecast) else 0.0,
        "plan_gm": plan.groupby("product")[cols].sum().pipe(lambda d: d["revenue"] - d["cogs"]),
        "ytd_gm": ytd.groupby("product")[cols].sum().pipe(lambda d: d["revenue"] - d["cogs"]),
        "fc_gm": (forecast.groupby("product")[cols].sum().pipe(lambda d: d["revenue"] - d["cogs"])
                  if len(forecast) else 0.0),
    }).fillna(0.0)
    out.loc["Total"] = out.sum()
    out["outlook_rev"] = out["ytd_rev"] + out["fc_rev"]
    out["outlook_gm"] = out["ytd_gm"] + out["fc_gm"]
    out["rev_gap"] = out["outlook_rev"] - out["plan_rev"]
    out["gm_gap"] = out["outlook_gm"] - out["plan_gm"]
    out["rev_gap_pct"] = out["rev_gap"] / out["plan_rev"]
    return out
