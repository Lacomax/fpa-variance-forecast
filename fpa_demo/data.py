"""Synthetic data for a fictional mid-sized manufacturer of bicycle components.

Everything here is generated from a fixed seed. No real company data is used.

Output tables (one row per month, product line and region, in EUR):
    actuals: history 2023-01 up to the as-of month of the plan year
    plan:    the budget for the whole plan year
Columns: month, product, region, units, revenue, cogs
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PRODUCTS = {
    # name: (base monthly units per region, unit price EUR, unit cost EUR)
    "Drivetrain": (1_800, 142.0, 88.0),
    "Brakes": (2_600, 64.0, 37.0),
    "Wheels": (900, 310.0, 205.0),
    "Cockpit": (3_100, 38.0, 21.0),
}
REGIONS = {
    # name: relative size
    "DACH": 1.00,
    "Western Europe": 0.75,
    "Nordics": 0.35,
}
# Cycling season: strong spring and early summer, weak winter.
SEASONALITY = np.array([0.70, 0.78, 1.02, 1.22, 1.30, 1.25, 1.12, 1.05, 0.98, 0.88, 0.80, 0.90])


@dataclass(frozen=True)
class Scenario:
    """What happens in the plan year compared with the plan."""

    first_history_year: int = 2023
    plan_year: int = 2026
    as_of_month: int = 9  # actuals are closed up to this month
    seed: int = 42


def _month_index(year: int, month: int) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=month, day=1)


def _history(s: Scenario, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for year in range(s.first_history_year, s.plan_year):
        years_in = year - s.first_history_year
        for month in range(1, 13):
            for product, (base_units, price, cost) in PRODUCTS.items():
                for region, size in REGIONS.items():
                    trend = 1.05**years_in
                    units = base_units * size * trend * SEASONALITY[month - 1] * rng.normal(1.0, 0.04)
                    unit_price = price * 1.025**years_in * rng.normal(1.0, 0.01)
                    unit_cost = cost * 1.03**years_in * rng.normal(1.0, 0.01)
                    units = round(units)
                    rows.append(
                        (_month_index(year, month), product, region, units,
                         units * unit_price, units * unit_cost)
                    )
    return pd.DataFrame(rows, columns=["month", "product", "region", "units", "revenue", "cogs"])


def _plan(s: Scenario, history: pd.DataFrame) -> pd.DataFrame:
    """Budget built the way many controllers do it: last year by month, plus growth and price targets."""
    last = history[history["month"].dt.year == s.plan_year - 1].copy()
    last["unit_price"] = last["revenue"] / last["units"]
    last["unit_cost"] = last["cogs"] / last["units"]
    avg = last.groupby(["product", "region"])[["unit_price", "unit_cost"]].mean()
    plan = last[["month", "product", "region", "units"]].copy()
    plan["month"] = plan["month"] + pd.DateOffset(years=1)
    plan["units"] = (plan["units"] * 1.06).round()  # +6 % volume target
    plan = plan.join(avg, on=["product", "region"])
    plan["revenue"] = plan["units"] * plan["unit_price"] * 1.03  # +3 % list price increase
    plan["cogs"] = plan["units"] * plan["unit_cost"] * 1.02  # +2 % purchasing inflation
    return plan[["month", "product", "region", "units", "revenue", "cogs"]].reset_index(drop=True)


def _plan_year_actuals(s: Scenario, plan: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Actuals for the closed months of the plan year, with a few business stories built in."""
    act = plan[plan["month"].dt.month <= s.as_of_month].copy()
    month = act["month"].dt.month
    unit_price = act["revenue"] / act["units"]
    unit_cost = act["cogs"] / act["units"]

    vol = pd.Series(rng.normal(1.0, 0.03, len(act)), index=act.index)
    price = pd.Series(rng.normal(1.0, 0.006, len(act)), index=act.index)
    cost = pd.Series(rng.normal(1.0, 0.006, len(act)), index=act.index)

    # Story 1: e-bike demand lifts premium wheels in DACH.
    vol[(act["product"] == "Wheels") & (act["region"] == "DACH")] *= 1.14
    # Story 2: a competitor's price cut forces discounts on brakes from April.
    price[(act["product"] == "Brakes") & (month >= 4)] *= 0.95
    # Story 3: a supplier surcharge on drivetrain parts from March.
    cost[(act["product"] == "Drivetrain") & (month >= 3)] *= 1.07
    # Story 4: a Nordic distributor loses a large retail account from June.
    vol[(act["region"] == "Nordics") & (month >= 6)] *= 0.84
    # Story 5: customers trade down from wheels and drivetrain to cheaper cockpit parts.
    vol[act["product"] == "Cockpit"] *= 1.05
    vol[act["product"] == "Drivetrain"] *= 0.97

    act["units"] = (act["units"] * vol).round()
    act["revenue"] = act["units"] * unit_price * price
    act["cogs"] = act["units"] * unit_cost * cost
    return act.reset_index(drop=True)


def generate(s: Scenario = Scenario()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (actuals, plan). Deterministic for a given scenario."""
    rng = np.random.default_rng(s.seed)
    history = _history(s, rng)
    plan = _plan(s, history)
    current = _plan_year_actuals(s, plan, rng)
    actuals = pd.concat([history, current], ignore_index=True)
    for df in (actuals, plan):
        df[["revenue", "cogs"]] = df[["revenue", "cogs"]].round(2)
        df["units"] = df["units"].astype(int)
    return actuals, plan
