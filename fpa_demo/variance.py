"""Plan-vs-actual variance analysis with a price / volume / mix / cost bridge.

The effects are computed per month and per product-region cell, then summed.
Because every effect is additive at cell level, any grouping (by product, by
region, year to date) still reconciles exactly to the total variance.

For a cell i in one month, with plan quantity PQ, actual quantity AQ, plan unit
price PP, plan unit cost PC, plan unit margin PM = PP - PC, plan quantity share
s_i = PQ_i / sum(PQ) and total actual quantity AQ_tot:

    volume_i = s_i * (AQ_tot - PQ_tot) * PP_i      (how much more was sold)
    mix_i    = (AQ_i - s_i * AQ_tot) * PP_i         (what was sold)
    price_i  = actual revenue_i - AQ_i * PP_i       (at what price)
    revenue variance_i = volume_i + mix_i + price_i

For gross margin, volume and mix use PM instead of PP, price is the same, and

    cost_i = -(actual cogs_i - AQ_i * PC_i)         (at what unit cost)
    gross margin variance_i = volume_i + mix_i + price_i + cost_i
"""

from __future__ import annotations

import pandas as pd

KEYS = ["month", "product", "region"]
REVENUE_EFFECTS = ["rev_volume", "rev_mix", "rev_price"]
MARGIN_EFFECTS = ["gm_volume", "gm_mix", "gm_price", "gm_cost"]


def bridge(actuals: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    """Return one row per month and cell with plan, actual and every variance effect."""
    p = plan.rename(columns={"units": "pq", "revenue": "plan_rev", "cogs": "plan_cogs"})
    a = actuals.rename(columns={"units": "aq", "revenue": "act_rev", "cogs": "act_cogs"})
    df = p.merge(a, on=KEYS, how="inner", validate="one_to_one")

    df["pp"] = (df["plan_rev"] / df["pq"]).where(df["pq"] > 0, 0.0)
    df["pc"] = (df["plan_cogs"] / df["pq"]).where(df["pq"] > 0, 0.0)
    df["pm"] = df["pp"] - df["pc"]

    month_pq = df.groupby("month")["pq"].transform("sum")
    month_aq = df.groupby("month")["aq"].transform("sum")
    share = df["pq"] / month_pq
    volume_qty = share * (month_aq - month_pq)
    mix_qty = df["aq"] - share * month_aq

    df["rev_volume"] = volume_qty * df["pp"]
    df["rev_mix"] = mix_qty * df["pp"]
    df["rev_price"] = df["act_rev"] - df["aq"] * df["pp"]

    df["gm_volume"] = volume_qty * df["pm"]
    df["gm_mix"] = mix_qty * df["pm"]
    df["gm_price"] = df["rev_price"]
    df["gm_cost"] = -(df["act_cogs"] - df["aq"] * df["pc"])

    df["plan_gm"] = df["plan_rev"] - df["plan_cogs"]
    df["act_gm"] = df["act_rev"] - df["act_cogs"]
    df["rev_var"] = df["act_rev"] - df["plan_rev"]
    df["gm_var"] = df["act_gm"] - df["plan_gm"]
    return df


def summarize(b: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Sum plan, actual and effects over the given grouping (None = grand total)."""
    cols = ["pq", "aq", "plan_rev", "act_rev", "rev_var", *REVENUE_EFFECTS,
            "plan_gm", "act_gm", "gm_var", *MARGIN_EFFECTS]
    if by:
        out = b.groupby(by)[cols].sum()
    else:
        out = b[cols].sum().to_frame("Total").T
    out["rev_var_pct"] = out["rev_var"] / out["plan_rev"]
    out["plan_gm_pct"] = out["plan_gm"] / out["plan_rev"]
    out["act_gm_pct"] = out["act_gm"] / out["act_rev"]
    return out


def top_drivers(b: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Largest single gross-margin effects by product, region and effect type, year to date."""
    cell = b.groupby(["product", "region"])[MARGIN_EFFECTS].sum()
    long = cell.stack().rename("effect").reset_index().rename(columns={"level_2": "driver"})
    long["driver"] = long["driver"].str.replace("gm_", "", regex=False)
    long["abs"] = long["effect"].abs()
    return long.sort_values("abs", ascending=False).head(n).drop(columns="abs").reset_index(drop=True)
