"""Assemble the monthly management report (Markdown with charts) and CSV outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import charts
from .data import Scenario
from .forecast import BACKTEST_MONTHS

DRIVER_TEXT = {
    "volume": "volume",
    "mix": "mix",
    "price": "price",
    "cost": "unit cost",
}


def _m(x: float) -> str:
    return f"{x / 1e6:,.2f}m"


def _k(x: float) -> str:
    return f"{x / 1e3:+,.0f}k"


def _pct(x: float) -> str:
    return f"{x:+.1%}".replace("-0.0%", "0.0%").replace("+0.0%", "0.0%")


def _table(df: pd.DataFrame) -> str:
    """Plain Markdown table without extra dependencies."""
    head = "| " + " | ".join(df.columns) + " |"
    align = "|" + "|".join(["---"] + ["---:"] * (len(df.columns) - 1)) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, align, *body])


def _vs_plan(x: float) -> str:
    return f"{abs(x) / 1e3:,.0f}k {'above' if x >= 0 else 'below'} plan"


def _commentary(total: pd.Series, drivers: pd.DataFrame, outlook: pd.Series,
                backtest: pd.DataFrame, period: str) -> list[str]:
    products = backtest.drop(index="Total")
    wins = int((products["holt_winters_mape"] < products["seasonal_naive_mape"]).sum())
    lines = [
        f"- **Revenue** {period} is {_m(total['act_rev'])} EUR, {_vs_plan(total['rev_var'])} "
        f"({_pct(total['rev_var_pct'])}): volume {_k(total['rev_volume'])}, "
        f"mix {_k(total['rev_mix'])}, price {_k(total['rev_price'])}.",
        f"- **Gross margin** is {_m(total['act_gm'])} EUR, {_vs_plan(total['gm_var'])}; "
        f"margin rate {total['act_gm_pct']:.1%} against {total['plan_gm_pct']:.1%} planned.",
        "- **Largest drivers** of the gross margin variance:",
    ]
    for d in drivers.itertuples(index=False):
        lines.append(f"  - {d.product} in {d.region}: {DRIVER_TEXT[d.driver]} effect {_k(d.effect)}")
    lines += [
        f"- **Full-year outlook** (actuals plus forecast): revenue {_m(outlook['outlook_rev'])} EUR, "
        f"{_vs_plan(outlook['rev_gap'])} ({_pct(outlook['rev_gap_pct'])}); "
        f"gross margin {_vs_plan(outlook['gm_gap'])}.",
        f"- **Forecast quality**: in the backtest Holt-Winters is more accurate than the seasonal "
        f"naive baseline for {wins} of {len(products)} product lines; on total units the error is "
        f"{backtest.loc['Total', 'holt_winters_mape']:.1%} against "
        f"{backtest.loc['Total', 'seasonal_naive_mape']:.1%}, so the two are on par for this data.",
    ]
    return lines


def write(s: Scenario, out_dir: Path, *, actuals: pd.DataFrame, plan: pd.DataFrame,
          ytd_total: pd.Series, by_product: pd.DataFrame, by_region: pd.DataFrame,
          heat: pd.DataFrame, drivers: pd.DataFrame, monthly: pd.DataFrame,
          forecast: pd.DataFrame, outlook: pd.DataFrame, backtest: pd.DataFrame) -> Path:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    as_of = pd.Timestamp(year=s.plan_year, month=s.as_of_month, day=1)
    period = f"January to {as_of:%B %Y}"

    charts.waterfall(
        [("Volume", ytd_total["rev_volume"]), ("Mix", ytd_total["rev_mix"]),
         ("Price", ytd_total["rev_price"])],
        ("Plan", ytd_total["plan_rev"]), ("Actual", ytd_total["act_rev"]),
        f"Revenue bridge, plan to actual, {period}", fig_dir / "revenue_bridge.png")
    charts.waterfall(
        [("Volume", ytd_total["gm_volume"]), ("Mix", ytd_total["gm_mix"]),
         ("Price", ytd_total["gm_price"]), ("Unit cost", ytd_total["gm_cost"])],
        ("Plan", ytd_total["plan_gm"]), ("Actual", ytd_total["act_gm"]),
        f"Gross margin bridge, plan to actual, {period}", fig_dir / "gross_margin_bridge.png")
    plan_m = plan.groupby("month")["revenue"].sum()
    act_m = monthly["act_rev"]
    fc_m = forecast.groupby("month")["revenue"].sum() if len(forecast) else pd.Series(dtype=float)
    charts.monthly_trend(act_m, plan_m, fc_m, f"Monthly revenue {s.plan_year}: plan, actual, forecast",
                         fig_dir / "monthly_revenue.png")
    charts.variance_heatmap(heat, f"Revenue variance to plan, {period}",
                            fig_dir / "variance_heatmap.png")

    prod_tbl = pd.DataFrame({
        "Product": by_product.index,
        "Plan": by_product["plan_rev"].map(_m),
        "Actual": by_product["act_rev"].map(_m),
        "Variance": by_product["rev_var"].map(_k),
        "Var %": by_product["rev_var_pct"].map(_pct),
        "Volume": by_product["rev_volume"].map(_k),
        "Mix": by_product["rev_mix"].map(_k),
        "Price": by_product["rev_price"].map(_k),
        "GM var": by_product["gm_var"].map(_k),
        "of which cost": by_product["gm_cost"].map(_k),
    })
    reg_tbl = pd.DataFrame({
        "Region": by_region.index,
        "Plan": by_region["plan_rev"].map(_m),
        "Actual": by_region["act_rev"].map(_m),
        "Variance": by_region["rev_var"].map(_k),
        "Var %": by_region["rev_var_pct"].map(_pct),
        "GM var": by_region["gm_var"].map(_k),
    })
    out_tbl = pd.DataFrame({
        "Product": outlook.index,
        "FY plan": outlook["plan_rev"].map(_m),
        "YTD actual": outlook["ytd_rev"].map(_m),
        f"Forecast {as_of + pd.DateOffset(months=1):%b}-Dec": outlook["fc_rev"].map(_m),
        "FY outlook": outlook["outlook_rev"].map(_m),
        "Gap to plan": outlook["rev_gap"].map(_k),
        "Gap %": outlook["rev_gap_pct"].map(_pct),
    })
    bt_tbl = pd.DataFrame({
        "Product": backtest.index,
        "Holt-Winters MAPE": backtest["holt_winters_mape"].map(lambda x: f"{x:.1%}"),
        "Seasonal naive MAPE": backtest["seasonal_naive_mape"].map(lambda x: f"{x:.1%}"),
    })

    md = [
        f"# Management report: plan vs actual, {period}",
        "",
        "Fictional bicycle components manufacturer. **All figures are synthetic** and generated "
        f"by `python -m fpa_demo` (seed {s.seed}). Amounts in EUR.",
        "",
        "## Summary",
        "",
        *_commentary(ytd_total, drivers, outlook.loc["Total"], backtest, period),
        "",
        "## Revenue and gross margin bridges",
        "",
        "![Revenue bridge](figures/revenue_bridge.png)",
        "",
        "![Gross margin bridge](figures/gross_margin_bridge.png)",
        "",
        "## Monthly development and forecast",
        "",
        "![Monthly revenue](figures/monthly_revenue.png)",
        "",
        "## Variance by product line",
        "",
        _table(prod_tbl),
        "",
        "## Variance by region",
        "",
        _table(reg_tbl),
        "",
        "![Variance heatmap](figures/variance_heatmap.png)",
        "",
        "## Full-year outlook",
        "",
        _table(out_tbl),
        "",
        "## Forecast backtest",
        "",
        f"Models fitted without the last {BACKTEST_MONTHS} closed months, then scored on them "
        "(mean absolute percentage error of monthly units; lower is better).",
        "",
        _table(bt_tbl),
        "",
    ]
    path = out_dir / "variance_report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path
