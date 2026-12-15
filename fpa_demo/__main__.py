"""Run the whole pipeline: generate data, analyse variances, forecast, write the report.

    python -m fpa_demo [--seed 42] [--as-of 9] [--out reports] [--data data]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import forecast, report, variance
from .data import Scenario, generate


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--as-of", type=int, default=9, help="last closed month of the plan year (1-11)")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)
    if not 1 <= args.as_of <= 11:
        parser.error("--as-of must be between 1 and 11")

    s = Scenario(seed=args.seed, as_of_month=args.as_of)
    actuals, plan = generate(s)
    args.data.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    actuals.to_csv(args.data / "actuals.csv", index=False, date_format="%Y-%m")
    plan.to_csv(args.data / "plan.csv", index=False, date_format="%Y-%m")

    b = variance.bridge(actuals, plan)
    ytd_total = variance.summarize(b).iloc[0]
    by_product = variance.summarize(b, ["product"])
    by_region = variance.summarize(b, ["region"])
    cells = variance.summarize(b, ["product", "region"])
    heat = cells["rev_var_pct"].unstack("region")
    monthly = variance.summarize(b, ["month"])
    drivers = variance.top_drivers(b)

    fc = forecast.rest_of_year(actuals, s.plan_year)
    outlook = forecast.full_year_outlook(actuals, plan, fc, s.plan_year)
    bt = forecast.backtest(actuals)

    cells.round(2).to_csv(args.out / "variance_by_product_region.csv")
    outlook.round(2).to_csv(args.out / "full_year_outlook.csv")
    fc.round({"revenue": 2, "cogs": 2}).to_csv(args.out / "forecast.csv", index=False, date_format="%Y-%m")

    path = report.write(s, args.out, actuals=actuals, plan=plan, ytd_total=ytd_total,
                        by_product=by_product, by_region=by_region, heat=heat, drivers=drivers,
                        monthly=monthly, forecast=fc, outlook=outlook, backtest=bt)
    print(f"Report written to {path.as_posix()}")
    return path


if __name__ == "__main__":
    main()
