# FP&A demo: plan-vs-actual variance, forecast and automated report

A small, complete example of how a controlling team can automate its monthly
close commentary in Python: from raw plan and actual figures to a management
report with a price / volume / mix / cost bridge, a rest-of-year forecast and a
full-year outlook, regenerated with one command.

**All data is synthetic.** It describes a fictional bicycle components
manufacturer (4 product lines, 3 regions, monthly figures from 2023) and is
generated from a fixed seed. No real company data is used.

![Gross margin bridge](reports/figures/gross_margin_bridge.png)

## What it shows

| Step | Controlling question | Code |
|---|---|---|
| Synthetic data | Plan and actuals per month, product line and region, as an ERP export would deliver them (units, revenue, cost of goods) | [`fpa_demo/data.py`](fpa_demo/data.py) |
| Variance analysis | Why are revenue and gross margin off plan: volume, mix, price or unit cost? | [`fpa_demo/variance.py`](fpa_demo/variance.py) |
| Forecast | Where will the year land? Holt-Winters per product line, checked against a naive baseline in a backtest | [`fpa_demo/forecast.py`](fpa_demo/forecast.py) |
| Report | Commentary, bridges, tables and charts written automatically | [`fpa_demo/report.py`](fpa_demo/report.py) |

The generated report for the sample data is in
[`reports/variance_report.md`](reports/variance_report.md). Its summary:

- Revenue January to September 2026 is 38k EUR above plan (+0.2%), so the top
  line looks fine.
- Gross margin is 282k EUR below plan, with the margin rate down from 38.4% to
  36.9%: a supplier surcharge on drivetrain parts and discounts on brakes are
  hidden behind a flat revenue line.
- A strong mix of premium wheels in DACH offsets the loss of a retail account
  in the Nordics.

This is the kind of finding the analysis is built for: a revenue variance near
zero can hide large, offsetting effects underneath.

## Method

The bridge is computed for every month and product-region cell and then summed,
so it reconciles exactly to the total variance at any level (by product, by
region, year to date). For a cell *i* with plan quantity PQ, actual quantity
AQ, plan unit price PP, plan unit cost PC and plan quantity share *s*:

| Effect | Formula | Meaning |
|---|---|---|
| Volume | *s*ᵢ · (AQ total − PQ total) · PPᵢ | more or fewer units overall |
| Mix | (AQᵢ − *s*ᵢ · AQ total) · PPᵢ | a different product and region mix |
| Price | actual revenueᵢ − AQᵢ · PPᵢ | selling prices off plan |
| Unit cost | −(actual cogsᵢ − AQᵢ · PCᵢ) | purchasing cost off plan (gross margin only) |

For the gross margin bridge, volume and mix are valued at the plan unit margin
(PP − PC) instead of the plan price. The tests check that the effects add up to
the variance for every grouping and on a textbook two-product example.

The forecast fits Holt-Winters exponential smoothing (damped additive trend,
multiplicative yearly seasonality) to monthly units per product line and values
them at the average unit price and cost of the last three closed months, so
recent price pressure and cost surcharges carry into the outlook. A backtest on
the last six closed months compares it with a seasonal naive baseline. On this
data the two are on par (the baseline is slightly better on total units), and
the report says so: a forecast method has to earn its complexity.

## Run it

Python 3.11 or later (CI runs on 3.11 and 3.12).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m fpa_demo               # writes data/ and reports/
python -m fpa_demo --as-of 6     # the report as it would look after the June close
python -m fpa_demo --seed 7      # a different random draw of the same scenario
pytest -q
```

Outputs:

| Path | Content |
|---|---|
| `data/actuals.csv`, `data/plan.csv` | the synthetic input tables |
| `reports/variance_report.md` | the management report |
| `reports/figures/*.png` | revenue and gross margin bridges, monthly trend, variance heatmap |
| `reports/variance_by_product_region.csv` | every effect by product and region, for Excel or Power BI |
| `reports/full_year_outlook.csv`, `reports/forecast.csv` | outlook and monthly forecast |

## Charts

| | |
|---|---|
| ![Revenue bridge](reports/figures/revenue_bridge.png) | ![Monthly revenue](reports/figures/monthly_revenue.png) |
| ![Variance heatmap](reports/figures/variance_heatmap.png) | |

## Possible extensions

- Read actuals from an ERP or data warehouse extract instead of the generator.
- Add operating expenses by cost centre and a full P&L bridge to EBIT.
- Add an FX effect for sales in foreign currency.
- Publish the report as HTML or PDF and send it after each close.

## License

MIT, see [LICENSE](LICENSE).
