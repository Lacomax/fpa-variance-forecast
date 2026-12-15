import numpy as np
import pandas as pd
import pytest

from fpa_demo import forecast, variance
from fpa_demo.__main__ import main
from fpa_demo.data import Scenario, generate


@pytest.fixture(scope="module")
def data():
    return generate(Scenario())


@pytest.fixture(scope="module")
def bridge(data):
    actuals, plan = data
    return variance.bridge(actuals, plan)


def test_generation_is_deterministic(data):
    again = generate(Scenario())
    pd.testing.assert_frame_equal(data[0], again[0])
    pd.testing.assert_frame_equal(data[1], again[1])


def test_plan_covers_full_year_and_actuals_stop_at_as_of(data):
    actuals, plan = data
    s = Scenario()
    assert sorted(plan["month"].dt.month.unique()) == list(range(1, 13))
    current = actuals[actuals["month"].dt.year == s.plan_year]
    assert current["month"].dt.month.max() == s.as_of_month
    assert (actuals[["units", "revenue", "cogs"]] > 0).all().all()


def test_revenue_effects_reconcile_per_cell(bridge):
    total = bridge[variance.REVENUE_EFFECTS].sum(axis=1)
    np.testing.assert_allclose(total, bridge["rev_var"], atol=1e-6)


def test_margin_effects_reconcile_per_cell(bridge):
    total = bridge[variance.MARGIN_EFFECTS].sum(axis=1)
    np.testing.assert_allclose(total, bridge["gm_var"], atol=1e-6)


@pytest.mark.parametrize("by", [None, ["product"], ["region"], ["month"], ["product", "region"]])
def test_effects_reconcile_for_any_grouping(bridge, by):
    s = variance.summarize(bridge, by)
    np.testing.assert_allclose(s[variance.REVENUE_EFFECTS].sum(axis=1), s["rev_var"], atol=1e-4)
    np.testing.assert_allclose(s[variance.MARGIN_EFFECTS].sum(axis=1), s["gm_var"], atol=1e-4)


def test_volume_and_mix_on_textbook_example():
    """Two products, plan 100 + 100 units at 10 and 20 EUR; actual 150 + 50 at plan prices.

    Same total volume, so the whole variance (-500) is mix; there is no price effect.
    """
    month = pd.Timestamp("2026-01-01")
    plan = pd.DataFrame({"month": month, "product": ["A", "B"], "region": "X",
                         "units": [100, 100], "revenue": [1000.0, 2000.0], "cogs": [600.0, 1000.0]})
    actual = plan.assign(units=[150, 50], revenue=[1500.0, 1000.0], cogs=[900.0, 500.0])
    s = variance.summarize(variance.bridge(actual, plan)).iloc[0]
    assert s["rev_volume"] == pytest.approx(0)
    assert s["rev_mix"] == pytest.approx(-500)
    assert s["rev_price"] == pytest.approx(0)
    assert s["gm_cost"] == pytest.approx(0)
    assert s["gm_mix"] == pytest.approx(-300)


def test_built_in_stories_show_up(bridge):
    by_product = variance.summarize(bridge, ["product"])
    assert by_product.loc["Brakes", "rev_price"] < 0  # competitor price cut
    assert by_product.loc["Drivetrain", "gm_cost"] < 0  # supplier surcharge
    by_region = variance.summarize(bridge, ["region"])
    assert by_region.loc["Nordics", "rev_var"] < 0  # lost retail account


def test_forecast_and_outlook(data):
    actuals, plan = data
    s = Scenario()
    fc = forecast.rest_of_year(actuals, s.plan_year)
    assert sorted(fc["month"].dt.month.unique()) == list(range(s.as_of_month + 1, 13))
    assert (fc["units"] > 0).all()
    outlook = forecast.full_year_outlook(actuals, plan, fc, s.plan_year)
    total = outlook.loc["Total"]
    assert total["outlook_rev"] == pytest.approx(total["ytd_rev"] + total["fc_rev"])
    assert total["plan_rev"] == pytest.approx(plan["revenue"].sum())


def test_backtest_errors_are_sane(data):
    bt = forecast.backtest(data[0])
    assert bt.notna().all().all()
    assert (bt < 0.25).all().all()


def test_cli_writes_report(tmp_path):
    path = main(["--data", str(tmp_path / "data"), "--out", str(tmp_path / "reports")])
    text = path.read_text(encoding="utf-8")
    assert "Revenue bridge" in text
    for name in ("revenue_bridge", "gross_margin_bridge", "monthly_revenue", "variance_heatmap"):
        assert (tmp_path / "reports" / "figures" / f"{name}.png").stat().st_size > 10_000
