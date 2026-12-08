"""Tests for helen.analyze — pure analysis functions.

TDD: these tests are the SPEC. Implement helen/analyze.py until they pass, one
function at a time. Suggested order (matches the build guide):

    pytest "tests/test_analyze.py::TestMonthlyOutgo" -v
    pytest "tests/test_analyze.py::TestMonthlyByCategory" -v
    pytest "tests/test_analyze.py::TestIncomeVsOutgo" -v
    pytest "tests/test_analyze.py::TestAverageMonthlyOutgo" -v
    pytest "tests/test_analyze.py::TestDetectRecurring" -v

# Note: use the ::ClassName selector, NOT `-k monthly_outgo`. `-k` substring-matches
# the CamelCase class names, so `-k monthly_outgo` selects nothing.

Sign conventions (see the guide):
- `amount` is negative for spending, positive for money in.
- All "outgo"/"spend" functions return POSITIVE magnitudes.
- Transfers and Income are excluded from spend by default.
"""
import pandas as pd
import pytest

from helen.analyze import (
    average_monthly_outgo,
    detect_recurring,
    drop_partial_months,
    income_breakdown,
    income_vs_outgo,
    monthly_by_category,
    monthly_outgo,
    predicted_outgo,
    runway,
    uncategorized_report,
    uncategorized_share,
)


def _p(ym: str) -> pd.Period:
    return pd.Period(ym, freq="M")


def sample_df() -> pd.DataFrame:
    """Small hand-computable fixture spanning three months.

    Worked-out spend (excluding Transfers & Income):
      2025-01: Groceries 100 + Dining 50 + Subscriptions 12 = 162
      2025-02: Groceries 200 + Subscriptions 12             = 212
      2025-03: Dining 30 + Subscriptions 12                 =  42

    Income (positive, category == 'Income'):
      2025-01: 6000 ; 2025-02: 6000 ; 2025-03: 0

    Note: the +1000 SCHWAB row in 2025-02 is category 'Transfers' (money in), so it
    must NOT count as income and must NOT count as spend.

    Recurring: ADOBE (Subscriptions) appears in all 3 months at 12.00 -> recurring.
    VONS (2 months) and IRVSBURGERS (2 months) are below the 3-month threshold.
    """
    rows = [
        # 2025-01
        ("2025-01", "VONS",          -100.0, "Groceries"),
        ("2025-01", "IRVSBURGERS",    -50.0, "Dining"),
        ("2025-01", "ADOBE",          -12.0, "Subscriptions"),
        ("2025-01", "PAYROLL",       6000.0, "Income"),
        ("2025-01", "VENMO",         -400.0, "Transfers"),
        # 2025-02
        ("2025-02", "VONS",          -200.0, "Groceries"),
        ("2025-02", "ADOBE",          -12.0, "Subscriptions"),
        ("2025-02", "PAYROLL",       6000.0, "Income"),
        ("2025-02", "SCHWAB",        1000.0, "Transfers"),   # transfer IN, not income
        # 2025-03
        ("2025-03", "IRVSBURGERS",    -30.0, "Dining"),
        ("2025-03", "ADOBE",          -12.0, "Subscriptions"),
    ]
    df = pd.DataFrame(rows, columns=["month", "merchant", "amount", "category"])
    df["month"] = df["month"].map(_p)
    df["is_outflow"] = df["amount"] < 0
    return df


class TestMonthlyOutgo:
    def test_values_and_index(self):
        s = monthly_outgo(sample_df())
        assert list(s.index) == [_p("2025-01"), _p("2025-02"), _p("2025-03")]
        assert s.loc[_p("2025-01")] == pytest.approx(162.0)
        assert s.loc[_p("2025-02")] == pytest.approx(212.0)
        assert s.loc[_p("2025-03")] == pytest.approx(42.0)

    def test_returns_positive_magnitudes(self):
        s = monthly_outgo(sample_df())
        assert (s > 0).all()

    def test_excludes_transfers_and_income(self):
        # If Transfers/Income leaked in, 2025-01 would not be exactly 162.
        s = monthly_outgo(sample_df())
        assert s.loc[_p("2025-01")] == pytest.approx(162.0)

    def test_sorted_by_month(self):
        s = monthly_outgo(sample_df())
        assert list(s.index) == sorted(s.index)


class TestMonthlyByCategory:
    def test_pivot_cells(self):
        pivot = monthly_by_category(sample_df())
        assert pivot.loc[_p("2025-01"), "Groceries"] == pytest.approx(100.0)
        assert pivot.loc[_p("2025-02"), "Groceries"] == pytest.approx(200.0)
        assert pivot.loc[_p("2025-01"), "Subscriptions"] == pytest.approx(12.0)

    def test_missing_combo_is_zero_not_nan(self):
        pivot = monthly_by_category(sample_df())
        # No groceries in 2025-03
        assert pivot.loc[_p("2025-03"), "Groceries"] == 0

    def test_excludes_transfers_and_income_columns(self):
        pivot = monthly_by_category(sample_df())
        assert "Transfers" not in pivot.columns
        assert "Income" not in pivot.columns


class TestIncomeVsOutgo:
    def test_columns(self):
        out = income_vs_outgo(sample_df())
        assert set(["income", "outgo", "net"]).issubset(out.columns)

    def test_income_excludes_transfer_in(self):
        out = income_vs_outgo(sample_df())
        # 2025-02 has +1000 SCHWAB (Transfers) that must NOT count as income
        assert out.loc[_p("2025-02"), "income"] == pytest.approx(6000.0)

    def test_net_math(self):
        out = income_vs_outgo(sample_df())
        assert out.loc[_p("2025-01"), "net"] == pytest.approx(6000.0 - 162.0)
        assert out.loc[_p("2025-03"), "income"] == pytest.approx(0.0)
        assert out.loc[_p("2025-03"), "net"] == pytest.approx(-42.0)


class TestAverageMonthlyOutgo:
    def test_drops_first_and_last_by_default(self):
        # Only 2025-02 remains -> average is that month's outgo, 212.
        assert average_monthly_outgo(sample_df()) == pytest.approx(212.0)

    def test_keep_all_months(self):
        avg = average_monthly_outgo(sample_df(), exclude_first=False, exclude_last=False)
        assert avg == pytest.approx((162.0 + 212.0 + 42.0) / 3)


class TestDetectRecurring:
    def test_finds_stable_monthly_subscription(self):
        rec = detect_recurring(sample_df(), min_months=3)
        assert "ADOBE" in set(rec["merchant"])

    def test_excludes_below_threshold_merchants(self):
        rec = detect_recurring(sample_df(), min_months=3)
        merchants = set(rec["merchant"])
        assert "VONS" not in merchants          # only 2 months
        assert "IRVSBURGERS" not in merchants   # only 2 months

    def test_columns_and_annualized(self):
        rec = detect_recurring(sample_df(), min_months=3)
        assert set(
            ["merchant", "category", "months_seen", "monthly_amount", "annualized"]
        ).issubset(rec.columns)
        adobe = rec[rec["merchant"] == "ADOBE"].iloc[0]
        assert adobe["months_seen"] == 3
        assert adobe["monthly_amount"] == pytest.approx(12.0)
        assert adobe["annualized"] == pytest.approx(144.0)

    def test_sorted_by_annualized_desc(self):
        rec = detect_recurring(sample_df(), min_months=1)  # loosen so >1 row exists
        assert list(rec["annualized"]) == sorted(rec["annualized"], reverse=True)


class TestUnemploymentAsIncome:
    """Unemployment funds the month like wages, but stays separately visible."""

    @staticmethod
    def frame():
        import pandas as pd

        rows = [
            ("2026-08-15", 13000.0, "Income"),
            ("2026-09-15", 1620.0, "Unemployment"),
            ("2026-09-20", -500.0, "Groceries"),
            ("2026-10-15", 1620.0, "Unemployment"),
            ("2026-10-20", -800.0, "Groceries"),
        ]
        df = pd.DataFrame(rows, columns=["date", "amount", "category"])
        df["date"] = pd.to_datetime(df["date"])
        df["month"] = df["date"].dt.to_period("M")
        df["is_outflow"] = df["amount"] < 0
        df["merchant"] = "x"
        return df

    def test_unemployment_counts_as_income(self):
        ivo = income_vs_outgo(self.frame())
        assert ivo.loc["2026-09", "income"] == 1620.0
        assert ivo.loc["2026-10", "income"] == 1620.0

    def test_wages_still_count(self):
        assert income_vs_outgo(self.frame()).loc["2026-08", "income"] == 13000.0

    def test_unemployment_is_not_counted_as_spending(self):
        # it's in NON_EXPENSE_CATEGORIES, so it must not inflate outgo
        outgo = monthly_outgo(self.frame())
        assert outgo.get("2026-09", 0) == 500.0

    def test_net_reflects_the_replacement_income(self):
        ivo = income_vs_outgo(self.frame())
        assert ivo.loc["2026-09", "net"] == 1620.0 - 500.0

    def test_breakdown_separates_the_sources(self):
        bd = income_breakdown(self.frame())
        assert bd.loc["2026-08", "Income"] == 13000.0
        assert bd.loc["2026-09", "Unemployment"] == 1620.0

    def test_breakdown_is_empty_when_no_inflows(self):
        import pandas as pd

        empty = self.frame().iloc[3:4].copy()
        empty["category"] = "Groceries"
        assert income_breakdown(empty).empty

    def test_income_categories_are_overridable(self):
        # wages only, excluding unemployment
        ivo = income_vs_outgo(self.frame(), income_categories=("Income",))
        assert ivo.loc["2026-09", "income"] == 0.0


def _frame(rows):
    """rows: (date, amount, category) -> a frame shaped like load_analysis_frame."""
    import pandas as pd

    df = pd.DataFrame(rows, columns=["date", "amount", "category"])
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M")
    df["is_outflow"] = df["amount"] < 0
    df["merchant"] = "m"
    return df


class TestUncategorizedReport:
    @staticmethod
    def frame():
        import pandas as pd

        rows = [
            ("2026-09-02", -900.0, "Uncategorized", "BIG UNKNOWN"),
            ("2026-09-09", -100.0, "Uncategorized", "BIG UNKNOWN"),
            ("2026-09-15", -300.0, "Uncategorized", "SMALL UNKNOWN"),
            ("2026-09-20", -5000.0, "Mortgage", "BANK"),
            ("2026-09-21", 2000.0, "Income", "WORK"),
        ]
        df = pd.DataFrame(rows, columns=["date", "amount", "category", "merchant"])
        df["date"] = pd.to_datetime(df["date"])
        df["month"] = df["date"].dt.to_period("M")
        df["is_outflow"] = df["amount"] < 0
        return df

    def test_sorted_by_amount_descending(self):
        r = uncategorized_report(self.frame())
        assert list(r.index) == ["BIG UNKNOWN", "SMALL UNKNOWN"]

    def test_totals_are_positive(self):
        assert uncategorized_report(self.frame()).loc["BIG UNKNOWN", "total"] == 1000.0

    def test_counts_occurrences(self):
        assert uncategorized_report(self.frame()).loc["BIG UNKNOWN", "n"] == 2

    def test_excludes_categorized_and_inflows(self):
        r = uncategorized_report(self.frame())
        assert "BANK" not in r.index and "WORK" not in r.index

    def test_shares_sum_to_one(self):
        assert uncategorized_report(self.frame())["share_of_uncategorized"].sum() == 1.0

    def test_respects_top_n(self):
        assert len(uncategorized_report(self.frame(), top=1)) == 1

    def test_empty_when_nothing_uncategorized(self):
        import pandas as pd

        df = self.frame()
        df["category"] = "Mortgage"
        assert uncategorized_report(df).empty


class TestUncategorizedShare:
    def test_fraction_of_outflow(self):
        df = _frame([
            ("2026-09-01", -250.0, "Uncategorized"),
            ("2026-09-02", -750.0, "Groceries"),
        ])
        assert uncategorized_share(df) == 0.25

    def test_zero_when_all_named(self):
        assert uncategorized_share(_frame([("2026-09-01", -100.0, "Groceries")])) == 0.0

    def test_ignores_inflows(self):
        df = _frame([
            ("2026-09-01", -100.0, "Uncategorized"),
            ("2026-09-02", 9000.0, "Income"),
        ])
        assert uncategorized_share(df) == 1.0

    def test_empty_frame_is_zero_not_a_crash(self):
        assert uncategorized_share(_frame([])) == 0.0


class TestDropPartialMonths:
    def test_drops_a_month_that_ends_early(self):
        df = _frame([
            ("2026-10-15", -100.0, "Groceries"),
            ("2026-11-03", -100.0, "Groceries"),   # ends on the 3rd
        ])
        assert df["month"].max() not in drop_partial_months(df)["month"].values

    def test_keeps_a_month_that_runs_to_the_end(self):
        df = _frame([
            ("2026-10-15", -100.0, "Groceries"),
            ("2026-11-28", -100.0, "Groceries"),
        ])
        assert len(drop_partial_months(df)) == 2

    def test_empty_frame(self):
        assert drop_partial_months(_frame([])).empty


class TestPredictedOutgo:
    @staticmethod
    def frame():
        rows = []
        # six steady months, then a tax lump, then a partial month
        for m, amt in zip(range(5, 11), (1000, 1100, 900, 1000, 1050, 950), strict=True):
            rows.append((f"2026-{m:02d}-28", -amt, "Groceries"))
        rows.append(("2026-08-15", -50000.0, "Taxes"))
        rows.append(("2026-11-02", -40.0, "Groceries"))   # partial month
        return _frame(rows)

    def test_excludes_the_partial_month(self):
        assert predicted_outgo(self.frame())["months"] == 6

    def test_recent_mean_uses_the_last_n_months(self):
        p = predicted_outgo(self.frame(), recent=3)
        assert p["recent_mean"] == pytest.approx((1000 + 1050 + 950) / 3)

    def test_lumps_are_excluded_from_the_monthly_figure(self):
        # a 50k tax payment must not appear in the monthly burn
        assert predicted_outgo(self.frame())["mean"] < 2000

    def test_lumps_are_reported_annually(self):
        assert predicted_outgo(self.frame())["lumpy_annual"] == pytest.approx(100000.0)

    def test_median_is_robust_to_a_spike(self):
        p = predicted_outgo(self.frame())
        assert p["median"] == pytest.approx(1000.0, abs=50)

    def test_empty_frame_returns_zeros(self):
        p = predicted_outgo(_frame([]))
        assert p["recent_mean"] == 0.0 and p["months"] == 0


class TestRunway:
    @staticmethod
    def frame():
        rows = []
        for m in (8, 9, 10):
            rows.append((f"2026-{m:02d}-28", -2000.0, "Groceries"))
            rows.append((f"2026-{m:02d}-01", 500.0, "Unemployment"))
        return _frame(rows)

    def test_net_burn_subtracts_income(self):
        r = runway(self.frame(), liquid_balance=15000)
        assert r["monthly_outgo"] == pytest.approx(2000.0)
        assert r["monthly_income"] == pytest.approx(500.0)
        assert r["net_burn"] == pytest.approx(1500.0)

    def test_months_remaining(self):
        assert runway(self.frame(), 15000)["months_remaining"] == pytest.approx(10.0)

    def test_income_exceeding_outgo_is_infinite_runway(self):
        rows = [("2026-09-28", -100.0, "Groceries"), ("2026-09-01", 9000.0, "Income")]
        assert runway(_frame(rows), 1000)["months_remaining"] == float("inf")

    def test_zero_balance_is_zero_months(self):
        assert runway(self.frame(), 0)["months_remaining"] == 0.0
