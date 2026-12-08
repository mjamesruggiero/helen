"""Pure analysis functions: monthly outgo, income vs. outgo, recurring detection"""
import pandas as pd
import logging

logger = logging.getLogger(__name__)

# Categories that are NOT consumption and must be excluded from "outgo".
# By the net-worth test, these move money between accounts (or in from a paycheck)
# rather than spending it, so they don't count as expenses:
#   Transfers   - money moved between your own accounts
#   Income      - paychecks (an inflow, not spend)
#   Savings     - contributions to the AmEx high-yield savings (money set aside)
#   Investments - brokerage contributions (Edward Jones, etc.)
NON_EXPENSE_CATEGORIES = (
    "Transfers",
    "Income",
    "Unemployment",
    "Savings",
    "Investments",
)

# Categories that count as money coming IN. Unemployment is tracked separately
# from Income so "what do I earn" and "what is replacing earnings" stay
# distinguishable -- but both are income for runway purposes.
INCOME_CATEGORIES = ("Income", "Unemployment")

# Categories that arrive as large, infrequent lumps. Averaging them into a
# monthly figure produces a number that describes no actual month: a single
# annual tax payment can treble a 12-month mean while the median is unmoved.
# Reported separately by predicted_outgo().
LUMPY_CATEGORIES = ("Taxes",)


def monthly_outgo(df, exclude_categories=NON_EXPENSE_CATEGORIES):
    """Total spend per month, excluding transfers & income"""
    spend = df[df["is_outflow"] & ~df["category"].isin(exclude_categories)]
    outgo = spend.groupby("month")["amount"].sum().abs()
    return outgo.sort_index()


def monthly_by_category(df, exclude_categories=NON_EXPENSE_CATEGORIES):
    spend = df[df["is_outflow"] & ~df["category"].isin(exclude_categories)].copy()
    spend["spend"] = -spend["amount"] # convert to positive
    pivot = (spend.pivot_table(
        index="month",
        columns="category",
        values="spend",
        aggfunc="sum",
        fill_value=0
    ).sort_index())
    return pivot


def income_vs_outgo(df, income_categories=INCOME_CATEGORIES) -> pd.DataFrame:
    """Per-month income, outgo, and net.

    Income counts inflows in any of `income_categories` -- by default wages
    AND unemployment, since both fund the month. They're separate categories
    so the breakdown stays visible; see `income_breakdown`.
    """
    inflow = df[df["category"].isin(income_categories) & (df["amount"] > 0)]
    income = inflow.groupby("month")["amount"].sum()
    outgo = monthly_outgo(df)  # already a month-indexed Series of positive spend

    out = pd.DataFrame({"income": income, "outgo": outgo}).fillna(0)
    out["net"] = out["income"] - out["outgo"]
    logger.debug("income_vs_outgo:\n%s", out)
    return out.sort_index()


def income_breakdown(df, income_categories=INCOME_CATEGORIES) -> pd.DataFrame:
    """Per-month inflow split by category. Pure.

    Shows wages vs unemployment vs anything else side by side, which
    income_vs_outgo deliberately collapses into one number.
    """
    inflow = df[df["category"].isin(income_categories) & (df["amount"] > 0)]
    if inflow.empty:
        return pd.DataFrame()
    return (
        inflow.pivot_table(
            index="month", columns="category", values="amount",
            aggfunc="sum", fill_value=0,
        )
        .sort_index()
    )


def average_monthly_outgo(df, 
                          exclude_first=True, 
                          exclude_last=True, 
                          exclude_categories=NON_EXPENSE_CATEGORIES) -> float:
    s = monthly_outgo(df, exclude_categories)
    if exclude_first:
        s = s.drop(s.index[0])
    if exclude_last:
        s = s.drop(s.index[-1])
    return float(s.mean())



def detect_recurring(df, 
                     min_months=3, 
                     max_cv=0.15, 
                     exclude_categories=NON_EXPENSE_CATEGORIES) -> pd.DataFrame:
    spend = df[df["is_outflow"] & ~df["category"].isin(exclude_categories)].copy()
    spend["spend"] = -spend["amount"]
    monthly = spend.groupby(["merchant", "month"])["amount"].sum().abs()
    g = monthly.groupby(level="merchant")
    stats = pd.DataFrame({ 
        "months_seen": g.size(),
        "monthly_amount": g.mean(),
        "std": g.std() 
    })
    stats["std"] = stats["std"].fillna(0)
    stats["cv"] = stats["std"] / stats["monthly_amount"]
    
    # apply the thresholds
    keep = (stats["months_seen"] >= min_months) & (stats["cv"] <= max_cv)
    recurring = stats[keep]

    # now re-decorate with merchant category and realize yearly cost
    categories = spend.groupby("merchant")["category"].first()
    out = recurring.copy()
    out["merchant"] = out.index
    out["category"] = out["merchant"].map(categories)
    out["annualized"] = out["monthly_amount"] * 12

    # slim it down and sort by annualized
    out = out[["merchant", "category", "months_seen", "monthly_amount", "annualized"]]
    out = out.sort_values("annualized", ascending=False).reset_index(drop=True)
    return out

    
ACTION_BY_CATEGORY = {
    "Subscriptions": "review / cancel",
    "Utilities": "negotiate / downgrade",
    "Insurance": "negotiate / downgrade",
    "ISP": "negotiate / downgrade",
    "Phone": "negotiate / downgrade",
}


def build_cut_list(df, 
                   min_months=3, 
                   max_cv=0.15, 
                   exclude_categories=NON_EXPENSE_CATEGORIES): 
    rec = detect_recurring(df, min_months, max_cv, exclude_categories).copy()
    rec["suggested_action"] = rec["category"].map(ACTION_BY_CATEGORY).fillna("review")
    rec = rec.sort_values("annualized", ascending=False).reset_index(drop=True)
    return rec


def category_trends(df, recent=3, exclude_categories=NON_EXPENSE_CATEGORIES):
    """Recent vs prior average monthly spend, per category"""
    pivot = monthly_by_category(df, exclude_categories)
    # drop partial first/last months
    pivot = pivot.iloc[1:-1]
    recent_rows = pivot.tail(recent)
    prior_rows = pivot.iloc[:-recent]

    out = pd.DataFrame({
        "recent_avg": recent_rows.mean(),
        "prior_avg": prior_rows.mean(),
    })
    out["delta"] = out["recent_avg"] - out["prior_avg"]
    out["pct_change"] = out["delta"] / out["prior_avg"].replace(0, pd.NA)
    out = out.sort_values("delta", ascending=False)
    return out



def uncategorized_report(df, top=20, recent_months=None) -> pd.DataFrame:
    """Uncategorized outflow by merchant, largest first. Pure.

    The largest uncategorized line items are the highest-value additions to
    the rules file: you can't make decisions about money you can't name.

    Returns columns: n, total, share_of_uncategorized.
    """
    out = df[df["is_outflow"] & (df["category"] == "Uncategorized")]
    if recent_months is not None and not out.empty:
        cutoff = df["month"].max() - (recent_months - 1)
        out = out[out["month"] >= cutoff]
    if out.empty:
        return pd.DataFrame(columns=["n", "total", "share_of_uncategorized"])

    grouped = (
        out.groupby("merchant")["amount"]
        .agg(n="count", total="sum")
        .assign(total=lambda d: d["total"].abs())
        .sort_values("total", ascending=False)
    )
    grouped["share_of_uncategorized"] = grouped["total"] / grouped["total"].sum()
    return grouped.head(top)


def uncategorized_share(df) -> float:
    """Fraction of outflow with no category. Pure.

    A quality gauge for the rules file -- every analysis is only as good as
    the share of spending it can actually name.
    """
    out = df[df["is_outflow"]]
    if out.empty:
        return 0.0
    unc = out[out["category"] == "Uncategorized"]["amount"].sum()
    return float(unc / out["amount"].sum())


def drop_partial_months(df) -> pd.DataFrame:
    """Remove the most recent month if it looks incomplete. Pure.

    A month cut off mid-way understates spending and would drag any average
    down. Treats the latest month as partial when the data ends before the
    25th.
    """
    if df.empty:
        return df
    last = df["month"].max()
    last_day = df.loc[df["month"] == last, "date"].max()
    return df[df["month"] < last] if last_day.day < 25 else df


def predicted_outgo(
    df,
    recent=3,
    exclude_categories=NON_EXPENSE_CATEGORIES,
    lumpy_categories=LUMPY_CATEGORIES,
) -> dict[str, float]:
    """Estimate the monthly burn, separating recurring spend from lumps. Pure.

    Returns several figures rather than one, because they answer different
    questions and disagree informatively:

        recent_mean   -- the last `recent` complete months. The best estimate
                         of the CURRENT run rate, and the right input to a
                         runway calculation.
        median        -- all complete months. Robust to one-off spikes.
        mean          -- all complete months. Included mainly so the gap
                         against the median shows how lumpy the data is.
        lumpy_annual  -- excluded categories, expressed per year. Budget for
                         these separately; they are real but not monthly.
    """
    complete = drop_partial_months(df)
    spend = complete[
        complete["is_outflow"] & ~complete["category"].isin(exclude_categories)
    ]
    if spend.empty:
        return {"recent_mean": 0.0, "median": 0.0, "mean": 0.0,
                "lumpy_annual": 0.0, "months": 0}

    recurring = spend[~spend["category"].isin(lumpy_categories)]
    monthly = recurring.groupby("month")["amount"].sum().abs().sort_index()

    lumpy = spend[spend["category"].isin(lumpy_categories)]
    months = len(monthly)
    lumpy_annual = float(lumpy["amount"].sum().__abs__() / months * 12) if months else 0.0

    return {
        "recent_mean": float(monthly.tail(recent).mean()),
        "median": float(monthly.median()),
        "mean": float(monthly.mean()),
        "lumpy_annual": lumpy_annual,
        "months": months,
    }


def runway(df, liquid_balance, recent=3) -> dict[str, float]:
    """Months of cushion at the current run rate. Pure.

    `liquid_balance` is what you can actually spend -- checking plus savings
    you'd be willing to draw on. It is not derivable from transaction data,
    so the caller supplies it.

    Uses net burn (outgo minus income), since replacement income extends the
    runway. Returns infinite months when income covers outgo.
    """
    pred = predicted_outgo(df, recent=recent)
    complete = drop_partial_months(df)
    ivo = income_vs_outgo(complete)
    recent_income = float(ivo["income"].tail(recent).mean()) if not ivo.empty else 0.0

    net_burn = pred["recent_mean"] - recent_income
    months = float("inf") if net_burn <= 0 else liquid_balance / net_burn
    return {
        "monthly_outgo": pred["recent_mean"],
        "monthly_income": recent_income,
        "net_burn": net_burn,
        "liquid_balance": float(liquid_balance),
        "months_remaining": months,
    }
