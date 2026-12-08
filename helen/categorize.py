"""Assign a category to each transaction by matching merchant substrings.

Matching is substring-based but **letter-boundary aware**: a needle only
matches when it is not butted directly against another letter.

Why: a plain substring test made the three-letter needle "IRS" match inside
"REPAIRS" and "LOVE AT FIRST", filing $7,371 of home repairs as tax payments.
"DSW" likewise matched "DANCEANDSWAY".

Digits are deliberately NOT treated as boundaries, because real merchant
strings run a brand straight into a store number -- "DSW29496" must still
match "DSW".
"""

import re

import pandas as pd

UNCATEGORIZED = "Uncategorized"


def _needle_pattern(needle: str) -> re.Pattern[str]:
    """Compile a needle into a letter-boundary-aware pattern. Pure.

    Boundaries are only applied at ends that are themselves letters, so
    punctuation-led needles like "*KOHL" and "SQ *LOVE" still work.
    """
    escaped = re.escape(needle.upper())
    prefix = r"(?<![A-Z])" if needle[:1].isalpha() else ""
    suffix = r"(?![A-Z])" if needle[-1:].isalpha() else ""
    return re.compile(prefix + escaped + suffix)


def categorize_merchant(merchant: str, category_rules: dict[str, list[str]]) -> str:
    """First category with a needle matching `merchant`. Pure.

    Rules are evaluated in file order, so the first match wins -- put more
    specific categories earlier in the YAML.
    """
    text = merchant.upper()
    for category, needles in category_rules.items():
        for needle in needles:
            if not needle:
                continue
            if _needle_pattern(needle).search(text):
                return category
    return UNCATEGORIZED


def categorize(df: pd.DataFrame, category_rules: dict[str, list[str]]) -> pd.DataFrame:
    """Add a 'category' column via categorize_merchant. Does not mutate df."""
    out = df.copy()
    out["category"] = out["merchant"].map(
        lambda name: categorize_merchant(str(name), category_rules)
    )
    return out
