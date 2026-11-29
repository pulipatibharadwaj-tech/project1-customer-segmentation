"""Helper functions for the credit card customer segmentation project.

All cleaning and feature-engineering steps live here so that every notebook
uses exactly the same logic (no copy-paste differences between notebooks).
"""
import numpy as np
import pandas as pd

RAW_PATH = "../data/raw/Project1_dataset.csv"
RANDOM_STATE = 42


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    """Load the raw dataset with the customer id as index."""
    return pd.read_csv(path).set_index("customer_id")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the data-quality issues found in the EDA (see notebook 01).

    1. cash_advance_frequency > 1 is impossible for a frequency -> cap at 1.
    2. min_payments is missing mostly for customers with payments == 0
       -> a missing minimum payment there means "nothing was due", so fill with 0.
       The few remaining missing values are filled with the median.
    3. One customer has no credit_limit -> dropped (utilisation cannot be computed).
    """
    df = df.copy()
    df["cash_advance_frequency"] = df["cash_advance_frequency"].clip(upper=1)
    no_payment = df["min_payments"].isna() & (df["payments"] == 0)
    df.loc[no_payment, "min_payments"] = 0
    df["min_payments"] = df["min_payments"].fillna(df["min_payments"].median())
    df = df.dropna(subset=["credit_limit"])
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create behaviour-based features describing HOW a customer uses the card.

    Ratios are used so that customers with similar behaviour but different
    spending levels end up close to each other. Money amounts are log-transformed
    because they are extremely right-skewed.
    """
    f = pd.DataFrame(index=df.index)

    # How much of the credit line is used (over-limit customers can exceed 1).
    f["utilisation"] = (df["balance_account"] / df["credit_limit"]).clip(upper=1.5)

    # Share of the money taken out as cash advance instead of purchases.
    total = df["purchases_amount"] + df["paid_advance"]
    f["cash_advance_share"] = np.where(total > 0, df["paid_advance"] / total, 0)

    # Share of purchases paid in installments (a few rows exceed 1 -> data error, capped).
    f["installment_ratio"] = np.where(
        df["purchases_amount"] > 0, df["installments"] / df["purchases_amount"], 0
    ).clip(max=1)

    # Behaviour columns that are already ratios (0-1).
    f["full_payment_prc"] = df["full_payment_prc"]
    f["purchases_frequency"] = df["purchases_frequency"]
    f["cash_advance_frequency"] = df["cash_advance_frequency"]

    # Size of activity, log-transformed because of extreme skew.
    f["log_purchases"] = np.log1p(df["purchases_amount"])
    f["log_cash_advance"] = np.log1p(df["paid_advance"])
    f["log_balance"] = np.log1p(df["balance_account"])
    f["log_credit_limit"] = np.log1p(df["credit_limit"])

    avg_purchase = np.where(df["nr_purchases"] > 0,
                            df["purchases_amount"] / df["nr_purchases"], 0)
    f["log_avg_purchase"] = np.log1p(avg_purchase)

    # How much customers pay compared with the minimum they owe.
    ratio = pd.Series(np.where(df["min_payments"] > 0,
                               df["payments"] / df["min_payments"], np.nan),
                      index=df.index)
    ratio = ratio.fillna(ratio.median()).clip(upper=20)
    f["log_payment_to_min"] = np.log1p(ratio)
    return f
