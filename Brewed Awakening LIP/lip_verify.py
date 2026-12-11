"""
lip_verify.py - Brewed Awakening LIP, independent math check (Pandas/NumPy/SciPy)

The dashboard (LIP.html) runs its analytics in the browser so it can be a single
standalone file. This script redoes the same cleaning rules and the same "Lift"
formula in Pandas so the two can be compared number by number.

Usage:  python lip_verify.py 6_month_transaction_log.csv
"""
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

path = sys.argv[1] if len(sys.argv) > 1 else "6_month_transaction_log.csv"
df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
raw_rows = len(df)

# ---------- 1. Data cleaning (same rules as the dashboard) ----------
fix = {
    "Best_Seller": {"Espreso": "Espresso", "Latee": "Latte", "Cappucino": "Cappuccino",
                    "Moacha": "Mocha", "Tee": "Tea"},
    "Payment_Method": {"Csh": "Cash", "Crdt Crd": "Credit Card", "Mobl Pay": "Mobile Pay",
                       "Loyalty Pnts": "Loyalty Points"},
}
for col, m in fix.items():
    df[col] = df[col].replace(m)
df["Payment_Method"] = df["Payment_Method"].fillna("Unknown")
df["Date"] = pd.to_datetime(df["Date"])
df["Member"] = df["Loyalty_Member"].astype(str).str.strip().str.lower().isin(["yes", "y", "true", "1"])

log = {
    "raw_rows": raw_rows,
    "missing_net_sales": int(df["Net_Sales"].isna().sum()),
    "missing_income": int(df["Income"].isna().sum()),
    "missing_payment": int((df["Payment_Method"] == "Unknown").sum()),
    "missing_txn_id": int(df["Transaction_ID"].isna().sum()),
    "duplicate_txn_ids": int(df["Transaction_ID"].dropna().duplicated().sum()),
    "exact_duplicate_rows": int(df.duplicated().sum()),
    "nonmember_paid_with_points": int(((~df["Member"]) & (df["Payment_Method"] == "Loyalty Points")).sum()),
    "days_covered": round((df["Date"].max() - df["Date"].min()).total_seconds() / 86400, 1),
}
# a customer ID that shows different ages/genders/incomes = unreliable profile
prof = df.groupby("Customer_ID")[["Age", "Gender"]].nunique()
log["customers_with_conflicting_profiles"] = int((prof > 1).any(axis=1).sum())
log["customers"] = int(df["Customer_ID"].nunique())

# ---------- 2. Lift algorithm ----------
def group_stats(g):
    sales = g["Net_Sales"].dropna()           # null sales excluded from spend, NOT imputed
    freq = len(g) / g["Customer_ID"].nunique()  # all visits count toward frequency
    return {"transactions": len(g), "customers": int(g["Customer_ID"].nunique()),
            "avg_spend": sales.mean(), "frequency": freq, "value": freq * sales.mean()}

mem, non = group_stats(df[df["Member"]]), group_stats(df[~df["Member"]])
lift_pct = (mem["value"] / non["value"] - 1) * 100
a = df.loc[df["Member"], "Net_Sales"].dropna()
b = df.loc[~df["Member"], "Net_Sales"].dropna()
t = stats.ttest_ind(a, b, equal_var=False)

# robustness: customers who were members on EVERY visit vs NEVER a member
share = df.groupby("Customer_ID")["Member"].transform("mean")
always, never = group_stats(df[share == 1]), group_stats(df[share == 0])
robust_lift_pct = (always["value"] / never["value"] - 1) * 100

# ---------- 3. Traffic / heatmap check ----------
hourly = df.groupby(df["Date"].dt.hour).size()
cv = hourly.std(ddof=0) / hourly.mean()

# ---------- 4. Persona ----------
df["AgeBand"] = pd.cut(df["Age"], [0, 24, 34, 44, 54, 200], labels=["18-24", "25-34", "35-44", "45-54", "55+"])
df["IncomeBand"] = pd.cut(df["Income"], [0, 40000, 60000, 80000, 100000, 1e9],
                          labels=["<$40k", "$40-60k", "$60-80k", "$80-100k", "$100k+"])
mdf = df[df["Member"]]
persona = {
    "gender": mdf["Gender"].value_counts(normalize=True).round(3).to_dict(),
    "top_age_band": str(mdf["AgeBand"].value_counts().idxmax()),
    "top_income_band": str(mdf["IncomeBand"].value_counts().idxmax()),
    "median_income": float(mdf["Income"].median()),
}

out = {
    "integrity": log,
    "members": mem, "non_members": non, "lift_pct": lift_pct,
    "welch_t": float(t.statistic), "welch_p": float(t.pvalue), "welch_df": float(t.df),
    "robust_always": always, "robust_never": never, "robust_lift_pct": robust_lift_pct,
    "hourly_cv": float(cv),
    "location_revenue": df.groupby("Location")["Net_Sales"].sum().round(2).to_dict(),
    "product_avg_ticket": df.groupby("Best_Seller")["Net_Sales"].mean().round(2).to_dict(),
    "persona": persona,
}
print(json.dumps(out, indent=2, default=float))
