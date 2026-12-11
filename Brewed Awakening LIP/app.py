"""
Brewed Awakening - Loyalty Intelligence Platform (LIP) v1.0  |  Python / Streamlit version

Same logic as LIP.html, built on the PRD's Python stack:
  Backend:   Streamlit
  Analytics: Pandas / NumPy / SciPy (lift, Welch t-test) + scikit-free k-means in NumPy
  Reporting: FPDF (fpdf2) for the Strategy Brief PDF
  Charts:    Matplotlib

Run:  pip install -r requirements.txt
      streamlit run app.py
"""
import io
import difflib
from datetime import date

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fpdf import FPDF
from fpdf.fonts import FontFace

MEMBER, NON = "#257de0", "#f47230"
BROWN = (91, 58, 34)

# =====================================================================
# 1. DATA CLEANING
# =====================================================================
ALIASES = {
    "cust": ["customerid", "custid", "customer"],
    "date": ["date", "datetime", "timestamp", "transactiondate"],
    "loyalty": ["loyaltymember", "loyalty", "member", "ismember"],
    "sales": ["netsales", "sales", "amount", "total", "spend"],
    "txn": ["transactionid", "txnid", "orderid"],
    "pay": ["paymentmethod", "payment"],
    "age": ["age"], "gender": ["gender", "sex"], "income": ["income", "annualincome"],
    "loc": ["location", "store", "branch"], "prod": ["bestseller", "product", "drink"],
}
PRODUCTS = ["Espresso", "Latte", "Cappuccino", "Mocha", "Tea", "Americano", "Cold Brew", "Macchiato"]
PAYMENTS = ["Cash", "Credit Card", "Debit Card", "Mobile Pay", "Loyalty Points", "Gift Card"]


def map_columns(cols):
    norm = {c: "".join(ch for ch in str(c).lower() if ch.isalnum()) for c in cols}
    out = {}
    for key, al in ALIASES.items():
        for c, n in norm.items():
            if n in al:
                out[key] = c
                break
    return out


def fuzzy_fix(series, choices):
    """Correct typos to the closest known value (e.g. 'Latee' -> 'Latte'). Returns fixed series + fix counts."""
    fixes = {}
    lower = {c.lower(): c for c in choices}

    def one(v):
        if pd.isna(v) or str(v).strip() == "":
            return np.nan
        s = str(v).strip()
        if s.lower() in lower:
            return lower[s.lower()]
        m = difflib.get_close_matches(s.lower(), list(lower), n=1, cutoff=0.55)
        if m:
            fixes[f"{s} -> {lower[m[0]]}"] = fixes.get(f"{s} -> {lower[m[0]]}", 0) + 1
            return lower[m[0]]
        return s.title()

    return series.map(one), fixes


def clean(raw: pd.DataFrame):
    df = raw.copy()
    col = map_columns(df.columns)
    missing = [k for k in ("cust", "loyalty", "sales") if k not in col]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}. Found: {list(df.columns)}")
    log = []

    def L(check, found, action, impact):
        log.append({"Check": check, "Found": found, "Action taken": action, "Impact": impact})

    n_raw = len(df)
    df = df.dropna(how="all")
    out = pd.DataFrame({"cust": df[col["cust"]].astype(str).str.strip()})
    flag = df[col["loyalty"]].astype(str).str.strip().str.lower()
    out["member"] = flag.map(lambda s: True if s in ("yes", "y", "true", "1") else False if s in ("no", "n", "false", "0") else np.nan)
    bad_flag = int(out["member"].isna().sum())
    out["sales"] = pd.to_numeric(df[col["sales"]].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    out["date"] = pd.to_datetime(df[col["date"]], errors="coerce") if "date" in col else pd.NaT
    out["age"] = pd.to_numeric(df[col["age"]], errors="coerce") if "age" in col else np.nan
    out["income"] = pd.to_numeric(df[col["income"]], errors="coerce") if "income" in col else np.nan
    if "gender" in col:
        g = df[col["gender"]].astype(str).str.strip().str.lower()
        out["gender"] = g.map(lambda s: "Female" if s in ("f", "female", "woman") else "Male" if s in ("m", "male", "man") else "Unknown")
    else:
        out["gender"] = "Unknown"
    out["loc"] = df[col["loc"]].astype(str).str.strip() if "loc" in col else "All stores"
    prod_fix, pay_fix = {}, {}
    if "prod" in col:
        out["prod"], prod_fix = fuzzy_fix(df[col["prod"]], PRODUCTS)
    else:
        out["prod"] = "Unknown"
    if "pay" in col:
        out["pay"], pay_fix = fuzzy_fix(df[col["pay"]], PAYMENTS)
        out["pay"] = out["pay"].fillna("Unknown")
    else:
        out["pay"] = "Unknown"
    out["txn"] = pd.to_numeric(df[col["txn"]], errors="coerce") if "txn" in col else np.nan

    L("Rows read", f"{n_raw:,} rows, {raw.shape[1]} columns", f"{len(out) - bad_flag:,} rows kept", "Low")
    if bad_flag:
        L("Unreadable loyalty flag", f"{bad_flag:,} rows", "Excluded - must be member or non-member", "High")
    out = out[out["member"].notna()].copy()
    out["member"] = out["member"].astype(bool)
    n = len(out)

    ns = int(out["sales"].isna().sum())
    L("Missing Net_Sales", f"{ns:,} rows ({ns / n:.1%})",
      "Kept as a visit (counts toward frequency) but left out of spend averages. Not imputed.", "High" if ns / n > .05 else "Medium")
    if "income" in col:
        ni = int(out["income"].isna().sum())
        L("Missing Income", f"{ni:,} rows ({ni / n:.1%})",
          "Labelled Unknown - skipped only for income band and clustering. No crash, no fill-in.", "Medium")
    else:
        L("Income column", "Not in file", "Persona built from age and gender only", "Medium")
    npay = int((out["pay"] == "Unknown").sum())
    if npay:
        L("Missing Payment_Method", f"{npay:,} rows", "Labelled Unknown (not used in the lift)", "Low")
    if "txn" in col:
        ids = out["txn"]
        L("Transaction_ID problems",
          f"{int(ids.isna().sum())} blank, {int(ids.dropna().duplicated().sum())} duplicated, max ID {int(ids.max()):,}",
          "IDs unreliable - rows keyed by position. Duplicate-ID rows are different visits, so kept.", "Medium")
    dup = int(out.duplicated(subset=["cust", "date", "sales", "prod", "loc"]).sum())
    L("Exact duplicate transactions", f"{dup}", "None found" if not dup else "Flagged, kept", "Low" if not dup else "Medium")
    if prod_fix:
        L("Misspelled product names", "; ".join(f"{k} ({v})" for k, v in prod_fix.items()), "Auto-corrected by closest spelling", "Low")
    if pay_fix:
        L("Abbreviated payment methods", "; ".join(f"{k} ({v})" for k, v in pay_fix.items()), "Auto-corrected by closest spelling", "Low")
    pts = int(((~out["member"]) & (out["pay"] == "Loyalty Points")).sum())
    if pts:
        L("Non-members paying with loyalty points", f"{pts} visits", "Logically impossible - member flag has errors. Kept as recorded.", "High")
    prof = out.groupby("cust")[["age", "gender"]].nunique()
    conflict = int((prof > 1).any(axis=1).sum())
    ncust = out["cust"].nunique()
    if conflict:
        L("Same Customer_ID, different age/gender", f"{conflict} of {ncust} customers", "Demographics analysed per visit", "High")
    flip = int((out.groupby("cust")["member"].nunique() > 1).sum())
    if flip:
        L("Member on some visits, not others", f"{flip} of {ncust} customers", "Robustness test: always vs never members", "High")
    days = None
    if out["date"].notna().any():
        days = (out["date"].max() - out["date"].min()).total_seconds() / 86400
        L("Date coverage", f"{out['date'].min():%Y-%m-%d} to {out['date'].max():%Y-%m-%d} ({days:.0f} days)",
          f"Labelled 6 months but covers about {days / 7:.0f} weeks - short-term snapshot" if days < 150 else "OK",
          "High" if days < 150 else "Low")
    return out, pd.DataFrame(log), days


# =====================================================================
# 2. ANALYSIS
# =====================================================================
def group_stats(g):
    s = g["sales"].dropna()
    s = s[s > 0]
    freq = len(g) / g["cust"].nunique()
    se = s.std() / np.sqrt(len(s))
    return {"visits": len(g), "customers": g["cust"].nunique(), "n": len(s), "spend": s.mean(), "sd": s.std(),
            "lo": s.mean() - 1.96 * se, "hi": s.mean() + 1.96 * se, "freq": freq, "value": freq * s.mean(), "sales": s}


def kmeans(X, k=3, iters=100):
    """Plain NumPy k-means with fixed starting points (income quantiles) so results repeat."""
    order = np.argsort(X[:, 1])
    cents = X[order[[int((2 * j + 1) * len(X) / (2 * k)) for j in range(k)]]].copy()
    lab = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        new = ((X[:, None, :] - cents[None]) ** 2).sum(-1).argmin(1)
        if (new == lab).all() and _ > 0:
            break
        lab = new
        cents = np.array([X[lab == j].mean(0) if (lab == j).any() else cents[j] for j in range(k)])
    return lab


def analyze(df):
    M, N = df[df["member"]], df[~df["member"]]
    gm, gn = group_stats(M), group_stats(N)
    lift = gm["value"] / gn["value"] - 1
    t = stats.ttest_ind(gm["sales"], gn["sales"], equal_var=False)
    share = df.groupby("cust")["member"].transform("mean")
    ra, rn = group_stats(df[share == 1]), group_stats(df[share == 0])
    robust = {"a": ra, "n": rn, "lift": ra["value"] / rn["value"] - 1}

    d = df[df["date"].notna()].copy()
    d["hour"] = d["date"].dt.hour
    hourly = d.groupby("hour").size().reindex(range(24), fill_value=0)
    cv = hourly.std(ddof=0) / hourly.mean()
    flat = cv < 0.10 and (hourly > 0).sum() >= 20
    heat = d.pivot_table(index="loc", columns="hour", values="cust", aggfunc="size", fill_value=0).reindex(columns=range(24), fill_value=0)

    loc = df.groupby("loc").agg(visits=("cust", "size"), revenue=("sales", "sum"), avg=("sales", "mean"),
                                member_share=("member", "mean")).sort_values("revenue", ascending=False)
    prod = df.groupby("prod")["sales"].mean().sort_values(ascending=False)

    df = df.copy()
    df["age_band"] = pd.cut(df["age"], [0, 24, 34, 44, 54, 200], labels=["18-24", "25-34", "35-44", "45-54", "55+"])
    df["inc_band"] = pd.cut(df["income"], [0, 40000, 60000, 80000, 100000, 1e12],
                            labels=["<$40k", "$40-60k", "$60-80k", "$80-100k", "$100k+"])
    Mx = df[df["member"]]
    g = Mx["gender"].value_counts(normalize=True)
    a = Mx["age_band"].value_counts(normalize=True)
    inc = Mx["inc_band"].value_counts()
    persona = {"gender": g.index[0], "g_share": g.iloc[0], "age": str(a.index[0]), "a_share": a.iloc[0],
               "income": str(inc.index[0]) if len(inc) else None, "med_income": Mx["income"].median()}

    clusters = None
    pts = Mx.dropna(subset=["age", "income"])
    if len(pts) >= 30:
        X = np.column_stack([(pts["age"] - pts["age"].mean()) / pts["age"].std(),
                             (pts["income"] - pts["income"].mean()) / pts["income"].std()])
        pts = pts.assign(cluster=kmeans(X))
        clusters = pts.groupby("cluster").agg(size=("cust", "size"), age=("age", "mean"), income=("income", "mean"),
                                              female=("gender", lambda s: (s == "Female").mean()), spend=("sales", "mean"))
        clusters["share"] = clusters["size"] / clusters["size"].sum()
        clusters = clusters.sort_values("size", ascending=False)
        clusters["name"] = [("Higher-income" if r.income >= 80000 else "Budget" if r.income < 50000 else "Middle-income")
                            + (" young adults" if r.age < 35 else " mid-career" if r.age < 50 else " older regulars")
                            for r in clusters.itertuples()]
    return dict(gm=gm, gn=gn, lift=lift, t=t, robust=robust, hourly=hourly, cv=cv, flat=flat, heat=heat,
                loc=loc, prod=prod, persona=persona, clusters=clusters)


def interpret(A):
    gm, gn, lift, p = A["gm"], A["gn"], A["lift"], A["t"].pvalue
    if lift > 0.05:
        badge, head = "IT WORKS", "Yes - the loyalty program is paying off."
    elif lift >= -0.05:
        badge, head = "BREAK-EVEN", "It's a wash - the program is roughly breaking even."
    else:
        badge, head = "NOT WORKING", "No - the program is costing more than it brings in."
    diff = gm["spend"] - gn["spend"]
    body = (f"Over the period, a member customer was worth ${gm['value']:.2f} vs ${gn['value']:.2f} for a non-member "
            f"({lift:+.1%}). Members came back {'more' if gm['freq'] > gn['freq'] else 'less'} often "
            f"({gm['freq']:.2f} vs {gn['freq']:.2f} visits per customer) and spent ${abs(diff):.2f} "
            f"{'less' if diff < 0 else 'more'} per visit (${gm['spend']:.2f} vs ${gn['spend']:.2f}) - "
            + (f"a real difference (p = {p:.3f})." if p < 0.05 else f"a gap small enough to be random noise (p = {p:.2f}).")
            + (" The card wins on visits, not bigger tickets." if lift > 0.05 else ""))
    top, low = A["loc"].index[0], A["loc"]["avg"].idxmin()
    top_prod = A["prod"].index[0]
    acts = []
    if diff < 0:
        acts.append(("Change the reward, keep the card.",
                     f"Members spend ${abs(diff):.2f} less per visit - the discount is eating some of the gain. Swap the flat "
                     f"discount for a 'spend ${int(np.ceil(gn['spend']))}, earn a point' rule and bundle a pastry with a "
                     f"{top_prod.lower()} (highest ticket at ${A['prod'].iloc[0]:.2f}) so members trade up."))
    else:
        acts.append(("Grow the program.", f"Members spend as much or more and visit more often - push sign-ups and bundle a pastry with a {top_prod.lower()}."))
    L = A["loc"]
    acts.append((f"Make {top} the loyalty flagship; upsell at {low}.",
                 f"{top} brings in the most sales (${L.loc[top, 'revenue']:,.2f}, {L.loc[top, 'member_share']:.0%} member visits) - "
                 f"launch new perks there first. {low} has the lowest average ticket (${L.loc[low, 'avg']:.2f}), so train staff on add-ons."))
    if A["flat"]:
        acts.append(("Don't change store hours yet - fix the data first.",
                     f"Visits are spread evenly across all 24 hours (about {A['hourly'].mean():.0f} each hour), which looks like a "
                     "system timestamp, not real traffic. Fix the register clock and give each customer one loyalty ID, then run a "
                     "90-day test (card at 2 stores, not the other 2) before setting next year's budget."))
    else:
        ph = int(A["hourly"].idxmax())
        best = A["heat"][ph].idxmax()
        acts.append((f"Staff up at {best} around {ph}:00.", f"Busiest hour in the data ({A['hourly'].max()} visits)."))
    return dict(badge=badge, head=head, body=body, acts=acts)


METHOD = [
    "1. Business understanding - Is a loyalty customer worth more than a regular customer after the discount? Success = members' Frequency x Spend is higher.",
    "2. Data understanding - Columns matched by name; every problem found is written to the Data Integrity Log.",
    "3. Data preparation - Typos fixed by closest spelling. Missing sales are NOT filled in: the visit counts toward frequency but not average spend. Missing income is labelled Unknown and skipped only where income is needed.",
    "4. Modeling - Average Spend = mean Net_Sales of visits with a recorded sale. Frequency = visits / unique customers in the group. Lift = (Freq x Spend members) / (Freq x Spend non-members) - 1. Welch's t-test checks if spend per visit differs. Robustness test repeats the lift with always-members vs never-members. Persona = most common gender, age band, income band of member visits, plus k-means (k = 3) on standardized age and income.",
    "5. Evaluation - Numbers cross-checked against the browser version (LIP.html) and lip_verify.py. Traffic is tested for flatness before naming a peak hour.",
    "6. Deployment - Streamlit app with a one-click FPDF Strategy Brief.",
]


# =====================================================================
# 3. CHARTS (Matplotlib - used on screen and in the PDF)
# =====================================================================
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#d9cbbb")
    ax.spines["bottom"].set_color("#d9cbbb")
    ax.grid(axis="y", color="#efe7dc")
    ax.set_axisbelow(True)


def chart_spend(A):
    gm, gn = A["gm"], A["gn"]
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=150)
    vals = [gm["spend"], gn["spend"]]
    err = [[gm["spend"] - gm["lo"], gn["spend"] - gn["lo"]], [gm["hi"] - gm["spend"], gn["hi"] - gn["spend"]]]
    ax.bar(["Members", "Non-members"], vals, color=[MEMBER, NON], width=0.55, yerr=err, capsize=8)
    for i, v in enumerate(vals):
        ax.text(i, [gm["hi"], gn["hi"]][i] + 0.3, f"${v:.2f}", ha="center", fontweight="bold")
    ax.set_ylabel("Avg net sale per visit ($)")
    ax.set_title("Loyalty Lift: average spend per visit (95% CI)", fontsize=10)
    ax.set_ylim(0, max(gm["hi"], gn["hi"]) * 1.18)
    _style(ax)
    fig.tight_layout()
    return fig


def chart_value(A):
    gm, gn = A["gm"], A["gn"]
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=150)
    vals = [gm["value"], gn["value"]]
    ax.bar(["Members", "Non-members"], vals, color=[MEMBER, NON], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.4, f"${v:.2f}", ha="center", fontweight="bold")
    ax.set_ylabel("Frequency x Spend ($)")
    ax.set_title("Value per customer (visits x avg spend)", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.18)
    _style(ax)
    fig.tight_layout()
    return fig


def chart_dist(A):
    a, b = A["gm"]["sales"], A["gn"]["sales"]
    lo, hi = np.floor(min(a.min(), b.min()) / 2) * 2, np.ceil(max(a.max(), b.max()) / 2) * 2
    bins = np.arange(lo, hi + 2, 2)
    ha, _ = np.histogram(a, bins)
    hb, _ = np.histogram(b, bins)
    x = np.arange(len(ha))
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    ax.bar(x - 0.2, ha / ha.sum() * 100, 0.38, color=MEMBER, label="Members")
    ax.bar(x + 0.2, hb / hb.sum() * 100, 0.38, color=NON, label="Non-members")
    ax.set_xticks(x, [f"${int(bins[i])}-{int(bins[i + 1])}" for i in range(len(ha))], fontsize=8)
    ax.set_ylabel("% of group's visits")
    ax.set_title("Spending variance between groups", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    return fig


def chart_heat(A):
    h = A["heat"]
    fig, ax = plt.subplots(figsize=(9, 2.4), dpi=150)
    im = ax.imshow(h.values, aspect="auto", cmap="Blues")
    ax.set_yticks(range(len(h.index)), h.index, fontsize=8)
    ax.set_xticks(range(0, 24, 3), [f"{x}:00" for x in range(0, 24, 3)], fontsize=8)
    ax.set_title("Heatmap: transactions by location x hour", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    fig.tight_layout()
    return fig


def chart_loc(A):
    L = A["loc"].sort_values("revenue")
    fig, ax = plt.subplots(figsize=(5, 2.8), dpi=150)
    ax.barh(L.index, L["revenue"], color="#8a5a35")
    for i, v in enumerate(L["revenue"]):
        ax.text(v + 30, i, f"${v:,.0f}", va="center", fontsize=8)
    ax.set_xlim(0, L["revenue"].max() * 1.2)
    ax.set_title("Net sales by location", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def fig_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


# =====================================================================
# 4. PDF STRATEGY BRIEF (FPDF)
# =====================================================================
def latin(s):
    return (str(s).replace("—", "-").replace("–", "-").replace("’", "'").replace("→", "->")
            .replace("×", "x").encode("latin-1", "replace").decode("latin-1"))


class Brief(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(107, 90, 76)
        self.cell(0, 5, f"Brewed Awakening - LIP v1.0 Strategy Brief - page {self.page_no()}/{{nb}}", align="C")


def make_pdf(df, log, A, I, source="6_month_transaction_log.csv"):
    pdf = Brief(format="Letter")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(True, margin=16)
    W = pdf.w - 30

    def band(title, sub):
        pdf.set_fill_color(*BROWN)
        pdf.rect(0, 0, pdf.w, 24, "F")
        pdf.set_xy(15, 6)
        pdf.set_text_color(255)
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 7, latin(title))
        pdf.set_xy(15, 14)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.cell(0, 5, latin(sub))
        pdf.set_xy(15, 32)

    def h2(t):
        pdf.ln(3)
        pdf.set_text_color(*BROWN)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 7, latin(t), new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(230, 220, 207)
        pdf.line(15, pdf.get_y(), 15 + W, pdf.get_y())
        pdf.ln(2)

    def para(t, size=9.5, bold=False, color=(42, 29, 20), x=15, w=None):
        pdf.set_x(x)
        pdf.set_font("Helvetica", "B" if bold else "", size)
        pdf.set_text_color(*color)
        pdf.multi_cell(w or W, size * 0.5, latin(t), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    pdf.set_left_margin(15)
    pdf.set_right_margin(15)
    gm, gn = A["gm"], A["gn"]

    # ---- SECTION A ----
    pdf.add_page()
    band("Strategy Brief: Is the Loyalty Card Worth It?",
         f"Brewed Awakening - generated {date.today():%B %d, %Y} from {source} ({len(df):,} transactions)")
    pdf.set_text_color(107, 90, 76)
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(0, 5, "SECTION A - EXECUTIVE SUMMARY (FOR SAM)", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    y0 = pdf.get_y()
    pdf.set_fill_color(251, 247, 241)
    pdf.rect(15, y0, W, 30, "F")
    vcol = (10, 125, 50) if I["badge"] == "IT WORKS" else (178, 106, 0)
    pdf.set_fill_color(*vcol)
    pdf.rect(15, y0, 1.5, 30, "F")
    pdf.set_xy(20, y0 + 4)
    pdf.set_font("Helvetica", "B", 7.5)
    pdf.set_text_color(*vcol)
    pdf.cell(40, 4, "THE VERDICT")
    pdf.set_xy(20, y0 + 10)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(40, 7, I["badge"])
    pdf.set_xy(62, y0 + 3)
    pdf.set_text_color(42, 29, 20)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.cell(0, 5, latin(I["head"]))
    pdf.set_xy(62, y0 + 9)
    pdf.set_font("Helvetica", "", 8.3)
    pdf.set_text_color(107, 90, 76)
    pdf.multi_cell(W - 50, 3.9, latin(I["body"]))
    pdf.set_y(max(pdf.get_y(), y0 + 30) + 4)

    tiles = [("LOYALTY LIFT", f"{A['lift']:+.1%}"), ("VALUE / CUSTOMER", f"${gm['value']:.2f} vs ${gn['value']:.2f}"),
             ("VISITS / CUSTOMER", f"{gm['freq']:.2f} vs {gn['freq']:.2f}"), ("SPEND / VISIT", f"${gm['spend']:.2f} vs ${gn['spend']:.2f}")]
    tw, ty = (W - 9) / 4, pdf.get_y()
    for i, (l, v) in enumerate(tiles):
        x = 15 + i * (tw + 3)
        pdf.set_draw_color(230, 220, 207)
        pdf.rect(x, ty, tw, 17)
        pdf.set_xy(x + 3, ty + 3)
        pdf.set_font("Helvetica", "B", 6.5)
        pdf.set_text_color(107, 90, 76)
        pdf.cell(tw, 3, l)
        pdf.set_xy(x + 3, ty + 9)
        pdf.set_font("Helvetica", "B", 14 if i == 0 else 10)
        pdf.set_text_color(42, 29, 20)
        pdf.cell(tw, 5, v)
    pdf.set_y(ty + 21)
    yc = pdf.get_y()
    pdf.image(fig_png(chart_spend(A)), x=15, y=yc, w=W / 2 - 2)
    pdf.image(fig_png(chart_value(A)), x=15 + W / 2 + 2, y=yc, w=W / 2 - 2)
    pdf.set_y(yc + (W / 2 - 2) * 3.2 / 5 + 2)

    P = A["persona"]
    h2("The Avatar: who is our customer?")
    who = "a woman" if P["gender"] == "Female" else "a man" if P["gender"] == "Male" else "a customer"
    para(f"Our core loyalty drinker is {who}, most often aged {P['age']}"
         + (f", earning {P['income']} (median member income ${P['med_income'] / 1000:.0f}k)" if P["income"] else "")
         + f". {P['g_share']:.0%} of member visits are {P['gender'].lower()}. Ages and incomes are spread fairly evenly, "
           "so the card appeals to a broad crowd rather than one niche.", size=10)
    if A["clusters"] is not None:
        c = A["clusters"].iloc[0]
        para(f"Largest cluster: {c['name']} (avg age {c['age']:.0f}, avg income ${c['income'] / 1000:.0f}k, {c['share']:.0%} of member visits).",
             size=8.5, color=(107, 90, 76))
    h2("Action items")
    for i, (t, d) in enumerate(I["acts"], 1):
        para(f"{i}. {t}", size=10, bold=True)
        para(d, size=8.8, color=(107, 90, 76), x=19, w=W - 4)

    # ---- SECTION B ----
    pdf.add_page()
    band("Section B: Data Appendix (for Walter)", "Data integrity, statistical proof and methodology")
    h2("B1. Data integrity log")
    widths = [38, 45, W - 38 - 45 - 18, 18]
    pdf.set_font("Helvetica", "B", 7.5)
    pdf.set_fill_color(251, 247, 241)
    pdf.set_text_color(107, 90, 76)
    with pdf.table(col_widths=widths, line_height=3.8, text_align="LEFT", borders_layout="HORIZONTAL_LINES",
                   headings_style=FontFace(emphasis="BOLD", color=(107, 90, 76), fill_color=(251, 247, 241))) as table:
        row = table.row()
        for h in ["CHECK", "FOUND", "ACTION TAKEN", "IMPACT"]:
            row.cell(h)
        pdf.set_font("Helvetica", "", 7.5)
        pdf.set_text_color(42, 29, 20)
        for r in log.itertuples(index=False):
            row = table.row()
            for v in r:
                row.cell(latin(v))

    h2("B2. Statistical proof")
    rows = [("", "Members", "Non-members"), ("Visits", f"{gm['visits']:,}", f"{gn['visits']:,}"),
            ("Unique customers", f"{gm['customers']:,}", f"{gn['customers']:,}"), ("Sales with $ amount (n)", f"{gm['n']:,}", f"{gn['n']:,}"),
            ("Mean spend per visit", f"${gm['spend']:.2f}", f"${gn['spend']:.2f}"), ("Standard deviation", f"${gm['sd']:.2f}", f"${gn['sd']:.2f}"),
            ("95% confidence interval", f"${gm['lo']:.2f} - ${gm['hi']:.2f}", f"${gn['lo']:.2f} - ${gn['hi']:.2f}"),
            ("Frequency (visits / customer)", f"{gm['freq']:.2f}", f"{gn['freq']:.2f}"), ("Frequency x Spend", f"${gm['value']:.2f}", f"${gn['value']:.2f}")]
    for i, (a, b, c) in enumerate(rows):
        pdf.set_font("Helvetica", "B" if i in (0, len(rows) - 1) else "", 8.5)
        pdf.set_text_color(42, 29, 20)
        pdf.cell(80, 4.6, a)
        pdf.cell(40, 4.6, b, align="R")
        pdf.cell(40, 4.6, c, align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    t = A["t"]
    para(f"Welch t-test (spend per visit): t = {t.statistic:.2f}, df = {t.df:.0f}, p = {t.pvalue:.3f}. "
         + ("Spend differs significantly." if t.pvalue < 0.05 else
            "The spend gap is not statistically significant - members and non-members spend about the same per visit. The lift comes from visit frequency."), size=8.8)
    R = A["robust"]
    para(f"Robustness check (customer level): {R['a']['customers']} always-members were worth ${R['a']['value']:.2f} vs "
         f"${R['n']['value']:.2f} for {R['n']['customers']} never-members (lift {R['lift']:+.1%}).", size=8.8)
    pdf.image(fig_png(chart_dist(A)), x=15, w=W * 0.85)
    pdf.ln(2)
    pdf.image(fig_png(chart_heat(A)), x=15, w=W)
    para(f"Reality check: visits are almost flat across all 24 hours ({A['hourly'].min()}-{A['hourly'].max()} per hour, "
         f"variation {A['cv']:.1%}). Real coffee traffic peaks in the morning, so the timestamps look system-generated. "
         "No hour-based recommendations were made." if A["flat"] else f"Peak hour: {int(A['hourly'].idxmax())}:00.",
         size=8.5, color=(107, 90, 76))
    pdf.image(fig_png(chart_loc(A)), x=15, w=W * 0.48)
    h2("B3. Methodology: how the Lift was calculated")
    for m in METHOD:
        para(m, size=8.5)
    return bytes(pdf.output())


# =====================================================================
# 5. STREAMLIT UI
# =====================================================================
def main():
    import streamlit as st

    st.set_page_config(page_title="LIP v1.0 - Brewed Awakening", page_icon="☕", layout="wide")
    st.title("☕ LIP v1.0 — Loyalty Intelligence Platform")
    st.caption("Brewed Awakening · Is the loyalty card worth the paper it's printed on?")

    up = st.file_uploader("Drag and drop 6_month_transaction_log.csv (or the .xlsx) here", type=["csv", "xlsx", "xls"])
    if up is None:
        st.info("Upload the transaction log to see the dashboard.")
        return
    try:
        raw = pd.read_csv(up) if up.name.lower().endswith(".csv") else pd.read_excel(up)
        df, log, days = clean(raw)
        A = analyze(df)
        I = interpret(A)
    except Exception as e:  # show a friendly message instead of crashing
        st.error(f"Could not analyse that file: {e}")
        return

    gm, gn = A["gm"], A["gn"]
    st.success(f"Loaded {up.name} — {len(df):,} transactions, {df['cust'].nunique()} customers"
               + (f", {days:.0f} days" if days else "") + ".")
    verdict_box = st.success if I["badge"] == "IT WORKS" else st.warning
    verdict_box(f"**{I['badge']}: {I['head']}**  \n{I['body']}")

    c = st.columns(4)
    c[0].metric("Loyalty lift", f"{A['lift']:+.1%}")
    c[1].metric("Value per customer", f"${gm['value']:.2f} vs ${gn['value']:.2f}")
    c[2].metric("Visits per customer", f"{gm['freq']:.2f} vs {gn['freq']:.2f}")
    c[3].metric("Avg spend per visit", f"${gm['spend']:.2f} vs ${gn['spend']:.2f}")
    st.caption(f"Members vs non-members. Spend gap p-value = {A['t'].pvalue:.3f} "
               + ("(significant)." if A['t'].pvalue < 0.05 else "(not significant)."))

    pdf_bytes = make_pdf(df, log, A, I, up.name)
    st.download_button("Generate Strategy Brief", pdf_bytes, file_name="Brewed_Awakening_Strategy_Brief.pdf",
                       mime="application/pdf", type="primary")

    l, r = st.columns(2)
    l.pyplot(chart_spend(A))
    r.pyplot(chart_value(A))
    st.subheader("The Heatmap — peak hours and top locations")
    if A["flat"]:
        st.warning(f"Reality check — no real peak hours. Every hour has {A['hourly'].min()}-{A['hourly'].max()} visits "
                   f"(variation {A['cv']:.1%}). These timestamps look machine-generated, so LIP won't recommend hour changes.")
    l, r = st.columns([2, 1])
    l.pyplot(chart_heat(A))
    r.pyplot(chart_loc(A))
    l, r = st.columns(2)
    l.pyplot(chart_dist(A))
    with r:
        P = A["persona"]
        st.subheader("Who is our customer?")
        st.write(f"Our core loyalty drinker is **{'a woman' if P['gender'] == 'Female' else 'a man'}**, most often aged "
                 f"**{P['age']}**" + (f", earning **{P['income']}** (median ${P['med_income'] / 1000:.0f}k)" if P["income"] else "") + ".")
        if A["clusters"] is not None:
            show = A["clusters"][["name", "share", "age", "income", "female", "spend"]].rename(
                columns={"name": "Cluster", "share": "Share", "age": "Avg age", "income": "Avg income", "female": "Female", "spend": "Avg spend"})
            st.dataframe(show.style.format({"Share": "{:.0%}", "Avg age": "{:.0f}", "Avg income": "${:,.0f}",
                                            "Female": "{:.0%}", "Avg spend": "${:.2f}"}), hide_index=True)
    st.subheader("Action items")
    for i, (t, d) in enumerate(I["acts"], 1):
        st.markdown(f"**{i}. {t}**  \n{d}")
    st.subheader("Data integrity log")
    st.dataframe(log, hide_index=True, use_container_width=True)
    with st.expander("Methodology (CRISP-DM)"):
        for m in METHOD:
            st.write(m)


if __name__ == "__main__":
    main()
