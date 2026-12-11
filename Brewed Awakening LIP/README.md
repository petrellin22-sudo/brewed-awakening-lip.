# Brewed Awakening – Loyalty Intelligence Platform (LIP) v1.0

**Nicholas Petrelli · Full Stack Data Developer case study**

## What this is

Walter asked for "something that proves this program is worth the paper it's printed on," so I built LIP. It's one HTML file that works with no install and no internet connection. You drop the transaction log on it, and it:

1. cleans the data and writes down every problem it finds (the Data Integrity Log)
2. calculates the Loyalty Lift (Frequency × Spend for members vs. non-members)
3. shows the dashboard: the Loyalty Lift bar chart, the location × hour heatmap, top locations, the spending distribution, and the customer persona
4. builds a 4-page PDF Strategy Brief when you click **Generate Strategy Brief**. Section A is for Sam and Section B is for Walter.

## Files in the repo

| File | What it is |
|---|---|
| `LIP.html` | The proof of concept. Open it in Chrome or Edge, drag in the CSV (or click "Use the Brewed Awakening sample data"). |
| `README.md` | This file. |
| `6_month_transaction_log.csv` | The Brewed Awakenings Dirty.xlsx file saved as the CSV name the PRD asks for. The app reads the .xlsx too. |
| `app.py` | The Python version of LIP, built on the PRD's stack: Streamlit backend, Pandas/NumPy analytics, FPDF PDF report. |
| `requirements.txt` | Python packages for `app.py`. |
| `lip_verify.py` | A short Pandas/NumPy/SciPy script I used to check the dashboard's math on its own. Run it with `python lip_verify.py 6_month_transaction_log.csv` |

## Tech stack: two versions of the same tool

The PRD asks for a Python backend (Flask/FastAPI/Streamlit) **and** for the proof of concept to be a *self-contained, standalone HTML file*. A Python server can't live inside one HTML file, so I built both.

**1. `LIP.html` (the required standalone proof of concept)**
- **Frontend:** HTML5/CSS3, responsive layout, drag-and-drop upload
- **Analytics engine:** JavaScript port of the Pandas logic, with Chart.js for the charts
- **Parsing:** PapaParse (CSV) and SheetJS (Excel)
- **Reporting:** jsPDF (the JavaScript version of FPDF)
- All of the libraries are built into the file, so it works offline with nothing to install.

**2. `app.py` (the Python backend version)**
- **Backend/UI:** Streamlit (drag-and-drop uploader, metrics, charts, "Generate Strategy Brief" download button)
- **Analytics engine:** Pandas/NumPy for cleaning, the Lift formula and segmentation; SciPy for the Welch t-test; k-means written in NumPy
- **Charts:** Matplotlib (the same charts go on the screen and in the PDF)
- **Reporting:** FPDF (fpdf2) builds the Strategy Brief with Section A for Sam and Section B for Walter
- **To run it:**
  ```
  pip install -r requirements.txt
  streamlit run app.py
  ```
  Then drag `6_month_transaction_log.csv` into the upload box.

Both versions follow the same cleaning rules and formulas and give the same results (+25.8% lift, $26.47 vs $21.04).

## CRISP-DM workflow

| Phase | What I did |
|---|---|
| 1. Business Understanding | Sam thinks the card builds community. Walter thinks it gives away coffee. The question I tested: is Frequency × Spend higher for members than non-members? |
| 2. Data Understanding | 1,035 rows, 12 columns. I profiled every column for nulls, typos, duplicates and value ranges (see the Data Integrity Log). |
| 3. Data Preparation | Fixed typos, labeled missing values, kept rows instead of deleting them (details below). |
| 4. Modeling | Lift formula, Welch's t-test, a customer-level robustness check, a demographic persona and k-means clusters (k = 3) on age and income. |
| 5. Evaluation | Checked every number against the Pandas script, and checked whether the heatmap's "peak hours" are real (they aren't, see below). |
| 6. Deployment | A single HTML file and a Streamlit app, each with a one-click PDF brief. |

### How missing and dirty data is handled

| Problem | Count | What LIP does |
|---|---|---|
| Net_Sales missing | 104 rows (10%) | The visit still counts toward **frequency** but is left out of **average spend**. I did not fill these in, because a made-up sales number would bias the result. |
| Income missing | 104 rows (10%) | Labeled "Unknown". It is only skipped for the income band and clustering. The app doesn't crash and doesn't fill in the average. |
| Payment_Method missing | 104 rows | Labeled "Unknown" (payment isn't part of the lift). |
| Transaction_ID | 28 blank, 17 duplicate IDs, one ID of 1301 in a 1,035-row file | The IDs aren't reliable, so rows are tracked by position. Duplicate-ID rows have different customers and times, so they're real visits and I kept them. |
| Misspellings | Espreso, Latee, Cappucino, Moacha, Tee, Csh, Crdt Crd, Mobl Pay, Loyalty Pnts | Auto-corrected by closest-spelling match (not a hard-coded list), so new typos get caught too. |
| Non-members paying with loyalty points | 97 visits | This shouldn't be possible. I flagged it as High impact, because it means the member flag has errors. |
| Same Customer_ID with different age or gender | 246 of 288 customers | Demographics are analyzed per visit, not per customer. |
| Customers marked member on some visits and not others | 195 of 288 customers | I added a stricter robustness test that only uses "always member" vs. "never member" customers. |

The app also handles a file with the Income column completely missing: I tested it, and it builds the persona from age and gender only. It also handles files with different column names like "Net Sales" or "net_sales", and a file with no header row shows a clear error message instead of crashing.

## The Reality Check

**Did the AI identify the busy times correctly, or did it hallucinate?**

The AI's first instinct was to do what the PRD hints at: find the peak hour and recommend something like "extend hours at Location B." When I looked at the hourly counts, though, every hour of the day had **43 or 44 transactions**, including 3 a.m. The timestamps go up by exactly one hour per row, all day and all night, for 43 days. Real coffee shops are slammed at 8 a.m. and dead at 3 a.m., so these timestamps are basically a row counter, not real foot traffic. Any "peak hour" pulled from this data would be made up.

So I changed the logic. LIP measures how much traffic varies from hour to hour (here it's only 0.8%). If the traffic is that flat, LIP shows a warning on the heatmap and **won't recommend changing store hours**. Instead it recommends fixing the register clock first. If someone loads a file with real traffic patterns, it will name the actual peak hour and store.

I also caught two other things the AI didn't flag at first:

- The file is called "6 month" transaction log, but it only covers **Jan 1 to Feb 13, 2024 (43 days)**, about 6 weeks.
- One transaction per hour across 5 stores is way too low for a real chain, so this looks like a sample or test extract, not the full sales history. (The case says five locations, but the data only has four: Campus, Downtown, Mall and Suburbs.)

**How did I verify the math?**

I had the HTML dashboard, the Streamlit app and a separate Pandas script (`lip_verify.py`) each calculate everything on their own, then compared the results:

| Number | HTML (JavaScript) | Streamlit app (`app.py`) | `lip_verify.py` | Match |
|---|---|---|---|---|
| Member avg spend | $11.01 | $11.01 | 11.0120 | ✓ |
| Non-member avg spend | $11.52 | $11.52 | 11.5249 | ✓ |
| Member visits per customer | 2.40 | 2.40 | 2.4038 | ✓ |
| Non-member visits per customer | 1.83 | 1.83 | 1.8257 | ✓ |
| Member Frequency × Spend | $26.47 | $26.47 | 26.4703 | ✓ |
| Non-member Frequency × Spend | $21.04 | $21.04 | 21.0409 | ✓ |
| Lift | +25.8% | +25.8% | 25.80% | ✓ |
| Welch t-test p-value | 0.145 | 0.145 | 0.1446 | ✓ |
| Robustness lift (always vs. never members) | +34.4% | +34.4% | 34.41% | ✓ |
| Hourly variation | 0.8% | 0.8% | 0.77% | ✓ |

I also checked the lift formula by hand: 637 member visits ÷ 265 member customers = 2.40 visits, and 2.40 × $11.01 = $26.47. For non-members, 398 ÷ 218 = 1.83 visits, and 1.83 × $11.52 = $21.04. Then $26.47 ÷ $21.04 = 1.258, so the lift is **+25.8%**.

## The Verdict

**The loyalty program is a success, with an asterisk.**

- Members are worth **$26.47** each over the period vs. **$21.04** for non-members, a **25.8% lift**. That passes Walter's test (Frequency × Spend is higher for members).
- The win comes from **visits, not bigger orders**. Members came back 2.40 times vs. 1.83. Per visit, members actually spent $0.51 *less* ($11.01 vs. $11.52), but that gap isn't statistically significant (p = 0.145), so it could just be noise. It's still a sign the discount is costing a little.
- The stricter test (only customers who were *always* members vs. *never* members) shows an even bigger lift (+34.4%), so the result isn't just caused by the messy member flags.

**The asterisk:** this is 6 weeks of data, not 6 months. The member flag has errors (97 non-members "paid with loyalty points"), and it isn't a controlled test. Some of that lift could be because people who already love the coffee are the ones who sign up. So my recommendation to Walter is: approve the budget, but change the reward and test it properly.

**The 3 action items from the brief:**

1. **Change the reward, keep the card.** Switch from a flat discount to "spend $12, earn a point" and bundle a pastry with a latte (the highest average ticket at $11.74), so members trade up instead of down.
2. **Make Campus the loyalty flagship and upsell at the Mall.** Campus has the most sales ($2,783.77) and the highest member share (65%). The Mall has the lowest average ticket ($10.72).
3. **Don't change store hours yet; fix the data first.** Fix the register timestamps and give each customer one loyalty ID. Then run a 90-day test with the card at 2 stores and not the other 2, before deciding next year's budget.

**Who is our customer?** The core loyalty drinker is a woman (58% of member visits), most often 45–54, earning $60–80k (median member income about $68k). The age and income groups are pretty close in size, though, so the customer base is broad and not one narrow niche. The k-means clusters show three groups: middle-income young adults (42%), budget-conscious mid-career customers (31%) and higher-income older regulars (27%). All three spend about the same per visit.

## AI Use Disclosure

**AI was used on this assignment.** I used Claude (Anthropic, 2026) as a "vibe coding" assistant to generate the HTML/CSS/JavaScript boilerplate, the Streamlit app, the chart and PDF code, and the first draft of the Pandas verification script.

What I did myself:

- designed the system and decided how missing data should be handled (exclude from spend, keep for frequency, no imputation)
- verified every output number against a separate Pandas script and by hand (table above)
- caught and corrected AI-driven mistakes: the fake "peak hour" problem, the 6-week vs. 6-month date range, and the impossible "non-member paying with points" rows
- tested the app with the CSV, the original Excel file, and a file with the Income column removed, to make sure it doesn't crash
- wrote this README in my own words

**Reference**

Anthropic. (2026). *Claude* (Opus 5.5) [Large language model]. https://claude.ai
