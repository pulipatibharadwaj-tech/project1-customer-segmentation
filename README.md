# Customer Segmentation for Marketing Optimization

**Machine Learning Project 1 · AI Use Cases · SRH University of Applied Sciences, Leipzig**

**Team 7:** Bharadwaj Pulipati · Yaswanth Manikanta Godavarthi

---

## 1. Problem statement and objective

A credit card company wants to improve its marketing campaigns. Instead of treating all customers the same way, it needs to know **which groups of customers exist** and **what each group needs**.

We are given data on **8,500 credit card customers** (18 columns describing balances, purchases, cash advances, payments and credit limits). There is no target variable, so this is an **unsupervised learning (clustering)** problem.

**Objectives:**
1. Explore and clean the data (EDA)
2. Engineer features that describe customer behaviour
3. Build customer segments with machine learning
4. Describe each segment in business terms
5. Derive actionable marketing recommendations

---

## 2. Key exploratory findings

| Finding | Consequence |
|---|---|
| **Some column descriptions do not match the data.** `paid_advance` is described as a *number* of transactions but contains *amounts* (mean ≈ 970, max ≈ 47,000); `full_purchases` is really the amount of *one-off* purchases (`purchases = one-off + installments` for 99.8% of customers). | We interpret the columns based on the data and flag this as a limitation. |
| **Missing values have a reason:** 227 of the 298 missing `min_payments` belong to customers who paid nothing. | Filled with 0 (not the mean); the rest with the median. |
| **Impossible values:** 8 customers have `cash_advance_frequency` > 1; 13 have installments larger than total purchases. | Capped at 1. |
| **Extreme skew** in all money columns (skewness up to ≈ 14). | Log transform before clustering. |
| **Strongly correlated columns** (e.g. purchases ↔ one-off purchases, r = 0.92). | Replaced the 17 raw columns by 12 behaviour features. |
| **Very different card usage:** 4,403 customers only purchase, 1,940 only take cash advances, 2,156 do both. 219 are over their limit and 2,251 pay less than the minimum. | A first hint of natural segments, and of risk groups. |

---

## 3. Method

### 3.1 Preprocessing and feature engineering
Clustering on raw amounts mostly separates *big* from *small* customers. To capture **how** customers use their card, we built **behaviour features**:

| Feature | Meaning |
|---|---|
| `utilisation` | balance / credit limit |
| `cash_advance_share` | cash advance / (purchases + cash advance) |
| `installment_ratio` | installments / purchases |
| `full_payment_prc`, `purchases_frequency`, `cash_advance_frequency` | repayment and usage behaviour (given) |
| `log_purchases`, `log_cash_advance`, `log_balance`, `log_credit_limit` | size of activity (log-transformed) |
| `log_avg_purchase` | average purchase size (log) |
| `log_payment_to_min` | payments relative to the minimum payment (log) |

All features were standardised (mean 0, std 1). `fixed_rate_period` was excluded (≈ 85% of customers have the same value).

### 3.2 Clustering
- **Algorithm:** K-means (compared with a Gaussian Mixture Model).
- **Choosing k:** elbow, silhouette, Davies–Bouldin and Calinski–Harabasz for k = 2…10, combined with a **stability check** (20 bootstrap samples of 80% of the customers, compared with the Adjusted Rand Index).

| k | Silhouette | Davies–Bouldin | Bootstrap stability (ARI) |
|---|---|---|---|
| 4 | 0.242 | 1.567 | 0.91 (worst 0.68) |
| 5 | 0.243 | 1.583 | 0.95 (worst 0.84) |
| **6** | **0.247** | **1.434** | **0.99 (worst 0.96)** |
| 7 | 0.223 | 1.476 | 0.98 (worst 0.97) |

**Chosen: k = 6.** Best separation among k ≥ 3, very stable, and six segments of usable size (12–23% each). k = 2 has the highest silhouette but is too coarse for marketing.

- **K-means vs GMM:** K-means gave better separation (silhouette 0.247 vs 0.196 at k = 6). The GMM's BIC was unreliable because many features have large numbers of exact zeros.
- **PCA check:** clustering on 6 principal components (90% of variance) gave very similar segments (ARI ≈ 0.9), so we kept the interpretable original features.

---

## 4. Customer segments

| Segment | Share | Key behaviour |
|---|---|---|
| **Pay-in-Full Shoppers** | 13% | Frequent shoppers, pay the full bill most months (82%), very low utilisation, no cash advances |
| **Big One-Off Spenders** | 18% | Highest purchase amounts, mainly large one-off purchases, highest credit limits, rarely pay in full |
| **Low-Activity Installment Users** | 15% | Small amounts, low limits, prefer installments, almost no balance |
| **Revolving Borrowers** | 18% | Highest balances, shop *and* take large cash advances, 34% pay below the minimum |
| **Cash-Advance Only** | 23% | Never purchase, only withdraw cash; 40% pay below the minimum |
| **Maxed-Out** | 12% | Highest utilisation (0.82), 17% over limit, 59% pay below the minimum, lowest limits |

![Value–risk map](results/figures/04_value_risk_map.png)

*Value ≈ median purchases + balance; risk ≈ average of utilisation, cash-advance share, over-limit share and below-minimum share. These are proxies, not real profit or default data.*

---

## 5. Marketing insights and recommendations

| Segment | Goal | Actions |
|---|---|---|
| Pay-in-Full Shoppers | Retain & grow spending | Cashback / rewards, premium card upgrade; no debt products |
| Big One-Off Spenders | Grow & retain | Partner-merchant offers, limit increases for good payers, installment conversion at checkout |
| Low-Activity Installment Users | Activate | Interest-free installment promotions, spend-and-get campaigns |
| Revolving Borrowers | Keep profitable, reduce risk | Balance-transfer / consolidation offers, nudges from cash advances to purchases |
| Cash-Advance Only | Change behaviour | Lower-rate personal loan instead of cash advances, first-purchase rewards |
| Maxed-Out | Manage risk | No new credit offers, early-warning monitoring, payment plans |

**Priorities:** grow the healthy valuable segments → activate low-activity users → convert cash-advance users → protect (not upsell) maxed-out customers.

---

## 6. Challenges and limitations
- Segments **overlap** (silhouette ≈ 0.25); border customers could fit two segments.
- The **data dictionary is partly wrong**; real column definitions should be confirmed.
- **Static snapshot:** segments should be recomputed regularly and monitored for drift.
- **No profit, default, demographic or channel data**, so the value–risk map uses proxies and campaigns cannot yet be targeted by channel.
- Recommendations are **untested** and should be validated with A/B tests.

---

## 7. Repository structure

```
project1-customer-segmentation/
├── README.md                     ← this report
├── requirements.txt
├── data/
│   ├── raw/Project1_dataset.csv  ← original data
│   └── processed/                ← created by the notebooks
├── notebooks/
│   ├── 01_eda.ipynb                     ← exploration & data quality
│   ├── 02_preprocessing_features.ipynb  ← cleaning & feature engineering
│   ├── 03_clustering.ipynb              ← choosing k, stability, model comparison
│   └── 04_segments_insights.ipynb       ← segment profiles & recommendations
├── src/
│   └── segmentation.py           ← cleaning and feature functions used by all notebooks
└── results/
    ├── figures/                  ← all plots
    └── tables/                   ← segment profiles, customer → segment mapping
```

## 8. How to run

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook
```
Run the notebooks **in order (01 → 04)**; each one saves the files the next one needs to `data/processed/`. Random seeds are fixed (`random_state = 42`), so results are reproducible.
