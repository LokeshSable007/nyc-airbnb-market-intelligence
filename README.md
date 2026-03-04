<div align="center">

# 🗽 NYC Airbnb Market Intelligence & Pricing Strategy
### *A Business Intelligence Report for Real Estate Investment Decision-Making*

<br/>

[![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white)](https://plotly.com)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org)
[![Folium](https://img.shields.io/badge/Folium-77B829?style=flat-square&logo=leaflet&logoColor=white)](https://python-visualization.github.io/folium)
[![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)](https://scipy.org)

<br/>

> *Transforming 13.6 million data points into a clear investment thesis for the NYC short-term rental market*

<br/>

| 📦 Dataset Size | 📓 Notebooks | 📊 Visualizations | 🤖 ML Models | 🏙️ Boroughs Covered |
|:---:|:---:|:---:|:---:|:---:|
| 37,434 listings + 13.6M calendar rows | 8 | 26 | 2 | 5 |

</div>

---

<br/>

## 📌 Table of Contents

1. [Business Context](#-business-context)
2. [Executive Summary](#-executive-summary)
3. [Data & Methodology](#-data--methodology)
4. [Insight Deep Dive](#-insight-deep-dive)
   - [Market Landscape](#1-market-landscape)
   - [Pricing Intelligence](#2-pricing-intelligence)
   - [Superhost Effect](#3-the-superhost-effect)
   - [Seasonal Dynamics](#4-seasonal--temporal-dynamics)
   - [Market Segmentation](#5-market-segmentation)
5. [Investment Recommendations](#-investment-recommendations)
6. [Technical Architecture](#-technical-architecture)
7. [Tools & Technologies](#️-tools--technologies)

---

<br/>

## 💼 Business Context

A real estate investment firm is evaluating entry into New York City's short-term rental market and requires a data-driven foundation before deploying capital. The core mandate:

- **Identify** which neighbourhoods offer the highest risk-adjusted returns
- **Understand** what property features command premium pricing
- **Quantify** the occupancy and revenue advantage of operating excellence (Superhost)
- **Detect** seasonal demand cycles to inform a dynamic pricing strategy
- **Segment** the competitive landscape to identify underserved market gaps

This project delivers a full market intelligence report — built entirely from raw Airbnb listing and calendar data — with every recommendation anchored in statistical evidence.

---

<br/>

## 📋 Executive Summary

> **Bottom line up front:** Queens offers the strongest risk-adjusted entry opportunity in the NYC short-term rental market. Three neighbourhoods Elmhurst, Woodside, and Jackson Heights deliver 50–57% occupancy at ~$60/night with significantly lower acquisition costs than Manhattan or Brooklyn. A 2-bedroom entire home in these areas projects **$11,000–$12,500 in annual Airbnb revenue**, with meaningful upside from dynamic pricing (currently near-zero adoption market-wide) and Superhost status (+7.5 percentage points of occupancy).

<br/>

| Strategic Dimension | Finding | Implication |
|---|---|---|
| **Market Size** | 22,194 active listings across 5 boroughs | Large, liquid, competitive market |
| **Median Price** | $140/night (mean: $196 skewed by luxury) | Price at $130–$150 to capture peak demand |
| **Dominant Segment** | Entire homes = 56.8% of listings | Guests prefer privacy entire homes outperform |
| **Best Borough for ROI** | Queens (50–57% occupancy at $58–62/night) | Lower entry cost, strong cash flow |
| **Biggest Pricing Lever** | Accommodation capacity (24.6% of price variance) | 2-bed homes outperform studios disproportionately |
| **Superhost Advantage** | +7.5pp occupancy vs regular hosts | Pursue within 6 months of launch |
| **Untapped Opportunity** | Weekend premium market-wide = 0.4% | Dynamic pricing is a near-zero competition edge |
| **Avoid** | 30-night min stays → 12.1% occupancy | Flexible minimums are non-negotiable |

---

<br/>

## 🔬 Data & Methodology

### Datasets

| Dataset | Raw Size | Cleaned Size | Period |
|---|---|---|---|
| Listings (`listings.csv`) | 37,434 rows × 79 columns | 22,194 rows × 53 columns | Scraped March 2025 |
| Calendar (`calendar.csv`) | 13,661,894 rows × 7 columns | 13,661,894 rows × 12 columns | March 2025 – March 2026 |

**Source:** [Inside Airbnb](https://insideairbnb.com) — publicly available NYC scrape data

<br/>

### Data Pipeline

```
Raw Scrape → EDA & Profiling → Cleaning & Validation → Feature Engineering
     → Statistical Analysis → ML Modelling → Business Insight → Recommendations
```

<br/>

### Cleaning Decisions

| Issue | Volume | Action | Rationale |
|---|---|---|---|
| Missing price | 15,126 rows (40.4%) | **Removed** | Cannot model revenue without price |
| Price > $2,000/night | 210 rows | **Removed** | Ultra-luxury distorts distribution |
| Min nights > 365 | 55 rows | **Removed** | Not short-term rental behaviour |
| Missing review scores | 6,734 rows | **Median imputation** | Inactive listings, not bad data |
| Missing bedrooms/beds/baths | < 100 rows | **Zero-fill** | Consistent with studio-type units |
| Missing superhost flag | 373 rows | **Mode imputation** | Minority class, low impact |
| **Final dataset** | **22,194 rows** | **40.7% reduction** | Clean, analysis-ready |

<br/>

### Feature Engineering — 11 Derived Variables

| Feature | Formula | Business Purpose |
|---|---|---|
| `price_per_person` | price ÷ accommodates | Normalise value across listing sizes |
| `price_per_bedroom` | price ÷ bedrooms | Unit-level pricing efficiency |
| `est_occupancy_rate` | 1 − (availability_365 ÷ 365) | Demand signal per listing |
| `est_annual_revenue` | price × occupancy × 365 | Investment return proxy |
| `est_monthly_revenue` | price × occupancy × 30 | Monthly cash flow estimate |
| `host_years` | today − host_since | Experience proxy |
| `has_reviews` | reviews > 0 (bool) | Active vs dormant listing flag |
| `bathrooms` | Parsed from `bathrooms_text` | Numeric input for regression |
| `is_superhost` | Boolean from raw flag | Host quality binary |
| `price_category` | Binned: Budget / Mid / Premium / Luxury | Segment labelling |
| `rating_category` | Binned from review score | Quality tiering |

---

<br/>

## 🔍 Insight Deep Dive

### 1. Market Landscape

The NYC Airbnb market is large, skewed toward Manhattan, and dominated by entire-home listings.

| Borough | Median Price/Night | Active Listings | Market Share |
|---|---|---|---|
| 🥇 Manhattan | **$187** | 10,135 | 45.7% |
| 🥈 Brooklyn | $124 | 7,442 | 33.5% |
| 🥉 Queens | $97 | 3,390 | 15.3% |
| Staten Island | $100 | 316 | 1.4% |
| Bronx | $90 | 911 | 4.1% |

**Room type distribution:**

| Room Type | Share |
|---|---|
| Entire home / apt | **56.8%** |
| Private room | ~40% |
| Shared / Hotel room | ~3% |

> **Statistical validation:** Kruskal-Wallis H-test confirms borough prices are significantly different (H = 2,955.91, **p ≈ 0.000**). All Manhattan pairwise comparisons significant at p < 0.001 (Mann-Whitney U). This is not noise borough location is a real, quantifiable pricing factor.

<br/>

---

### 2. Pricing Intelligence

#### Price Distribution

| Metric | Value | Interpretation |
|---|---|---|
| Mean | $196/night | Inflated by luxury outliers |
| **Median** | **$140/night** | True market midpoint use for modelling |
| Mode | $150/night | Most common listing price |
| IQR | $155 (Q1: $85 → Q3: $240) | 50% of market lives in this band |
| Skewness | 3.51 | Heavily right-skewed |
| 95th percentile | $536 | Threshold for "luxury" classification |

> The mean overstates typical earnings by **$56/night (40%)**. Any investor benchmarking against average prices is working with a misleading figure.

<br/>

#### What Drives Price - Random Forest Model (R² = 0.664)

The model explains **66.4% of price variance** from listing features alone.

| Rank | Feature | Importance | Correlation (r) |
|---|---|---|---|
| 1 | Accommodation capacity | **24.6%** | +0.452 |
| 2 | Bathrooms | **18.4%** | +0.294 |
| 3 | Number of reviews | **10.9%** | −0.079 |
| 4 | Beds | — | +0.338 |
| 5 | Bedrooms | — | +0.303 |
| 6 | Location score | — | +0.099 |
| 7 | Review rating | — | +0.061 |

> **Counterintuitive finding:** A better rating barely moves your price (r = +0.061). More bedrooms do. Investors should optimise for *physical capacity*, not just guest experience scores.

<br/>

#### Guest Capacity Price Curve

| Capacity Step | Price Jump | Strategic Read |
|---|---|---|
| 1 → 2 guests | **+89.4%** | Biggest single lever available |
| 2 → 3 guests | +28.0% | Still strong - justify 3-person capacity |
| 3 → 4 guests | +20.0% | 2-bed listings nearly always hit 4 guests |
| 4 → 5 guests | +13.5% | Returns tapering |
| 5 → 6 guests | +14.9% | Minor bump |
| 6 → 7 guests | +5.0% | Diminishing - not worth over-furnishing |

> A 2-bedroom unit accommodating 4 guests captures the **three steepest pricing jumps** in the entire capacity curve.

<br/>

---

### 3. The Superhost Effect

Superhost status is widely misunderstood. It is **not** a pricing badge — it is an **occupancy engine.**

| Metric | Superhost (n = 6,916) | Regular Host (n = 30,078) | Difference |
|---|---|---|---|
| Nightly rate | ~11.6% *lower* | Baseline | Prices competitively to attract bookings |
| Avg review score | **4.85** | 4.73 | +0.12 points |
| **Occupancy rate** | **39.8%** | **32.3%** | **+7.5 percentage points** |
| Statistical sig. | **p = 0.0000** | — | Highly significant |

> At $140/night median, a +7.5pp occupancy advantage translates to roughly **27 additional booked nights per year - ~$3,780 in incremental annual revenue** — from the same property, at a lower nightly rate.

**Path to Superhost:** Response rate ≥ 90% within 1 hour · 10+ stays in 12 months · 4.8+ overall rating · <1% cancellation rate

<br/>

---

### 4. Seasonal & Temporal Dynamics

| Metric | Value |
|---|---|
| Calendar coverage | March 2025 – March 2026 (full year) |
| Total calendar records | 13,661,894 |
| Days booked / blocked | **56.6%** |
| Days available | 43.4% |
| **Market-wide weekend premium** | **~0.4%** |

> **The most significant market inefficiency found in this analysis:** A 0.4% weekend premium means the overwhelming majority of NYC hosts are completely unoptimised for time-based pricing. Implementing a structured dynamic pricing strategy immediately differentiates any listing from 90%+ of competitors - with zero additional capital investment.

**Recommended pricing calendar:**

| Period | Price Adjustment |
|---|---|
| Friday – Saturday nights | **+15% to +20%** |
| Peak season months | **+10% to +15%** |
| Mid-week (Tue – Wed) | −10% to fill gaps |
| Low season (Jan – Feb) | −15% to defend occupancy |

<br/>

---

### 5. Market Segmentation

K-Means clustering was applied to identify distinct competitive segments. **K=5 was optimal** (Silhouette Score = 0.374, tested across K=2–10).

| Segment | Size | Median Price | Capacity | Reviews | Rating | Occupancy | Profile |
|---|---|---|---|---|---|---|---|
| 🏅 **Popular Gems** | 1,104 | $129 | 2.8 | **282** | 4.79 | 41.5% | High-review, proven demand, solid ROI |
| ⭐ **High-Demand Standard** | 7,558 | $124 | 2.5 | 29 | 4.81 | **68.8%** | Best occupancy in market - target profile |
| 💎 **Luxury / Large Group** | 2,096 | **$495** | **6.8** | 20 | 4.82 | 26.0% | Premium pricing, group-travel niche |
| ⚠️ **Underperformers** | 357 | $108 | 2.6 | 2 | **2.41** | 24.6% | Low ratings, low demand - avoid |
| 💤 **Passive Listings** | 11,079 | $130 | 2.5 | 18 | 4.79 | 12.1% | Inactive hosts, 30-night minimums |

**Critical observation:** The Passive Listings segment represents **50% of the entire dataset** but achieves only 12.1% occupancy - almost entirely attributable to restrictive minimum-night policies. This is not a demand problem. It is a management problem. Active operators who avoid this trap immediately capture the top half of the market.

---

<br/>

## 🎯 Investment Recommendations

### Top Neighbourhoods — Composite ROI Score

*Ranked by: occupancy rate + review score + price competitiveness*

| Rank | Neighbourhood | Borough | Nightly Rate | Rating | Occupancy | Listings | Est. Annual Revenue |
|---|---|---|---|---|---|---|---|
| 🥇 | **Elmhurst** | Queens | $59 | 4.80 | **57%** | 123 | **~$12,280** |
| 🥈 | **Woodside** | Queens | $58 | 4.73 | **53%** | 139 | **~$11,230** |
| 🥉 | **Jackson Heights** | Queens | $62 | 4.77 | **51%** | 107 | **~$11,540** |

*Est. annual revenue = nightly rate × occupancy rate × 365*

<br/>

### Full Operating Playbook

| Priority | Decision | Recommended Action | Expected Outcome |
|---|---|---|---|
| 🔴 **Critical** | Property type | 2-bedroom entire home | Capture top 3 capacity price jumps |
| 🔴 **Critical** | Min nights policy | Set 2–3 nights | Avoid 12.1% occupancy trap |
| 🔴 **Critical** | Location | Queens sweet spots | 50–57% occ. vs 34% market average |
| 🟡 **High** | Dynamic pricing | +15–20% Fri–Sat; −15% low season | Immediate competitive edge |
| 🟡 **High** | Superhost path | Achieve within 6 months | +7.5pp occupancy, +~$3,780/yr |
| 🟢 **Medium** | Listing positioning | Price at $120–$140 (High-Demand Standard cluster) | Align with highest-volume demand segment |
| 🟢 **Medium** | Review strategy | Prioritise first 10 reviews | Unlock algorithm visibility |

---

<br/>

##  Technical Architecture

```
nyc-airbnb-intelligence/
│
├── 📓 notebooks/
│   ├── 01_data_loading_eda.ipynb          # Dataset profiling (79 cols, 37K rows)
│   ├── 02_data_cleaning.ipynb             # Outlier removal, imputation, type casting
│   ├── 03_feature_engineering.ipynb       # 11 new business-relevant features
│   ├── 04_pricing_analysis.ipynb          # Distribution, correlations, price drivers
│   ├── 05_borough_neighborhood.ipynb      # Geospatial analysis, hypothesis testing
│   ├── 06_superhost_analysis.ipynb        # Mann-Whitney U, occupancy modelling
│   ├── 07_clustering_segmentation.ipynb   # K-Means, silhouette optimisation
│   └── 08_investment_strategy.ipynb       # Sweet spot scoring, recommendations
│
├── 📊 visuals/                            # 26 publication-quality charts
├── 🗃️  data/
│   ├── raw/                               # Original scraped files
│   └── cleaned/                           # listings_clean.csv | calendar_clean.csv
└── 📄 report/                             # Final PDF intelligence report
```

---

<br/>

## 🛠️ Tools & Technologies

### Core Stack

| Category | Tool | Version | Usage in This Project |
|---|---|---|---|
| **Language** | Python | 3.11 | All analysis, modelling, and visualisation |
| **Data Manipulation** | Pandas | 2.x | Cleaning, feature engineering, aggregation |
| **Numerical Computing** | NumPy | 1.x | Statistical calculations, array operations |
| **Machine Learning** | Scikit-Learn | 1.x | K-Means clustering, Random Forest regression |
| **Statistical Testing** | SciPy | 1.x | Kruskal-Wallis H-test, Mann-Whitney U test |
| **Interactive Viz** | Plotly | 5.x | Price heatmaps, cluster scatter plots |
| **Static Viz** | Matplotlib + Seaborn | — | Distribution charts, correlation heatmaps |
| **Geospatial** | Folium | — | NYC listings density choropleth maps |
| **NLP** | WordCloud | — | Listing title keyword frequency analysis |
| **Environment** | Jupyter Notebook | — | 8 end-to-end analytical notebooks |

### Analytical Methods Applied

| Method | Tool | Application |
|---|---|---|
| Exploratory Data Analysis | Pandas, Seaborn | Initial profiling of 79-column dataset |
| Outlier Detection | IQR + percentile analysis | Price cap at $2,000/night |
| Hypothesis Testing | SciPy (Kruskal-Wallis, Mann-Whitney U) | Borough price differences, Superhost effect |
| Correlation Analysis | Pandas, Seaborn | Price driver identification |
| Feature Importance | Scikit-Learn Random Forest | Top pricing factors ranked |
| Unsupervised Clustering | Scikit-Learn K-Means | 5-segment market map |
| Cluster Validation | Silhouette Score (K=2–10) | Optimal K selection |
| Geospatial Mapping | Folium | Borough-level listing density |
| Revenue Modelling | Pandas feature engineering | Annual revenue projections per listing |

---

<br/>

## 🚀 Run the Project

```bash
# 1. Clone the repository
git clone https://github.com/lokeshsable007/nyc-airbnb-intelligence.git
cd nyc-airbnb-intelligence

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter
jupyter notebook

# 4. Run notebooks in sequence: 01 → 02 → 03 → ... → 08
```

**Python 3.9+ required.** All dependencies listed in `requirements.txt`.

---

<br/>

<div align="center">

## 📝 Author

**Lokesh Sable**
*Data Analyst · Business Intelligence · Python*

*This project was built to demonstrate end-to-end analytical thinking —*
*from raw data to boardroom-ready investment recommendations.*

<br/>

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/lokeshsable007/)
&nbsp;
[![Email](https://img.shields.io/badge/Email-Reach%20Out-EA4335?style=for-the-badge&logo=gmail&logoColor=white)](mailto:lokeshsable78@email.com)
<br/>

---

<sub>Data source: <a href="https://insideairbnb.com">Inside Airbnb</a> &nbsp;·&nbsp; NYC scrape, March 2025 &nbsp;·&nbsp; ⭐ Star this repo if it was useful</sub>

</div>
