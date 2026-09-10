
"""
COVID-19 Data Analysis and Visualization Assignment (v4 - Improved)
============================================================================
Analyzing COVID-19 data using Pandas, NumPy, Matplotlib, Seaborn

Changes vs v3:
- FIX: Section 16's "average mortality rate" print was mislabeled as
  "across top 10 countries" when it was actually computed across all 187
  countries. Relabeled for accuracy, and kept the all-country average as
  the intentional outlier baseline (documented explicitly why).
- FIX: The Challenge-3 "unusual pattern" comparisons (high-cases/low-death,
  low-cases/high-death) now compare each country's mortality rate against
  the average of the *same filtered `reliable` population* (>=100 cases)
  they are drawn from, instead of mixing in tiny countries from the
  unfiltered population into the baseline. This makes the "above/below
  average" threshold internally consistent.
- NEW (Q3.2): Identify the date(s) with the largest single-day increase in
  global confirmed cases, instead of only showing the cumulative trend.
- NEW (Q3.3): Added Chart 10 - Confirmed vs Deaths over time on a shared
  time axis (dual y-axis), to directly compare how deaths evolved relative
  to cases, plus a rolling case-fatality-rate-over-time view.
- NEW (Q2.3): Added Chart 11 - Recovery Rate (%) for the top 10 countries
  by confirmed cases, mirroring the existing mortality-rate chart, so
  recovery rate is compared across countries explicitly (previously it was
  only mentioned narratively for a couple of outlier countries).
- Added a try/except around the CSV load with a clear error message,
  instead of letting a bare FileNotFoundError surface.
- Removed dependency on stray environment files being part of the
  submission (no code change needed, just a hygiene note).
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

# General plotting settings
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# ============================================================
# Part 1: Dataset Understanding
# ============================================================

CSV_PATH = "covid_19_clean_complete.csv"
try:
    df = pd.read_csv(CSV_PATH)
except FileNotFoundError:
    sys.exit(
        f"Could not find '{CSV_PATH}'. Make sure the dataset file is in the "
        "same folder as this script (or update CSV_PATH)."
    )

print("=" * 60)
print("1. First 5 rows of the dataset")
print("=" * 60)
print(df.head())

print("\n" + "=" * 60)
print("2. Dataset Shape")
print("=" * 60)
print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")

print("\n" + "=" * 60)
print("3. Columns info and data types")
print("=" * 60)
print(df.info())

print("\n" + "=" * 60)
print("4. Statistical summary of numerical columns")
print("=" * 60)
print(df.describe())

# ============================================================
# Part 2: Data Cleaning
# ============================================================

print("\n" + "=" * 60)
print("5. Missing values per column (count + percentage)")
print("=" * 60)
missing_summary = pd.DataFrame({
    "Missing Count": df.isnull().sum(),
    "Missing %": (df.isnull().sum() / len(df) * 100).round(2),
})
print(missing_summary)

print("\n" + "=" * 60)
print("6. Number of duplicate rows")
print("=" * 60)
print(f"Duplicate rows: {df.duplicated().sum()}")

# Convert 'Date' column from string to datetime
df["Date"] = pd.to_datetime(df["Date"])

print("\n" + "=" * 60)
print("7. Date column data type after conversion")
print("=" * 60)
print(df["Date"].dtype)

print("\n" + "=" * 60)
print("8. Checking for negative values in numerical columns")
print("=" * 60)
numerical_cols = ["Confirmed", "Deaths", "Recovered", "Active"]
for col in numerical_cols:
    negative_count = (df[col] < 0).sum()
    print(f"{col}: {negative_count} negative values")

# FIX (v2): Active = Confirmed - Deaths - Recovered can go slightly negative
# due to reporting lag/inconsistencies in the source data. Negative
# "active cases" is not physically meaningful, so we clip it at 0.
before_clip = (df["Active"] < 0).sum()
df["Active"] = df["Active"].clip(lower=0)
print(f"\nFixed {before_clip} negative 'Active' values by clipping to 0.")

# Fill missing Province/State values with 'Unknown'
df["Province/State"] = df["Province/State"].fillna("Unknown")

print("\n" + "=" * 60)
print("9. Missing values after handling")
print("=" * 60)
print(df.isnull().sum())

# NEW (v3): Sanity-check assertions after cleaning.
# These catch data-integrity problems automatically instead of relying on
# manually eyeballing numbers (this is how the earlier double-counting bug
# in the Impact Score calculation should have been caught).
assert df.isnull().sum().sum() == 0, "Unexpected missing values remain after cleaning"
assert (df["Active"] >= 0).all(), "Negative Active values remain after clipping"
# Confirmed should always be >= Deaths + Recovered (allowing tiny reporting
# noise); if this fails badly it signals a deeper data quality issue.
consistency_ok = (df["Confirmed"] >= (df["Deaths"] + df["Recovered"] - 1)).mean()
assert consistency_ok > 0.99, f"Too many rows violate Confirmed >= Deaths+Recovered ({consistency_ok:.2%} OK)"
print(f"\n[Sanity check] Confirmed >= Deaths+Recovered holds for {consistency_ok:.2%} of rows.")

# ============================================================
# Part 3: Exploratory Data Analysis (EDA)
# ============================================================

print("\n" + "=" * 60)
print("10. Global Overview (latest date totals)")
print("=" * 60)
latest_date = df["Date"].max()
global_data = df[df["Date"] == latest_date]

total_confirmed = global_data["Confirmed"].sum()
total_deaths = global_data["Deaths"].sum()
total_recovered = global_data["Recovered"].sum()
total_active = global_data["Active"].sum()

death_rate = total_deaths / total_confirmed * 100
recovery_rate = total_recovered / total_confirmed * 100

print(f"Latest date in dataset: {latest_date.date()}")
print(f"Total Confirmed: {total_confirmed:,}")
print(f"Total Deaths: {total_deaths:,}")
print(f"Total Recovered: {total_recovered:,}")
print(f"Total Active: {total_active:,}")
print(f"Global Death Rate: {death_rate:.2f}%")
print(f"Global Recovery Rate: {recovery_rate:.2f}%")

print("\n" + "=" * 60)
print("11. Top 10 most affected countries (by Confirmed cases)")
print("=" * 60)
top10_countries = (
    global_data.groupby("Country/Region")["Confirmed"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)
print(top10_countries)

print("\n" + "=" * 60)
print("11b. Top 10 countries by Deaths")
print("=" * 60)
top10_deaths = (
    global_data.groupby("Country/Region")["Deaths"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)
print(top10_deaths)

print("\n" + "=" * 60)
print("12. Global trend over time (Confirmed cases per day)")
print("=" * 60)
daily_trend = df.groupby("Date")["Confirmed"].sum()
print(daily_trend.tail(10))

# NEW (v4, Q3.2): "When were the largest increases observed?" was asked by
# the assignment but not previously answered directly - the cumulative
# trend alone doesn't show single-day spikes. Compute the day-over-day
# new-case count and surface the largest jumps explicitly.
daily_new_cases = daily_trend.diff().fillna(0)
top5_spike_days = daily_new_cases.sort_values(ascending=False).head(5)
print("\n" + "=" * 60)
print("12b. Largest single-day increases in global confirmed cases")
print("=" * 60)
print(top5_spike_days)

daily_deaths_trend = df.groupby("Date")["Deaths"].sum()
daily_cfr_trend = (daily_deaths_trend / daily_trend * 100)

print("\n" + "=" * 60)
print("12c. Deaths vs Confirmed over time (Q3.3 - global case-fatality rate)")
print("=" * 60)
print("Global case-fatality rate (%) on first vs last date in dataset:")
print(f"  {daily_trend.index.min().date()}: {daily_cfr_trend.iloc[0]:.2f}%")
print(f"  {daily_trend.index.max().date()}: {daily_cfr_trend.iloc[-1]:.2f}%")

print("\n" + "=" * 60)
print("13. Death rate & recovery rate per country (Top 10 by Confirmed)")
print("=" * 60)
country_totals = global_data.groupby("Country/Region")[["Confirmed", "Deaths", "Recovered"]].sum()
country_totals["Mortality Rate (%)"] = (
    country_totals["Deaths"] / country_totals["Confirmed"] * 100
).round(2)
country_totals["Recovery Rate (%)"] = (
    country_totals["Recovered"] / country_totals["Confirmed"] * 100
).round(2)
top10_mortality = country_totals.loc[top10_countries.index]
print(top10_mortality)

# NEW (v3): Statistical significance check for Confirmed-Deaths correlation.
# Quoting a correlation coefficient alone ("0.94") doesn't tell you whether
# the relationship could plausibly be due to chance. Pearson's r + p-value
# gives a proper statistical backing for the claim made in the report.
corr_coef, p_value = pearsonr(global_data["Confirmed"], global_data["Deaths"])
print("\n" + "=" * 60)
print("13c. Statistical significance of Confirmed-Deaths correlation")
print("=" * 60)
print(f"Pearson correlation coefficient: {corr_coef:.4f}")
print(f"P-value: {p_value:.2e}")
print("(p < 0.05 means the correlation is statistically significant, "
      "i.e. very unlikely to be due to chance)")

# ============================================================
# Spread Analysis (Part 3, Question 4)
# ============================================================

print("\n" + "=" * 60)
print("13b. Spread Analysis - daily growth rate of Confirmed cases")
print("=" * 60)

country_daily = (
    df[df["Country/Region"].isin(top10_countries.index)]
    .groupby(["Country/Region", "Date"])["Confirmed"]
    .sum()
    .reset_index()
)
country_daily["Daily New Cases"] = country_daily.groupby("Country/Region")["Confirmed"].diff().fillna(0)
country_daily["Growth Rate (%)"] = (
    country_daily.groupby("Country/Region")["Confirmed"].pct_change() * 100
)
# pct_change() produces +inf on the day a country's cumulative count moves
# from 0 to a positive number (division by zero on the first case). Drop
# those before averaging instead of naively filling with 0.
country_daily["Growth Rate (%)"] = country_daily["Growth Rate (%)"].replace([np.inf, -np.inf], np.nan)

# NEW (v3): 7-day rolling average of the growth rate, per country.
# The raw daily growth rate is very noisy (countries often report zero new
# cases one day and a backlog the next), which makes a single overall
# average misleading about the *trend*. A 7-day rolling average smooths
# this out and is plotted directly in Chart 9 below.
country_daily = country_daily.sort_values(["Country/Region", "Date"])
country_daily["Growth Rate (7d avg, %)"] = (
    country_daily.groupby("Country/Region")["Growth Rate (%)"]
    .transform(lambda s: s.rolling(window=7, min_periods=3).mean())
)

# Keep the simple average too, for the summary table / ranking.
avg_growth = (
    country_daily.groupby("Country/Region")["Growth Rate (%)"]
    .mean()
    .round(2)
    .sort_values(ascending=False)
)
print("Average daily growth rate (%) - fastest spreading countries first:")
print(avg_growth)

# ============================================================
# Part 4: Data Visualizations
# ============================================================

# --- Visualization 1: Bar chart - Top 10 countries by Confirmed cases ---
plt.figure()
sns.barplot(
    x=top10_countries.values, y=top10_countries.index,
    hue=top10_countries.index, palette="Reds_r", legend=False,
)
plt.title("Top 10 Countries by Confirmed COVID-19 Cases")
plt.xlabel("Confirmed Cases")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig("chart1_top10_countries.png")
plt.close()

# --- Visualization 2: Line chart - Global trend over time ---
plt.figure()
daily_trend.plot(kind="line", color="darkred")
plt.title("Global Confirmed Cases Over Time")
plt.xlabel("Date")
plt.ylabel("Confirmed Cases")
plt.tight_layout()
plt.savefig("chart2_global_trend.png")
plt.close()

# --- Visualization 3: Pie chart - Cases by WHO Region ---
plt.figure()
region_data = global_data.groupby("WHO Region")["Confirmed"].sum()
plt.pie(region_data.values, labels=region_data.index, autopct="%1.1f%%", startangle=90)
plt.title("Confirmed Cases Distribution by WHO Region")
plt.tight_layout()
plt.savefig("chart3_who_region_pie.png")
plt.close()

# --- Visualization 4: Histogram - Distribution of Confirmed cases (log scale) ---
# CHANGED (v3): use a log-scaled x-axis. The linear-scale version puts
# almost all 187 countries into a single bin near zero because a handful
# of countries (US, Brazil, India) are orders of magnitude larger, which
# hides the real shape of the distribution. Plotting log10(Confirmed)
# spreads the countries out and shows the true (still right-skewed, but
# now visible) shape across small/medium/large outbreaks.
plt.figure()
log_confirmed = np.log10(global_data["Confirmed"].clip(lower=1))
sns.histplot(log_confirmed, bins=30, kde=True, color="darkred")
plt.title("Distribution of Confirmed Cases Across Countries (log10 scale)")
plt.xlabel("Confirmed Cases (log10)")
plt.ylabel("Number of Countries")
# Custom tick labels to show actual case counts instead of raw log values
tick_vals = [0, 1, 2, 3, 4, 5, 6, 7]
plt.xticks(tick_vals, [f"{10**t:,.0f}" for t in tick_vals], rotation=30)
plt.tight_layout()
plt.savefig("chart4_confirmed_histogram.png")
plt.close()

# --- Visualization 5: Scatter plot - Confirmed vs Deaths ---
plt.figure()
sns.scatterplot(data=global_data, x="Confirmed", y="Deaths", hue="WHO Region")
plt.title("Confirmed Cases vs Deaths by Country")
plt.xlabel("Confirmed Cases")
plt.ylabel("Deaths")
plt.tight_layout()
plt.savefig("chart5_confirmed_vs_deaths.png")
plt.close()

# --- Visualization 6: Bar chart - Cases by WHO Region ---
plt.figure()
sns.barplot(
    x=region_data.index, y=region_data.values,
    hue=region_data.index, palette="viridis", legend=False,
)
plt.title("Total Confirmed Cases by WHO Region")
plt.xlabel("WHO Region")
plt.ylabel("Confirmed Cases")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("chart6_region_bar.png")
plt.close()

# --- Visualization 7: Heatmap - Correlation (full panel data) ---
plt.figure()
correlation_matrix = df[["Confirmed", "Deaths", "Recovered", "Active"]].corr()
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap (All Records - Country x Date)")
plt.tight_layout()
plt.savefig("chart7_correlation_heatmap.png")
plt.close()

# --- Visualization 7b: Heatmap - Correlation (latest snapshot only) ---
plt.figure()
correlation_latest = global_data[["Confirmed", "Deaths", "Recovered", "Active"]].corr()
sns.heatmap(correlation_latest, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap (Latest Date Snapshot Only)")
plt.tight_layout()
plt.savefig("chart7b_correlation_heatmap_latest.png")
plt.close()

# --- Visualization 8: Bar chart - Mortality rate for top 10 countries ---
plt.figure()
sns.barplot(
    x=top10_mortality["Mortality Rate (%)"].values, y=top10_mortality.index,
    hue=top10_mortality.index, palette="magma", legend=False,
)
plt.title("Mortality Rate (%) - Top 10 Countries by Confirmed Cases")
plt.xlabel("Mortality Rate (%)")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig("chart8_mortality_rate.png")
plt.close()

# --- Visualization 9: Growth rate - 7-day rolling average line chart ---
# CHANGED (v3): replaced the single-bar "average growth rate per country"
# chart with a 7-day rolling-average LINE chart over time, one line per
# top-10 country. This shows *when* each country was growing fastest and
# how the trend evolved, instead of collapsing 6 months into one number.
plt.figure(figsize=(12, 7))
for country in top10_countries.index:
    country_data = country_daily[country_daily["Country/Region"] == country]
    plt.plot(
        country_data["Date"],
        country_data["Growth Rate (7d avg, %)"],
        label=country,
        linewidth=1.8,
    )
plt.title("7-Day Rolling Average Growth Rate (%) - Top 10 Confirmed Countries")
plt.xlabel("Date")
plt.ylabel("Growth Rate (7-day avg, %)")
plt.legend(loc="upper right", fontsize=9)
plt.tight_layout()
plt.savefig("chart9_growth_rate.png")
plt.close()

# --- Visualization 10 (NEW, v4): Confirmed vs Deaths over time (Q3.3) ---
# Dual-axis line chart: Confirmed and Deaths are on very different scales,
# so plotting both on one axis would flatten the Deaths line into a barely
# visible flat line at the bottom. A second y-axis keeps both readable
# while still showing them on the same time axis for direct comparison.
fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(daily_trend.index, daily_trend.values, color="darkred", linewidth=2, label="Confirmed")
ax1.set_xlabel("Date")
ax1.set_ylabel("Confirmed Cases", color="darkred")
ax1.tick_params(axis="y", labelcolor="darkred")

ax2 = ax1.twinx()
ax2.plot(daily_deaths_trend.index, daily_deaths_trend.values, color="black", linewidth=2, linestyle="--", label="Deaths")
ax2.set_ylabel("Deaths", color="black")
ax2.tick_params(axis="y", labelcolor="black")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
plt.title("Global Confirmed Cases vs Deaths Over Time")
fig.tight_layout()
plt.savefig("chart10_confirmed_vs_deaths_trend.png")
plt.close()

# --- Visualization 11 (NEW, v4): Recovery Rate - top 10 countries (Q2.3) ---
# Mirrors Chart 8 (Mortality Rate) but for Recovery Rate, so country
# comparison by recovery rate - explicitly requested in Q2.3 - has its own
# chart instead of only being mentioned narratively for outlier countries.
plt.figure()
recovery_sorted = top10_mortality.sort_values("Recovery Rate (%)", ascending=False)
sns.barplot(
    x=recovery_sorted["Recovery Rate (%)"].values, y=recovery_sorted.index,
    hue=recovery_sorted.index, palette="Greens_r", legend=False,
)
plt.title("Recovery Rate (%) - Top 10 Countries by Confirmed Cases")
plt.xlabel("Recovery Rate (%)")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig("chart11_recovery_rate.png")
plt.close()

# ============================================================
# Part 5: Advanced Challenges
# ============================================================

print("\n" + "=" * 60)
print("14. COVID Impact Score per country")
print("=" * 60)

# Built from `global_data` (latest-date snapshot only) - NOT the full
# cumulative panel `df` - to avoid double-counting the same cumulative
# totals once per date. Verified with an assertion below.
impact_data = global_data.groupby("Country/Region")[["Confirmed", "Deaths", "Recovered"]].sum()
impact_data["Recovery Rate (%)"] = (impact_data["Recovered"] / impact_data["Confirmed"] * 100).round(2)

# Sanity check: impact_data's total Confirmed should equal the single-date
# global total_confirmed, confirming no double-counting across dates.
assert abs(impact_data["Confirmed"].sum() - total_confirmed) < 1, (
    "Impact Score input does not match latest-date global total - "
    "check for accidental multi-date aggregation."
)

normalized = (impact_data[["Confirmed", "Deaths"]] - impact_data[["Confirmed", "Deaths"]].min()) / (
    impact_data[["Confirmed", "Deaths"]].max() - impact_data[["Confirmed", "Deaths"]].min()
)
normalized_recovery_inv = 1 - (
    (impact_data["Recovery Rate (%)"] - impact_data["Recovery Rate (%)"].min())
    / (impact_data["Recovery Rate (%)"].max() - impact_data["Recovery Rate (%)"].min())
)

impact_data["Impact Score"] = (
    normalized["Confirmed"] * 0.4
    + normalized["Deaths"] * 0.4
    + normalized_recovery_inv * 0.2
).round(4)

top10_impact = impact_data.sort_values("Impact Score", ascending=False).head(10)
print(top10_impact)

print("\n" + "=" * 60)
print("15. Country classification: Low / Medium / High impact")
print("=" * 60)


def classify_impact(score):
    if score < 0.1:
        return "Low"
    elif score < 0.3:
        return "Medium"
    else:
        return "High"


impact_data["Impact Level"] = impact_data["Impact Score"].apply(classify_impact)
print(impact_data["Impact Level"].value_counts())

print("\n" + "=" * 60)
print("16. Unexpected pattern: Countries with unusually high mortality rate")
print("=" * 60)
# FIX (v4): this was previously mislabeled "average mortality rate across
# top 10 countries" - country_totals covers ALL 187 countries, not just the
# top 10 by case count. Relabeled to say what it actually is. Using the
# all-country average (3.02%) rather than the top-10-only average (5.16%)
# is intentional here: this section looks for outliers across the WHOLE
# dataset, so the whole-dataset average is the correct baseline.
avg_mortality_all = country_totals["Mortality Rate (%)"].mean()
outliers = country_totals[country_totals["Mortality Rate (%)"] > avg_mortality_all * 2]
print(f"Average mortality rate across all {len(country_totals)} countries: {avg_mortality_all:.2f}%")
print("Countries with mortality rate more than double the average:")
print(outliers[["Confirmed", "Deaths", "Mortality Rate (%)"]])

print("\n" + "=" * 60)
print("17. Interesting patterns (Challenge 3)")
print("=" * 60)

# NEW (v3): apply a minimum case-count threshold before flagging "unusual"
# mortality patterns, so a single death on a handful of confirmed cases
# doesn't produce a misleading 10-30% "mortality rate" outlier.
MIN_CASES_FOR_RATE_ANALYSIS = 100
reliable = country_totals[country_totals["Confirmed"] >= MIN_CASES_FOR_RATE_ANALYSIS]
# FIX (v4): use the average mortality rate of THIS filtered `reliable`
# population as the baseline, not the unfiltered all-country average. The
# unfiltered average mixes in tiny countries (e.g. a single-digit case
# count with 1 death) whose extreme rates don't belong in a baseline being
# compared against an already-filtered, more reliable population.
avg_mortality_reliable = reliable["Mortality Rate (%)"].mean()
print(f"(Note: patterns below require at least {MIN_CASES_FOR_RATE_ANALYSIS} confirmed "
      f"cases, to avoid tiny-sample-size mortality rate distortions. Baseline average "
      f"mortality rate among these {len(reliable)} countries: {avg_mortality_reliable:.2f}%.)\n")

high_cases_low_death = reliable[
    (reliable["Confirmed"] > reliable["Confirmed"].median())
    & (reliable["Mortality Rate (%)"] < avg_mortality_reliable)
]
print("Countries with high case counts but below-average mortality rate:")
print(high_cases_low_death[["Confirmed", "Deaths", "Mortality Rate (%)"]])

low_cases_high_death = reliable[
    (reliable["Confirmed"] <= reliable["Confirmed"].median())
    & (reliable["Mortality Rate (%)"] > avg_mortality_reliable)
]
print("\nCountries with lower case counts but above-average mortality rate:")
print(low_cases_high_death[["Confirmed", "Deaths", "Mortality Rate (%)"]])

print("\n" + "=" * 60)
print("All sanity checks passed. Analysis complete.")
print("=" * 60)
