# COVID-19 Data Analysis and Visualization

Exploratory data analysis, visualization, and advanced insights on the
`covid_19_clean_complete.csv` dataset (22 Jan 2020 – 27 Jul 2020, 187
countries, 49,068 daily records), built with Pandas, NumPy, Matplotlib,
Seaborn, and SciPy.

## Contents

- `covid_analysis.py` — full analysis script: data cleaning, EDA, 11
  visualizations, and the advanced-challenge sections (Impact Score,
  country classification, pattern detection).
- `report/COVID_19_Analysis_Report.docx` — the written report with all
  findings, tables, and embedded charts.
- `charts/` — all 11 generated chart images.
- `assignment_instructions.docx` — the original assignment brief.
- `requirements.txt` — Python dependencies.

## Running it

```bash
pip install -r requirements.txt
python covid_analysis.py
```

Place `covid_19_clean_complete.csv` in the same folder as the script
before running (not included in this repo).

## Summary of findings

- The pandemic's footprint was heavily concentrated: the Americas held
  53.6% of confirmed cases, and only 3 countries (US, Brazil, UK) were
  classified as "High Impact."
- Case count and death count are strongly correlated (r = 0.94,
  p < 0.001) but not interchangeable — mortality rate varies more than
  10x across the top 10 countries, driven by healthcare capacity,
  testing intensity, and reporting methodology.
- Global case growth was still accelerating, not flattening, by the end
  of the observation window.
- Spread rate and outbreak size are distinct signals: a 7-day rolling
  average shows every top-10 country followed the same rise-then-decline
  curve, just offset in time.
- Some apparent "extremes" (e.g. the UK's near-zero recorded recovery
  rate) are more likely data-reporting artifacts than real
  epidemiological findings.

See the full report in `report/COVID_19_Analysis_Report.docx` for
details, methodology notes, and all 11 charts with explanations.
