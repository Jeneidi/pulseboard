# PulseBoard

How closely does GDP per person track life expectancy? This dashboard refits a regression and its 95% slope interval as you filter by continent and year.
On the same 1,704 Gapminder rows, **log GDP per person explained 65.2% of the variation in life expectancy, versus 34.1% for untransformed GDP per person**.
Both models used the same data for fitting and scoring. This comparison cannot establish cause or measure forecast accuracy.

[Explore the dashboard](https://jeneidi.github.io/pulseboard/) · [View the saved results](data/findings.json)

## What the slope means

Across 142 countries from 1952 to 2007, a tenfold difference in GDP per person
corresponded to **19.35 years** of difference in fitted life expectancy
(95% confidence interval **17.73 to 20.98 years**, two-sided p < 1e-15).
This compares country-year observations. It does not tell us how much longer
people would live if their country's income rose.

Both fits use ordinary least squares with an intercept. Each country-year
counts equally, regardless of population. The only change between them is
whether GDP per person enters directly or as its base-10 logarithm.

| Predictor | In-sample R² | Rows |
|---|---:|---:|
| GDP per person | 0.341 | 1,704 |
| log₁₀(GDP per person) | 0.652 | 1,704 |

Adding a linear year trend to the log model gives a slope of **17.89 years**
per tenfold difference and R² of **0.717**. This checks sensitivity to a
common time trend. Differences in education, health systems and other
factors could still explain part of the association.

## What changes with the filters

- The browser refits the line and recalculates the slope interval, p-value,
  R² and row count. The full dataset results stay fixed.
- Each country appears in 12 survey years. The regressions cluster standard
  errors by country so errors within a country can be correlated. They use
  a small-sample correction and a t distribution with one fewer degree of
  freedom than the number of countries. They assume independent countries.
- Oceania has only two countries. With Oceania alone the dashboard omits
  the slope interval and p-value. For one year it also omits the line.
- The bars and one-way ANOVA use one mean per country over the selected
  years. The bars show continent means with 95% t intervals. Across all
  five continents, **F = 67.38** and **p ≈ 2.05e-31**. The saved results
  also include ten pairwise Welch tests. Their p-values are unadjusted.

Treat the intervals and tests as exploratory. We have not verified independence
between countries, normality within continents or equal variances for ANOVA.
Repeated filtering can turn up chance patterns. National averages hide
inequality, and five-year observations can miss changes between surveys.

## Reproduce and check the results

The [source CSV](data/gapminder_raw.csv) comes from
[Gapminder via Plotly](https://raw.githubusercontent.com/plotly/datasets/master/gapminderDataFiveYear.csv).
The recorded download date is 2026-06-24. Before fitting, Python checks the
local CSV against SHA-256
`714f8a23e9d7429052a1e9b45d20b9adeb64f46c067ed46320e68182e4607b6d`.

From the repository root, use Python 3.11 and Node.js 24.

```bash
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v && node --test tests/app.test.js
```

The tests rebuild the analysis in memory, compare it with the saved numbers
and check the browser calculations and error handling with a simulated DOM.
They do not test browser layout. Run `python analysis/analyze.py` to rewrite
`data/gapminder.json` and `data/findings.json` from the CSV.

To run locally, start `python -m http.server 8000 --bind 127.0.0.1` and open
[the dashboard](http://127.0.0.1:8000/). The static site needs no API key.
On load, JavaScript checks the country-year panel and compares the full slope,
interval, p-value, R² and row count with Python before displaying results.

## License

The code uses the [MIT license](LICENSE). Archivo uses the [SIL Open Font License](fonts/OFL.txt).
