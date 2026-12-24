import csv
import json
import math
import statistics
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

from analysis import analyze


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads(Path(analyze.OUT_DATA).read_text())
        cls.results = json.loads(Path(analyze.OUT_FINDINGS).read_text())

    def test_source(self):
        analyze.verify_checksum(analyze.RAW_CSV, self.results["dataset"]["sha256"])
        with open(analyze.RAW_CSV) as f:
            raw = list(csv.DictReader(f))
        self.assertEqual(len(raw), 1704)
        self.assertEqual(len({(d["country"], d["year"]) for d in raw}), len(raw))
        for d in raw:
            d["year"] = int(d["year"])
            for key in ("gdpPercap", "pop", "lifeExp"):
                d[key] = float(d[key])
        self.assertEqual(raw, self.rows)
        with self.assertRaises(SystemExit):
            analyze.verify_checksum(analyze.RAW_CSV, "wrong")

    def test_same_rows(self):
        y = [d["lifeExp"] for d in self.rows]
        x = [d["gdpPercap"] for d in self.rows]
        for name, values in (("headline", list(map(math.log10, x))), ("raw_gdp", x)):
            fit = self.results[name]
            self.assertEqual(fit["n"], len(y))
            self.assertAlmostEqual(fit["r_squared"], statistics.correlation(values, y)**2)
            self.assertAlmostEqual(fit["slope"], statistics.linear_regression(values, y).slope)

    def test_clustered_slope(self):
        # Independent calculation of the country sums for the slope variance.
        h = self.results["headline"]
        x = np.log10([r["gdpPercap"] for r in self.rows])
        errors = np.array([r["lifeExp"] for r in self.rows]) - h["intercept"] - h["slope"] * x
        scores = ((x - x.mean()) * errors).reshape(142, 12).sum(axis=1)
        se = np.linalg.norm(scores) / sum((x - x.mean())**2) * math.sqrt(142/141 * 1703/1702)
        self.assertAlmostEqual(h["se"], se)
        self.assertAlmostEqual(h["ci95_low"], h["slope"] - stats.t.ppf(.975, 141) * se)
        self.assertAlmostEqual(h["ci95_high"], h["slope"] + stats.t.ppf(.975, 141) * se)
        self.assertTrue(math.isclose(h["p_value"], 2 * stats.t.sf(abs(h["slope"] / se), 141)))

    def test_continent_units(self):
        with self.assertRaises(ValueError):
            analyze.mean_ci95(np.array([10.0]))
        groups = {}
        for name, summary in self.results["per_continent_lifeExp"].items():
            rows = [d["lifeExp"] for d in self.rows if d["continent"] == name]
            values = np.array(rows).reshape(-1, 12).mean(axis=1)
            groups[name] = values
            self.assertEqual(summary["n"], len(values))
            self.assertAlmostEqual(summary["mean"], values.mean())
            self.assertAlmostEqual(summary["std"], values.std(ddof=1))
        f, p = stats.f_oneway(*groups.values())
        self.assertAlmostEqual(self.results["anova"]["f_stat"], f)
        self.assertTrue(math.isclose(self.results["anova"]["p_value"], p))
        pairs = self.results["pairwise_ttests"]
        self.assertEqual(len(pairs), 10)
        for pair in pairs:
            a, b = groups[pair["a"]], groups[pair["b"]]
            t, p = stats.ttest_ind(a, b, equal_var=False)
            self.assertAlmostEqual(pair["mean_diff"], a.mean() - b.mean())
            self.assertAlmostEqual(pair["t_stat"], t)
            self.assertTrue(math.isclose(pair["p_value"], p))

    def test_published_numbers(self):
        readme = Path("README.md").read_text()
        opening = " ".join(readme.splitlines()[:5])
        h = self.results["headline"]
        year = self.results["headline_year_controlled"]
        anova = self.results["anova"]
        self.assertIn(f"{h['n']:,}", opening)
        for model in (h, self.results["raw_gdp"]):
            self.assertIn(f"{model['r_squared']:.1%}", opening)
            self.assertIn(f"{model['r_squared']:.3f}", readme)
        for number in (h["slope"], h["ci95_low"], h["ci95_high"], year["slope_loggdp"], anova["f_stat"]):
            self.assertIn(f"{number:.2f}", readme)
        self.assertLess(h["p_value"], 1e-15)
        self.assertIn(f"{year['r_squared']:.3f}", readme)
        self.assertIn(f"{anova['p_value']:.2e}", readme)
        self.assertIn(self.results["dataset"]["sha256"], readme)

    def test_rebuild(self):
        rows, findings = analyze.build()
        self.assertEqual(rows, self.rows)
        findings.pop("generated_at_utc")
        expected = self.results.copy()
        expected.pop("generated_at_utc")

        def compare(a, b):
            if isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for key in a:
                    compare(a[key], b[key])
            elif isinstance(a, list):
                for x, y in zip(a, b, strict=True):
                    compare(x, y)
            elif isinstance(a, float):
                self.assertTrue(math.isclose(a, b), (a, b))
            else:
                self.assertEqual(a, b)

        compare(findings, expected)
