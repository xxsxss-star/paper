"""Temporary samples.csv fixtures for the standalone Bot report."""
import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from ..e1.storage import table
from . import bot


def sample(i, old, new, label="Bot", setting="main"):
    result = dict(family="PortScan", seed=42, setting=setting, label=label,
                  file_id=0, source_row=i, subtype_id=2, exact=False,
                  file="test.csv", raw_overlap=False, near=False,
                  outcome=("both_pass" if old else "m2_only") if new else
                          ("m0_only" if old else "both_alert"))
    for method, passed in (("M0", old), ("M2", new)):
        result[method+"_distance"] = 1 if passed else 2
        result[method+"_radius"] = 1
        result[method+"_margin"] = 0 if passed else 1
        result[method+"_percentile"] = .8 if passed else .99
    return result


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Bot(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [dict(sample(10000, False, True), near=True),
                     sample(10001, False, True), sample(3, True, False),
                     sample(4, True, True), sample(5, False, False),
                     sample(6, False, True, "DoS")]

    def test_report_and_blocks(self):
        root, out = self.root/"input", self.root/"report"
        for slug, family in bot.FAMILIES.items():
            for seed in bot.SEEDS:
                folder = root/slug/f"seed_{seed}"
                folder.mkdir(parents=True)
                table(folder/"samples.csv", [dict(r, family=family, seed=seed, setting=s)
                      for s in bot.SETTINGS for r in self.rows])
        with redirect_stdout(io.StringIO()):
            bot.execute(root, out)
            bot.execute(root, out)
        counts = read_csv(out/"counts.csv")
        self.assertEqual(len(counts), 54)
        r = counts[0]
        self.assertEqual([int(r[k]) for k in ("predicted_normal", "both_pass", "m2_only",
                          "m0_only", "both_alert", "net", "all_added")], [5, 1, 2, 1, 1, 1, 3])
        self.assertAlmostEqual(float(r["bot_share"]), 2/3)
        self.assertEqual(float(r["top1_share"]), .5)
        blocks = [r for r in read_csv(out/"sources.csv") if r["scale"] == "block"]
        self.assertEqual([r["first_row"] for r in blocks[:2]], ["1", "10001"])
        profiles = read_csv(out/"profiles.csv")
        self.assertEqual(profiles[1]["near_rate"], "0.5")
        self.assertEqual(profiles[4]["n"], "1")
        self.assertEqual(profiles[4]["M2_percentile_median"], "0.8")
        self.assertIn("66.67%", (out/"report.md").read_text(encoding="utf-8"))

    def test_partial_scores_only(self):
        path = self.root/"samples.csv"
        table(path, [{k: v for k, v in self.rows[-1].items() if k not in ("file", "near", "raw_overlap")}])
        groups, full = bot.load(path, "PortScan", 42)
        self.assertFalse(full)
        tables = dict(counts=[], profiles=[], sources=[])
        bot.summarize(groups, full, "PortScan", 42, tables)
        self.assertIsNone(tables["counts"][0]["m0_conditional"])
        self.assertIsNone(tables["profiles"][1]["near"])
        self.assertEqual(tables["counts"][1]["status"], "missing")

    def test_bad_inputs(self):
        path = self.root/"samples.csv"
        for more in (self.rows[0], dict(self.rows[0], seed=17), dict(self.rows[0], source_row=9,
                     outcome="both_pass"), dict(self.rows[0], setting="1.0%")):
            table(path, self.rows+[more])
            with self.assertRaises(ValueError):
                bot.load(path, "PortScan", 42)
