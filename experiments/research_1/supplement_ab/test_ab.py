import csv
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ..e1.storage import inventory, read, table, write
from . import __main__ as ab


def seal(path, key, data=False):
    ab_marker = ab.marker(path)
    write(ab_marker, {"key": key, "sha256" if data else "files": inventory(path)})
    return ab.sha256(ab_marker)


def fixture(root, seed):
    def folder(prefix, name):
        path = root/prefix/"research_1"/name/"dos"/f"seed_{seed}"
        path.mkdir(parents=True)
        return path

    data = folder("data", "e0_85_68d")
    write(data/"split_manifest.json", dict(seed=seed, holdout="DoS", feature_count=68,
          source_key="data", splits={"unknown_test": {"families": {"DoS": 5}}}))
    write(data/"label_mapping.json", dict(subtypes=["DoS "+s for s in ab.SIZES]))
    src = dict(file_id=np.array([0, 1, 1, 1, 1]), source_row=np.array([1, 1, 2, 3, 4]),
               y=np.full(5, -1))
    np.savez(data/"unknown_test.npz", **src, subtype_id=[0, 0, 1, 2, 3])
    identity = seal(data, f"data:DoS:{seed}", True)
    for name in ("e3_1_q95_99_68d", "e5_68d_rerun"):
        if name.startswith("e3") and seed != 42:
            continue
        path = folder("outputs", name)
        (path/"locked").mkdir()
        lock = seal(path/"locked", dict(e0=identity, c4="model", seed=42))
        ev = path/"evaluation"
        ev.mkdir()
        if seed == 42:
            for split in ("known", "unknown"):
                arr = dict(src, pred=[0, 0, 0, 1, 0])
                if split == "known":
                    arr["y"] = np.array([0, 0, 0, 1, 0])
                old = [-1, -1, 0, -1, 0]
                if name.startswith("e3"):
                    arr.update(B1_q97_out=old, B1_q98_out=[0, 0, 0, 1, 0])
                    arr = {k: np.asarray(v)[::-1] for k, v in arr.items()}
                else:
                    arr.update(M0_out=old, M2_out=[0, -1, -1, 1, -1])
                np.savez(ev/(split+"_test_decisions.npz"), **arr)
        evaluation = seal(ev, lock)
    summary = path/"summary"
    summary.mkdir()
    val = [dict(method=m, q=q, status="fixed", far=.02, krr=.98, correct_accept=.95)
           for m, q in zip(ab.METHODS, (.97, .98))]
    table(summary/"validation.csv", val)
    table(summary/"metrics.csv", [dict(r, arm="C4", subset=s, known_n=5, unknown_n=5,
          min_car=.6, limiting_class="Bot", urr=.6, unknown_pass=.4-i*.2, unknown_as_attack=i*.2)
          for s in ("no_train_overlap", "all") for i, r in enumerate(val)])
    seal(summary, evaluation)
    e6 = folder("outputs", "e6_extra_68d")
    (e6/"evaluation").mkdir()
    key = seal(e6/"evaluation", dict(e5=lock, e5eval=evaluation, e0=identity, c4="model"))
    (e6/"summary").mkdir()
    table(e6/"summary/destinations.csv", [dict(method=m, family=f, verdict="Unknown", count=n)
          for m in ab.METHODS for f, n in ab.FAMILIES.items()])
    seal(e6/"summary", key)
    return path


class Analysis(unittest.TestCase):
    def test_pipeline(self):
        with TemporaryDirectory() as tmp, patch.object(ab, "SIZES", dict(
                Hulk=2, GoldenEye=1, slowloris=1, Slowhttptest=1)), redirect_stdout(StringIO()):
            root = Path(tmp)
            for seed in (42, 17, 2026):
                path = fixture(root, seed)
            out = root/"result"
            self.assertEqual(ab.run(root, out), 0)
            def rows(name):
                with (out/name).open() as stream:
                    return list(csv.DictReader(stream))
            self.assertEqual(rows("A_added.csv")[0]["reject_rate"], "0.5")
            self.assertEqual(rows("A_added.csv")[3]["reject_rate"], "")
            self.assertEqual(rows("A_transitions.csv")[1]["reject"], "2")
            self.assertEqual(rows("B_subtypes.csv")[6]["reject_rate"], "0.5")
            self.assertEqual(rows("B_subtypes.csv")[4]["reject_rate"], "0.6")
            self.assertEqual(rows("B_seeds.csv")[5]["combined_reject"], "47")
            (path/"summary/validation.csv").unlink()
            self.assertEqual(ab.run(root, root/"incomplete"), 2)
            self.assertIn("2026 validation.csv", (root/"incomplete/report.md").read_text())
            self.assertIn("rerun", read(out/"sources.json")["42"]["e5"])

    def test_duplicate(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.savez(path/"input.npz", file_id=[1, 1], source_row=[2, 2], y=[0, 0])
            seal(path, {})
            with self.assertRaisesRegex(ValueError, "重复"):
                ab.load_rows(path/"input.npz", ())

    def test_bad_anchor(self):
        with self.assertRaisesRegex(ValueError, "M0"):
            ab.paired("DoS", dict(B1_q97_out=[-1], B1_q98_out=[0]), dict(M0_out=[0], M2_out=[0]))

    def test_wrong_prediction(self):
        with self.assertRaisesRegex(ValueError, "pred"):
            ab.match(dict(pred=[0]), dict(pred=[1]))
