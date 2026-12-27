"""CPU checks for the relaxed split-seed fold loader."""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .e1 import run as e1
from .e1.storage import Fold, inventory, read, write
from .e1.test_e1 import fixture
from .seeds import SeedFold


def reseed(folder, seed=17, holdout="DoS"):
    m = read(folder/"split_manifest.json")
    m["seed"], m["holdout"] = seed, holdout
    write(folder/"split_manifest.json", m)
    write(folder/"complete.json", dict(key=f"fixture:{holdout}:{seed}",
                                       sha256=inventory(folder)))


class TestSeedFold(unittest.TestCase):
    def test_locks_move_with_the_manifest(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            data = Path(tmp)/"data"
            data.mkdir()
            fixture(data)
            self.assertEqual(Fold(data).manifest["seed"], 42)
            with self.assertRaisesRegex(ValueError, "DoS/17"):
                SeedFold(data, 17)
            reseed(data)
            fold = SeedFold(data, 17)
            self.assertEqual(fold.identity, e1.configuration(fold, torch.device("cpu"))["e0"])
            with self.assertRaisesRegex(ValueError, "DoS/42"):
                SeedFold(data, 42)
            with self.assertRaisesRegex(ValueError, "Bot/17"):
                SeedFold(data, 17, holdout="Bot")
            tampered = read(data/"split_manifest.json")
            tampered["seed"] = 42
            write(data/"split_manifest.json", tampered)
            with self.assertRaisesRegex(ValueError, "checksum"):
                SeedFold(data, 42)


if __name__ == "__main__":
    unittest.main()
