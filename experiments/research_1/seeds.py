"""Run the frozen pipeline on E0 folds whose split seed is not 42.

e1.storage.Fold hard-pins DoS/42 (the protocol lock behind every published
checkpoint).  SeedFold keeps every verification but parameterises the split
seed, and this module touches none of the files listed in e1.configuration's
source hash, so all seed-42 chains stay valid.  Model training still uses the
fixed original seed; only the E0 partition changes.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from common.checksums import sha256
from .e1 import run as e1
from .e1.metrics import CLASSES
from .e1.storage import Fold, read


class SeedFold(Fold):
    """The Fold contract with an explicit split seed and holdout."""

    def __init__(self, path, seed, holdout="DoS"):
        self.path = path
        marker = read(path/"complete.json")
        self.hashes = marker["sha256"]
        self.manifest = read(self.verified("split_manifest.json"))
        mapping = read(self.verified("label_mapping.json"))
        names = read(self.verified("feature_names.json"))
        pre = read(self.verified("preprocessor.json"))
        m = self.manifest
        if (m["seed"] != seed or m["holdout"] != holdout or m["feature_count"] != 68
                or marker["key"] != m["source_key"]+f":{holdout}:{seed}"
                or mapping["known"] != list(CLASSES) or mapping["holdout"] != holdout
                or mapping["unknown"] != -1 or len(names) != 68 or names != pre["output"]
                or names[0] != "Destination Port"
                or names[-3:] != ["Protocol_0", "Protocol_6", "Protocol_17"]):
            raise ValueError(f"Expected the 68-dimensional {holdout}/{seed} E0 fold")
        self.names = names
        self.identity = sha256(path/"complete.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "e5", "e6"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--c4", type=Path, help="fit/C4 directory, required for e5 and e6")
    parser.add_argument("--e5", type=Path, help="E5 output directory, required for e6")
    parser.add_argument("--fit-only", action="store_true", help="fit: stop before test arrays")
    args = parser.parse_args()
    os.umask(0o077)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi and .venv.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    fold = SeedFold(args.data, args.seed)
    if args.command == "fit":
        e1.execute(fold, args.output, device, fit_only=args.fit_only)
        return
    if not args.c4:
        raise SystemExit("--c4 is required for e5 and e6")
    if args.command == "e5":
        from .e5 import run as e5
        e5.execute(fold, args.c4, args.output, device)
    else:
        if not args.e5:
            raise SystemExit("--e5 is required for e6")
        from .e6 import run as e6
        e6.execute(fold, args.c4, args.e5, args.output, device)


if __name__ == "__main__":
    main()
