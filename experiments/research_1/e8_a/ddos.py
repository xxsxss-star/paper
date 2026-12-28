"""Frozen E8-A replay for DDoS."""
from . import holdout

FAMILY = "DDoS"
LABELS = holdout.LABELS[FAMILY]
crossing = holdout.crossing


def execute(root, output, seed=42):
    holdout.execute(root, output, seed, FAMILY)


def main():
    holdout.main(FAMILY)


if __name__ == "__main__":
    main()
