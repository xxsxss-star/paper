"""Frozen E8-A replay for Brute Force."""
from . import holdout

FAMILY = "Brute Force"
LABELS = holdout.LABELS[FAMILY]
crossing = holdout.crossing


def diagnostics(settings, meta):
    return holdout.diagnostics(settings, meta, FAMILY)


def publish(folder, tables, seed):
    holdout.publish(folder, tables, seed, FAMILY)


def execute(root, output, seed=42):
    holdout.execute(root, output, seed, FAMILY)


def main():
    holdout.main(FAMILY)


if __name__ == "__main__":
    main()
