"""E3-2: check whether class-wise retention changes the minimum feasible B1 q."""
import argparse
import os
from pathlib import Path

from common.checksums import sha256
from ..e1.metrics import CLASSES, QS
from ..e1.storage import read, stage, table, write

ROOT = Path(__file__).resolve().parents[3]/"outputs/research_1"
FOLD = Path("dos/seed_42")
C4 = ROOT/"e1_68d"/FOLD/"fit/C4"
SOURCE = ROOT/"e3_1_q95_99_68d"/FOLD
OUTPUT = ROOT/"e3_2_b1_68d"/FOLD
ATTACKS = CLASSES[1:]
POLICIES = {"K1": ("krr",), "K2": ("krr", "far"),
            "K3": ("krr", "relative"), "K4": ("krr", "far", "relative")}
PAIRS = (("K1", "K3"), ("K2", "K4"))


def verified(folder, name):
    marker = read(folder/"complete.json")
    if sha256(folder/name) != marker["files"][name]:
        raise ValueError(f"Checksum mismatch: {folder/name}")
    return marker["key"]


def count(rate, n):
    value = round(rate*n)
    if not 0 <= value <= n or abs(value-rate*n) > 1e-6:
        raise ValueError("Expected an unrounded E3-1 rate and its original denominator")
    return value


def retention(row, correct):
    fields, failed = {}, []
    for c in ATTACKS:
        n, hits = row["n_"+c], correct[c]
        accepted = count(row["car_"+c], n) if n else 0
        if not 0 <= accepted <= hits <= n:
            raise ValueError(f"Inconsistent C4 counts for {c}")
        # Use integer arithmetic at the inclusive 95% boundary.
        passed = hits > 0 and 100*accepted >= 95*hits
        fields.update({"correct_"+c: hits, "accepted_correct_"+c: accepted,
                       "recall_"+c: hits/n if n else None,
                       "relative_"+c: accepted/hits if hits else None, "pass_"+c: passed})
        if not passed:
            failed.append(c if hits else c+" (undefined)")
    return dict(**fields, pass_relative=not failed, failed_classes=", ".join(failed))


def candidates(locked):
    rows = []
    # E3-1 recorded the pre-rejection C4 correct counts in the correct-only
    # sample mask. No B4 centers, radii, or acceptance rates are used.
    counts = locked["B4_q95"]["counts"]
    correct = {c: counts["validation_used_"+c] for c in ATTACKS}
    for q in QS:
        b = locked[f"B1_q{round(100*q)}"]
        if b["rule"] != "B1" or b["q"] != q or b["status"] != "fixed":
            raise ValueError(f"Missing fixed E3-1 B1 result at q={q}")
        v = b["validation"]
        if any(v["n_"+c] != counts["validation_total_"+c] for c in CLASSES):
            raise ValueError("E3-1 validation counts disagree")
        row = dict(q=q, **v, **retention(v, correct),
                   pass_krr=v["krr"] >= .95, pass_far=v["far"] <= .03)
        for policy, checks in POLICIES.items():
            row[policy] = all(row["pass_"+k] for k in checks)
        rows.append(row)
    return rows


def select(rows):
    choices = {}
    for policy in POLICIES:
        feasible = sorted(r["q"] for r in rows if r[policy])
        choices[policy] = dict(policy=policy, q=feasible[0] if feasible else None,
                               status="selected" if feasible else "infeasible",
                               feasible_q=" ".join(map(str, feasible)))
    return choices


def compare(choices):
    for before, after in PAIRS:
        a, b = choices[before]["q"], choices[after]["q"]
        if a is None:
            effect = "原方案无可行点，无法比较"
        elif b is None:
            effect = "新增约束后无可行点"
        else:
            effect = "选点不变" if a == b else "选点改变"
        removed = set(choices[before]["feasible_q"].split()) - set(choices[after]["feasible_q"].split())
        yield dict(pair=after+" vs "+before, before_q=a, after_q=b,
                   excluded_q=" ".join(sorted(removed)), effect=effect)


def publish(path, rows):
    choices = select(rows)
    table(path/"candidates.csv", rows)
    table(path/"selection.csv", list(choices.values()))
    table(path/"effect.csv", list(compare(choices)))
    write(path/"selection.json", choices)


def evaluate(source, lock_hash, choices):
    folder = source/"evaluation"
    if verified(folder, "results.json") != lock_hash:
        raise ValueError("E3-1 evaluation belongs to another calibration")
    results = read(folder/"results.json")
    rows = []
    for subset in ("all", "no_train_overlap"):
        clf, = [r for r in results["classifications"] if r["subset"] == subset and r["arm"] == "C4"]
        for policy, choice in choices.items():
            q = choice["q"]
            if q is None:
                rows.append(dict(policy=policy, subset=subset, status="infeasible", q=None))
                continue
            row, = [r for r in results["rows"] if r["subset"] == subset and r["arm"] == "C4"
                    and r["rule"] == "B1" and r["q"] == q and r["status"] == "fixed"]
            hits = {c: count(clf["recall_"+c], row["n_"+c]) if row["n_"+c] else 0 for c in ATTACKS}
            rows.append(dict(policy=policy, **row, **retention(row, hits)))
    return rows


def summarize(path, rows, choices, tests):
    table(path/"metrics.csv", tests)
    lines = ["# E3-2 · C4 / B1 · DoS / seed 42", "",
             "K1 要求已知保留率 ≥95%。K2 加正常总误报率 ≤3%。K3 在 K1 上加五类攻击各自相对保留率 ≥95%。K4 同时要求三项。", "",
             "## 第三个约束对选点的影响", ""]
    for d in compare(choices):
        lines.append(f"- {d['pair']}　{d['before_q'] or '—'} → {d['after_q'] or '—'}，{d['effect']}。"
                     f"排除的候选 q 为 {d['excluded_q'] or '无'}。")
    lines += ["", "## 验证集（五类攻击列为相对保留率）", "",
              "| q | 已知保留 | 正常总误报 | "+" | ".join(ATTACKS)+" | 未通过类别 |",
              "|---:|"+"---:|"*7+"---|"]

    def pct(x):
        return "—" if x is None else f"{x:.4%}"

    for r in rows:
        cells = [str(r["q"]), pct(r["krr"]), pct(r["far"])]
        cells += [pct(r["relative_"+c]) for c in ATTACKS]
        lines.append("| "+" | ".join(cells+[r["failed_classes"] or "无"])+" |")
    lines += ["", "## 全量测试（只评价已锁定的分位数）", "",
              "| 方案 | q | 已知保留 | 正常总误报 | Bot 正确接纳 | Bot 相对保留 | DoS 拒识 | DoS 正常放行 |",
              "|---|"+"---:|"*7]
    for r in tests:
        if r["subset"] == "all":
            cells = [r["policy"], str(r["q"] or "无可行点")]
            cells += [pct(r.get(k)) for k in ("krr", "far", "car_Bot", "relative_Bot", "urr", "unknown_pass")]
            lines.append("| "+" | ".join(cells)+" |")
    (path/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(source, c4, out, check=False):
    key = verified(c4, "best.pt")
    lock = source/"locked"
    previous = verified(lock, "boundaries.json")
    if (key["arm"] != "C4" or key["seed"] != 42 or key["classes"] != list(CLASSES)
            or len(key["features"]) != 68 or key["e0"] != previous["e0"]
            or previous["c4"] != sha256(c4/"complete.json") or previous["quantiles"] != list(QS)):
        raise ValueError("Expected original DoS/42 C4 and matching E3-1 results")
    rows = candidates(read(lock/"boundaries.json"))
    if check:
        print("Preflight OK. Verified C4 and five B1 validation points. Test results unopened.")
        return
    if any(out.resolve().is_relative_to(p.resolve()) for p in (source, c4, SOURCE, C4)):
        raise ValueError("Use an independent --output outside E1 C4 and E3-1")
    target = out/"locked"
    if out.exists() and any(out.iterdir()) and not (target/"complete.json").is_file():
        raise ValueError("Unrecognized output directory. Use a new --output.")
    lock_hash = sha256(lock/"complete.json")
    stage(target, dict(source=lock_hash, code=sha256(Path(__file__))), lambda p: publish(p, rows))
    choices = read(target/"selection.json")
    tests = evaluate(source, lock_hash, choices)
    stage(out/"summary", dict(selection=sha256(target/"complete.json"),
                              evaluation=sha256(source/"evaluation/complete.json")),
          lambda p: summarize(p, rows, choices, tests))
    print("E3-2 complete:", out/"summary/report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--c4", type=Path, default=C4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    execute(args.source, args.c4, args.output, args.check)
