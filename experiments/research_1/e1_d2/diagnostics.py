"""Compare the same validation rows before rejection, including errors in both directions."""
import numpy as np

from ..e1.metrics import CLASSES, N, classification, ratio

BOT = CLASSES.index("Bot")
NORMAL = CLASSES.index("Normal")
PACKETS = ("Total Fwd Packets", "Total Backward Packets")


def partitions(x, names, preprocessor, missing):
    """Recover packet counts for reporting only. Never add the masks to X."""
    def restore(name):
        i = names.index(name)
        field = preprocessor["fields"][i]
        if (field["name"] != name or field["kind"] != "log1p_zscore"
                or field["scale"] <= 0 or missing[name] != 0):
            raise ValueError(f"Cannot reliably recover {name} in this E0 fold")
        return np.rint(np.expm1(x[:, i].astype(np.float64)*field["scale"] + field["mean"]))

    short = (restore(PACKETS[0]) == 1) & (restore(PACKETS[1]) == 1)
    port = restore("Destination Port") == 8080
    return {"all": np.ones(len(x), dtype=bool), "short": short, "other": ~short,
            "short_dst8080": short & port, "short_other_dst": short & ~port}


def confusion(y, pred):
    if (pred.shape != y.shape or pred.dtype.kind not in "iu"
            or np.any(pred < 0) or np.any(pred >= N)):
        raise ValueError("Expected one pre-rejection known class per row")
    return np.bincount(N*y.astype(np.int64) + pred.astype(np.int64),
                       minlength=N*N).reshape(N, N)


def measure(y, pred, baseline, masks, split, model):
    rows, matrices = [], []
    for group, mask in masks.items():
        truth, guess, c4 = y[mask], pred[mask], baseline[mask]
        cm = confusion(truth, guess)
        actual = int(cm[BOT].sum())
        called = int(cm[:, BOT].sum())
        tp = int(cm[BOT, BOT])
        normal = int(cm[NORMAL].sum())
        fp_normal = int(cm[NORMAL, BOT])
        key = dict(model=model, split=split, group=group)
        rows.append(dict(
            **key, n=len(truth), bot_n=actual, bot_correct=tp, bot_missed=actual-tp,
            bot_to_normal=int(cm[BOT, NORMAL]), bot_recall=ratio(tp, actual),
            bot_precision=ratio(tp, called), bot_f1=ratio(2*tp, actual+called),
            normal_n=normal, normal_to_bot=fp_normal, normal_to_bot_rate=ratio(fp_normal, normal),
            normal_as_attack=normal-int(cm[NORMAL, NORMAL]),
            normal_as_attack_rate=ratio(normal-int(cm[NORMAL, NORMAL]), normal),
            other_attack_to_bot=called-tp-fp_normal,
            recovered_vs_c4=int(((truth == BOT) & (guess == BOT) & (c4 != BOT)).sum()),
            lost_vs_c4=int(((truth == BOT) & (guess != BOT) & (c4 == BOT)).sum()),
            **classification(truth, guess)))
        for label, counts in zip(CLASSES, cm):
            matrices.append(dict(**key, actual=label, **dict(zip(CLASSES, counts.tolist()))))
    return rows, matrices


def report(rows):
    def pct(x):
        return "—" if x is None else f"{x:.2%}"

    def hit(row):
        return f"{row['bot_correct']}/{row['bot_n']} ({pct(row['bot_recall'])})"

    lines = ["# E1-D2 · DoS / seed 42 · 68 维", "",
             "仅比较已知六分类的拒识前预测。短流指正反向各 1 包。分母为 0 时显示 —。"]
    for split, title in (("validation", "验证集"), ("train", "训练集")):
        data = {(r["model"], r["group"]): r for r in rows if r["split"] == split}
        models = [m for m, group in data if group == "all"]
        lines += ["", f"## {title}", "",
                  "| 模型 | 短流 Bot 命中 | 其他 Bot 命中 | 总体 Bot 召回 | Bot 精确率 | Bot F1 | 六类 Macro-F1 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name in models:
            r = data[name, "all"]
            cells = [name, hit(data[name, "short"]), hit(data[name, "other"])]
            cells += [pct(r[k]) for k in ("bot_recall", "bot_precision", "bot_f1", "macro_f1")]
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", "| 模型 | 短流 Bot → Normal | 短流 Normal → Bot | 全部 Normal → Bot | 其他攻击 → Bot | 全部 Normal → 任意攻击 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name in models:
            r, s = data[name, "all"], data[name, "short"]
            lines.append(f"| {name} | {s['bot_to_normal']} | {s['normal_to_bot']} | "
                         f"{r['normal_to_bot']} | {r['other_attack_to_bot']} | "
                         f"{r['normal_as_attack']}/{r['normal_n']} |")
    lines += ["", "先看验证集短流 Bot 的改善是否伴随正常误报增加，再对比训练集与验证集。",
              "树模型的训练集指标是拟合结果。已有 C4 用验证集早停，验证结果仅作诊断。",
              "各组分母、目的端口分组及相对 C4 新增和损失的命中数见 metrics.csv。"]
    return "\n".join(lines) + "\n"
