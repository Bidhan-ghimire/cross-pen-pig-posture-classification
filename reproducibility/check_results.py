"""Recompute cross-pen F1 scores from per-group prediction counts using only Python."""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
LABELS = ("lateral_lying", "sitting", "standing", "sternal_lying")
PENS = ("p1", "p2")
SEEDS = (234, 235, 236)
ARMS = ("A", "B")
STATES = ("best", "final")


def observations():
    with (HERE / "splits/observations.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["id"] for r in rows}) == 4120
    assert sum(int(r["cluster_pass"]) for r in rows) == 2012
    assert sum(int(r["watershed_pass"]) for r in rows) == 3835
    assert Counter(r["decision"] for r in rows) == {
        "failed": 285, "marker_mismatch": 3, "partial_group": 28, "review_excluded": 296, "keep": 3508}
    return [r for r in rows if r["decision"] == "keep"]


def group_counts(test_pen, seed, treatment, best_epoch, rows, actual, best, final):
    """Compress one pair of prediction vectors without losing confusion matrix information."""
    cells = defaultdict(Counter)
    for r, y, b, f in zip(rows, actual, best, final, strict=True):
        key = (r["group_id"], LABELS[y])
        cells[key]["best_" + LABELS[b]] += 1
        cells[key]["final_" + LABELS[f]] += 1
    for (group, posture), counts in sorted(cells.items()):
        item = dict(test_pen=test_pen, seed=seed, treatment=treatment, best_epoch=best_epoch,
                    group_id=group, actual=posture)
        for state, label in product(STATES, LABELS):
            column = state + "_" + label
            item[column] = counts[column]
        yield item


def write_counts(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(groups, state, balance):
    """Each group's true posture is constant. Preserve the total for each posture."""
    support = Counter()
    n_groups = Counter()
    for actual, counts in groups.values():
        support[actual] += sum(counts[state])
        n_groups[actual] += 1
    cm = [[0.] * 4 for _ in LABELS]
    for actual, counts in groups.values():
        n = sum(counts[state])
        weight = support[actual] / (n_groups[actual] * n) if balance else 1.
        for j, count in enumerate(counts[state]):
            cm[actual][j] += weight * count
    f1 = [200 * cm[i][i] / (support[i] + sum(row[i] for row in cm)) for i in range(4)]
    return dict(zip(LABELS, f1), macro=mean(f1),
                weighted=sum(f1[i] * support[i] for i in range(4)) / sum(support.values()))


def evaluate(path):
    rows = observations()
    assert len(rows) == len({r["id"] for r in rows}) == 3508
    sizes = Counter((r["id"][:2], r["group_id"]) for r in rows)
    assert len(sizes) == 283
    runs = defaultdict(dict)
    epochs, truth = {}, {}
    for r in rows:
        key = (r["id"][:2], r["group_id"])
        label = LABELS.index(r["posture"])
        assert truth.setdefault(key, label) == label
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            pen, group = row["test_pen"], row["group_id"]
            key = (pen, int(row["seed"]), row["treatment"])
            epoch = int(row["best_epoch"])
            assert 1 <= epoch <= 40 and epochs.setdefault(key, epoch) == epoch
            assert group not in runs[key] and (pen, group) in sizes
            actual = LABELS.index(row["actual"])
            assert truth[pen, group] == actual
            counts = {}
            for state in STATES:
                values = [int(row[state + "_" + name]) for name in LABELS]
                assert min(values) >= 0 and sum(values) == sizes[pen, group]
                counts[state] = values
            runs[key][group] = actual, counts
    assert set(runs) == set(product(PENS, SEEDS, ARMS))
    scores = {}
    for (pen, seed, arm), groups in runs.items():
        assert set(groups) == {g for p, g in sizes if p == pen}
        for state, balance in product(STATES, (False, True)):
            scores[pen, seed, arm, state, balance] = score(groups, state, balance)
    return scores, epochs


def report(scores, epochs, detail=False):
    if detail:
        print("test  seed  arm  selected  weighted F1 (%)   group macro F1 (%)")
        print("                            best  epoch40       best  epoch40")
        for key in sorted(epochs):
            pen, seed, arm = key
            values = [scores[key + (s, b)][m] for b, m in ((False, "weighted"), (True, "macro"))
                      for s in STATES]
            print(f"{pen:4}  {seed}    {arm}     {epochs[key]:2d}      "
                  f"{values[0]:6.2f}  {values[1]:6.2f}     {values[2]:6.2f}  {values[3]:6.2f}")
    for balanced, metric in ((False, "weighted"), (True, "macro"), (False, "macro")):
        print("\n" + ("Group-balanced " if balanced else "Ordinary ") + metric + " F1 (%)")
        print("arm  state   P1 -> P2  P2 -> P1     mean    seed SD")
        for arm, state in product(ARMS, STATES):
            def value(p, s):
                return scores[p, s, arm, state, balanced][metric]
            d2, d1 = (mean(value(p, s) for s in SEEDS) for p in reversed(PENS))
            paired = [mean(value(p, s) for p in PENS) for s in SEEDS]
            print(f" {arm}   {state:5}   {d2:7.2f}   {d1:7.2f}   {mean(paired):6.2f}   {stdev(paired):6.2f}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("counts", type=Path, nargs="?", default=HERE / "results/group_counts.csv")
    cli.add_argument("--detail", action="store_true", help="Show each paired seed and checkpoint")
    args = cli.parse_args()
    report(*evaluate(args.counts), args.detail)
