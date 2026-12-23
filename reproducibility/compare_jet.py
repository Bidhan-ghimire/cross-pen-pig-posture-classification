"""Check the Jet comparison on 3,804 observations or repeat the six fits with --fit."""
import argparse
import csv
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from check_results import HERE, LABELS, PENS, score, write_counts

METHODS = ("box_jet", "watershed_jet", "dense_jet")
REGIONS = {"0": "split", "1": "individual"}
SEED = 234


def cohort():
    with (HERE / "splits/observations.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["decision"] in ("keep", "review_excluded")]
    assert len(rows) == len({r["id"] for r in rows}) == 3804
    assert len({r["id"].rsplit("_", 1)[0] for r in rows}) == 992
    for p, sizes in zip(PENS, ((1247, 324, 45), (1691, 421, 76))):
        roles = Counter(r["source_role"] for r in rows if r["id"][:2] == p)
        assert tuple(roles[k] for k in ("train", "val", "gap")) == sizes
    return rows


def cell(r):
    return r["id"][:2], REGIONS[r["cluster_pass"]], r["original_posture"]


def counts(method, epoch, rows, predictions):
    bins = {}
    for r, pred in zip(rows, predictions, strict=True):
        bins.setdefault(cell(r), Counter())[int(pred)] += 1
    for (pen, region, actual), group in sorted(bins.items()):
        yield dict(method=method, test_pen=pen, selected_epoch=epoch, region=region,
                   actual=actual, **{k: group[i] for i, k in enumerate(LABELS)})


def evaluate(path):
    support = Counter(map(cell, cohort()))
    runs, epochs = {}, {}
    correct = Counter()
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            method, pen = r["method"], r["test_pen"]
            region, actual = r["region"], r["actual"]
            key = (method, pen)
            epoch = int(r["selected_epoch"])
            assert 1 <= epoch <= 40 and epochs.setdefault(key, epoch) == epoch
            values = [int(r[k]) for k in LABELS]
            assert min(values) >= 0 and sum(values) == support[pen, region, actual] > 0
            groups = runs.setdefault(key, {})
            assert (region, actual) not in groups
            y = LABELS.index(actual)
            groups[region, actual] = y, {"best": values}
            correct[method, region] += values[y]
    assert set(runs) == set(product(METHODS, PENS))
    for (_, pen), groups in runs.items():
        assert set(groups) == {(g, a) for p, g, a in support if p == pen}
    scores = {k: score(g, "best", balance=False) for k, g in runs.items()}
    return scores, epochs, correct


def report(path):
    scores, epochs, correct = evaluate(path)
    print("Jet inputs (3,804 observations). Weighted F1 by train -> test and equal-pen means (%)")
    print("method              1 -> 2   2 -> 1  weighted  macro  sitting F1   epochs")
    for method in METHODS:
        a, b = (scores[method, pen] for pen in reversed(PENS))
        avg = {k: mean([a[k], b[k]]) for k in a}
        sel = [epochs[method, pen] for pen in reversed(PENS)]
        print(f"{method:18} {a['weighted']:7.2f}  {b['weighted']:7.2f}  {avg['weighted']:7.2f}"
              f"  {avg['macro']:6.2f}  {avg['sitting']:8.2f}    {sel[0]:2d}, {sel[1]:2d}")
    gains = {g: correct["dense_jet", g] - correct["watershed_jet", g] for g in REGIONS.values()}
    print("Net correct difference, dense minus sparse:", sum(gains.values()),
          "including", gains["split"], "from split clusters.")


def reproduce(work, weights, fit):
    # Keep the default score check independent of all ML and imaging packages.
    import hashlib
    import numpy as np
    import train
    import torch
    from prepare import JET_SHA

    train.configure()
    rows = cohort()
    root = work / "jet"
    labels = np.load(root / "labels.npy")
    np.testing.assert_array_equal(labels, [LABELS.index(r["original_posture"]) for r in rows])
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == train.WEIGHTS
    train.initialize(weights, SEED)
    arrays = {}
    for name in METHODS:
        arrays[name] = np.load(root / (name + ".npy"), mmap_mode="r")
        assert arrays[name].shape == (3804, 480, 480, 3)
        assert hashlib.sha256(arrays[name]).hexdigest() == JET_SHA[name]
    digest = hashlib.sha256()
    for p in PENS:
        ix = train.indices(rows, p, "train")
        for epoch in range(train.EPOCHS):
            perm = train.order(len(ix), SEED, epoch)
            ids = "\n".join(rows[i]["id"] for i in ix[perm.numpy()])
            digest.update(hashlib.sha256(ids.encode()).hexdigest().encode())
    assert digest.hexdigest() == "936010a47639ef0df858ea8b039e5d6a230e1b6b812058533cf80eae30a8e99e"
    print("Verified all three pixel arrays, original labels, initialization and 80 epoch orders.")
    if not fit:
        return

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    output = root / "runs"
    output.mkdir(exist_ok=False)
    selected = {}
    for pen, method in product(PENS, METHODS):
        data = rows, arrays[method], labels, np.ones(len(rows), np.float32)
        model = train.initialize(weights, SEED).to(device="cuda", memory_format=torch.channels_last)
        dest = output / f"{pen}_{method}"
        selected[pen, method] = train.fit(model, "A", SEED, pen, data, dest)
        del model

    result = []
    for (pen, method), epoch in selected.items():
        model = train.initialize(weights, SEED).to(device="cuda", memory_format=torch.channels_last)
        path = output / f"{pen}_{method}" / "best.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        ix = train.indices(rows, pen, "test")
        pred, _, _ = train.infer(model, torch.from_numpy(arrays[method][ix]),
                                 torch.from_numpy(labels[ix]).cuda())
        result.extend(counts(method, epoch, [rows[i] for i in ix], pred))
        del model
    path = output / "jet_counts.csv"
    write_counts(path, result)
    report(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--counts", type=Path, default=HERE / "results/jet_counts.csv")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--check", type=Path, metavar="WORK", help="Verify prepared inputs and exit")
    mode.add_argument("--fit", type=Path, metavar="WORK", help="Run all six fits")
    cli.add_argument("--weights", type=Path, default=Path("yolo11m-cls.pt"))
    args = cli.parse_args()
    if args.check or args.fit:
        reproduce(args.check or args.fit, args.weights, bool(args.fit))
    else:
        report(args.counts)
