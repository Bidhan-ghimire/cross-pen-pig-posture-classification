"""Paired YOLO11m-cls fits, validation selection and evaluation on the other pen."""
import argparse
import hashlib
import math
import os
import random
from collections import Counter
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["YOLO_OFFLINE"] = "true"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics import YOLO

from check_results import (ARMS, PENS, SEEDS, STATES, evaluate, group_counts, observations,
                           report, write_counts)

BATCH, EPOCHS = 32, 40
WEIGHTS = "80583b974e44292d56fc5ba4d26cd0bb04e77edc8bbf4317f7ce678147156dd5"
PIXELS = "a780afcc4e90ab16a92deee9b12618e0f55135398923b685db7476be9a63b73b"
LABELS = "d9008fe72e467f9646bf03f005bc4e823520c881cfa93213a3780f6e7b1ab263"
COEFFICIENTS = "c06045ca04d303c9ade74b67548b81b805776d4b3f52c9bc75827a54ae1e235b"
ORDERS = "1b6851f9e905bf1aa070bb6880e7b7f46bb430b53f5def0256f4b6c1bd1179d7"
INITIAL = {
    234: "27f61178324dd4432dfaffd3664ec31e4487ea1cf1b78786d7129df6ba1bd5eb",
    235: "0698d26d5cbf69c82720817c5fa5efe7a04ff0fab1a785463479c0178c20631a",
    236: "593d990f0584c30138e324ffd324d4b89e5d4b8af2d85b499bcffc89a7360ce0",
}


def reset(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def initialize(weights, seed):
    model = YOLO(str(weights), verbose=False).model.model.float()
    assert all(block.f == -1 for block in model) and model[-1].linear.out_features == 1000
    reset(seed)
    model[-1].linear = nn.Linear(model[-1].linear.in_features, 4)
    model.requires_grad_(True)
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.contiguous().numpy().tobytes())
    assert digest.hexdigest() == INITIAL[seed]
    reset(seed)
    return model


def indices(rows, pen, role):
    if role == "test":
        return np.array([i for i, r in enumerate(rows) if r["id"][:2] != pen])
    return np.array([i for i, r in enumerate(rows) if r["id"][:2] == pen and r["source_role"] == role])


def coefficients(rows, labels):
    """B uses training repeats only. Normalize separately in each pen and true class."""
    w = np.ones(len(rows), np.float32)
    for pen in PENS:
        train = indices(rows, pen, "train")
        for label in range(4):
            ix = train[labels[train] == label]
            groups = [rows[i]["group_id"] for i in ix]
            sizes = Counter(groups)
            scale = len(ix) / sum(map(math.sqrt, sorted(sizes.values(), reverse=True)))
            w[ix] = [scale / math.sqrt(sizes[g]) for g in groups]
            assert abs(w[ix].sum(dtype=np.float64) - len(ix)) < 1e-4
    return w


def order(n, seed, epoch):
    rng = torch.Generator().manual_seed(seed * 1000 + epoch)
    return torch.randperm(n, generator=rng)


def check(work, weights):
    rows = observations()
    images = np.load(work / "images.npy", mmap_mode="r")
    labels = np.load(work / "labels.npy")
    assert len(rows) == 3508 and images.shape == (3508, 480, 480, 3)
    assert hashlib.sha256(images).hexdigest() == PIXELS
    assert hashlib.sha256(labels).hexdigest() == LABELS
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == WEIGHTS
    w = coefficients(rows, labels)
    train = [i for i, r in enumerate(rows) if r["source_role"] == "train"]
    assert hashlib.sha256(w[train]).hexdigest() == COEFFICIENTS
    digest = hashlib.sha256()
    for seed in SEEDS:
        initialize(weights, seed)
        for pen in PENS:
            ix = indices(rows, pen, "train")
            for epoch in range(EPOCHS):
                ids = "\n".join(rows[i]["id"] for i in ix[order(len(ix), seed, epoch).numpy()])
                digest.update(hashlib.sha256(ids.encode()).hexdigest().encode())
    assert digest.hexdigest() == ORDERS
    print("Verified images, labels, training coefficients, initial models and batch orders.")
    return rows, images, labels, w


def lr_for(step, per_epoch):
    warm = per_epoch * 2
    if step < warm:
        return 0.001 * (0.05 + 0.95 * (step + 1) / warm)
    fraction = (step - warm) / (per_epoch * (EPOCHS - 2) - 1)
    return 0.001 * (0.01 + 0.99 * (1 + math.cos(math.pi * fraction)) / 2)


def forward(model, batch):
    x = batch.float().div_(255).permute(0, 3, 1, 2)
    x = model[0](x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(1, len(model)):
            x = model[i](x)
    return (x if model.training else x[1]).float()


def weighted_f1(y, pred):
    cm = np.bincount(y * 4 + pred, minlength=16).reshape(4, 4)
    n = cm.sum(1)
    f1 = 2 * cm.diagonal() / np.maximum(1, n + cm.sum(0))
    return float(f1 @ n / len(y))


@torch.inference_mode()
def infer(model, images, labels):
    model.eval()
    logits = torch.cat([forward(model, x.cuda()) for x in images.split(BATCH)])
    pred = logits.argmax(1).cpu().numpy()
    loss = F.cross_entropy(logits, labels).item()
    assert math.isfinite(loss)
    return pred, weighted_f1(labels.cpu().numpy(), pred), loss


def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def fit(model, arm, seed, pen, data, dest):
    rows, images, labels, w = data
    train, val = (indices(rows, pen, role) for role in ("train", "val"))
    x, y, weights = (torch.from_numpy(arr[train]).cuda() for arr in (images, labels, w))
    valid = (torch.from_numpy(images[val]).cuda(), torch.from_numpy(labels[val]).cuda())
    opt = torch.optim.AdamW([
        dict(params=[p for p in model.parameters() if p.ndim > 1], weight_decay=0.0005),
        dict(params=[p for p in model.parameters() if p.ndim == 1], weight_decay=0.),
    ], lr=0.001, betas=(0.9, 0.999), fused=True)
    best_key = None
    for epoch in range(EPOCHS):
        model.train()
        batches = order(len(x), seed, epoch).cuda().split(BATCH)
        assert len(batches[-1]) == (len(train) % BATCH or BATCH)
        for i, ix in enumerate(batches):
            xb, yb = x.index_select(0, ix), y.index_select(0, ix)
            wb = weights.index_select(0, ix)
            for group in opt.param_groups:
                group["lr"] = lr_for(epoch * len(batches) + i, len(batches))
            opt.zero_grad(set_to_none=True)
            out = forward(model, xb)
            if arm == "A":
                loss = F.cross_entropy(out, yb)
            else:
                loss = (F.cross_entropy(out, yb, reduction="none") * wb).mean()
            loss.backward()
            opt.step()
        _, f1, ce = infer(model, *valid)
        key = (f1, -ce, -(epoch + 1))
        if best_key is None or key > best_key:
            best_key, best = key, snapshot(model)
        print(seed, pen, arm, epoch + 1, "validation weighted F1", round(f1, 5), flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(best, dest / "best.pt")
    torch.save(snapshot(model), dest / "final.pt")
    return -best_key[2]


def configure():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def run(args):
    configure()
    data = check(args.work, args.weights)
    if args.check:
        return
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    output = args.work / "runs"
    output.mkdir(exist_ok=False)
    selected = {}
    for seed in SEEDS:
        for pen in PENS:
            for arm in ARMS:
                model = initialize(args.weights, seed).to(device="cuda", memory_format=torch.channels_last)
                dest = output / f"{seed}_{pen}_{arm}"
                epoch = fit(model, arm, seed, pen, data, dest)
                selected[seed, pen, arm] = dest, epoch
                del model

    # No opposite-pen evaluation until every source-validation choice is fixed.
    rows, images, labels, _ = data
    counts = []
    for (seed, pen, arm), (dest, epoch) in selected.items():
        model = initialize(args.weights, seed).to(device="cuda", memory_format=torch.channels_last)
        ix = indices(rows, pen, "test")
        test = (torch.from_numpy(images[ix]), torch.from_numpy(labels[ix]).cuda())
        predictions = []
        for state in STATES:
            model.load_state_dict(torch.load(dest / f"{state}.pt", map_location="cpu", weights_only=True))
            predictions.append(infer(model, *test)[0])
        counts.extend(group_counts(rows[ix[0]]["id"][:2], seed, arm, epoch,
                                   [rows[i] for i in ix], labels[ix], *predictions))
        del model, test
    path = output / "group_counts.csv"
    write_counts(path, counts)
    report(*evaluate(path), detail=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path, help="Where prepare.py wrote the arrays")
    cli.add_argument("weights", type=Path, help="Official yolo11m-cls.pt ImageNet weights")
    cli.add_argument("--check", action="store_true", help="Check inputs and schedule only, on CPU")
    run(cli.parse_args())
