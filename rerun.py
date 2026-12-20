import argparse
import csv
import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import experiment as ex
from analysis import FIELDS, LEVELS, METHODS, distances, sampling_tables, save_table, score_table, summarize

ARCHIVES = {
    "beijing": "01636693fe96c3497565ff3bd2170ba516bad4d9f20e21f6985d69b5ffd2a94a",
    "hainan": "37197c3746297c0bd2c75bf28da20a1d9a85f7b81c2974f053879f0f44639da3",
}
ROOT = Path("results")
TRAIN_SEEDS = (1101, 1102, 1103)
SAMPLE_SEEDS = tuple(range(50301, 50317))


def load_checked(data):
    study = json.loads((ROOT / "experiment.json").read_text(encoding="utf-8"))
    for region, digest in ARCHIVES.items():
        path = data / f"ACFS-v261103-scores-{region}.zip"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Different input ZIP: {path}")
    songs, audit = ex.load_songs(data)
    rows = ex.split_songs(songs)
    with (ROOT / "split.tsv").open(encoding="utf-8") as f:
        expected = list(csv.reader(f, delimiter="\t"))[1:]
    got = [[key, r, p, str(start)] for key, group in rows.items() for r, p, start, _ in group]
    if got != expected or audit != study["audit"]:
        raise ValueError("Published sample split could not be reproduced")
    samples = {k: torch.tensor(np.stack([r[3] for r in group]), dtype=torch.long)
               for k, group in rows.items()}
    if ex.summarize_sequences(samples["test"].numpy()) != study["generation"]["real"]:
        raise ValueError("Test notes differ from published totals")
    train_keys = set(map(tuple, samples["train"].numpy()))
    with np.load(ROOT / "sequences.npz", allow_pickle=False) as sequences:
        exact = sum(tuple(x) in train_keys for x in sequences["generated"])
    if exact != study["generation"]["train_exact"]:
        raise ValueError("Generated/training matches differ")
    return rows, samples, study


def relative(tokens):
    x = np.asarray(tokens, dtype=int).copy()
    notes = x < ex.REST
    x[notes] -= x[notes][0]
    return tuple(x)


def overlap(train, test):
    lookup = defaultdict(list)
    for item in train:
        lookup[relative(item[3])].append(item)
    matches = []
    for i, (region, piece, start, x) in enumerate(test):
        candidates = lookup.get(relative(x), [])
        if candidates:
            r, p, offset, y = min(candidates, key=lambda item: not np.array_equal(x, item[3]))
            shift = int((x - y)[x < ex.REST][0])
            matches.append(dict(test_index=i, region=region, piece=piece, start=start,
                                train_region=r, train_piece=p, train_start=offset,
                                shift=shift, matches=len(candidates)))
    return matches


def pair_counts(clean, mask, predictions):
    a, b, kept, correct = ex.contour_pairs(clean, mask, predictions)
    both = mask[a] & mask[b]
    onsets = np.cumsum(predictions < ex.REST, axis=1)
    extra = onsets[:, b] - onsets[:, a] > 1
    counts = [[len(a), both.sum(), k.sum(), c.sum(), (c & e).sum(), (c & both).sum()]
              for k, c, e in zip(kept, correct, extra)]
    i, j = METHODS.index("diffusion"), METHODS.index("position")
    common = kept[i] & kept[j]
    return counts, [common.sum(), correct[i, common].sum(), correct[j, common].sum()]


def evaluate(model, train, test, trace):
    counts = np.empty((len(LEVELS), 3, len(test), len(METHODS), len(FIELDS)), dtype=np.uint8)
    shared = np.empty((len(LEVELS), 3, len(test), 3), dtype=np.uint8)
    for k, step in enumerate(LEVELS):
        for rep in range(3):
            record = trace if step == 10 and rep == 0 else None
            mask, predictions = ex.trial(model, train, test, step, rep, METHODS, record)
            pred = np.stack(list(predictions.values()), axis=1)
            if np.any(pred >= ex.MASK) or np.any((pred != test.numpy()[:, None]) & ~mask[:, None]):
                raise ValueError("Reverse process changed visible symbols or left a mask")
            for i, (y, m, x) in enumerate(zip(test.numpy(), mask, pred)):
                counts[k, rep, i], shared[k, rep, i] = pair_counts(y, m, x)
            print(f"CPU {step * 5}% repeat {rep + 1}/3", flush=True)
    return counts, shared


def reconstruct(data, model, out):
    rows, samples, study = load_checked(data)
    save_table(out / "overlap.csv", overlap(rows["train"], rows["test"]))
    test = samples["test"]
    trace = next(e for e in study["examples"] if e["region"] == "hainan")
    trace = {k: trace[k] for k in ("name", "region", "offset", "ref")}
    idx = next(i for i, (r, p, offset, _) in enumerate(rows["test"])
               if (r, p, offset) == (trace["region"], trace["name"], trace["offset"]))
    if test[idx].tolist() != trace["ref"]:
        raise ValueError("Test example differs from the original score")
    trace["index"] = idx
    counts, shared = evaluate(model, samples["train"], test, trace)
    del trace["index"]
    intervals = [distances(x) for x in test.numpy()]
    np.savez_compressed(out / "onsets.npz", shared=shared,
                        distances=np.bincount(np.concatenate(intervals), minlength=128))
    np.savez_compressed(out / "counts.npz", counts=counts, steps=LEVELS, methods=METHODS, fields=FIELDS)
    info = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                device="cpu", architecture=platform.machine(), threads=torch.get_num_threads(),
                model_sha256=hashlib.sha256((ROOT / "model.pt").read_bytes()).hexdigest())
    for name, content in [("trace", trace), ("environment", info)]:
        (out / (name + ".json")).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    for filename, table in summarize(ROOT, out).items():
        save_table(out / filename, table)


def refit(data, out):
    rows, samples, _ = load_checked(data)
    results = []
    for seed in TRAIN_SEEDS:
        folder = out / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        model = ex.Denoiser()
        history = ex.fit(model, samples["train"], samples["valid"], folder, 20, train_seed=seed)
        scores, _ = ex.score_model(model, samples["train"], samples["test"], rows["test"])
        record = dict(seed=seed, history=history, scores=scores, device="cpu", torch=torch.__version__)
        (folder / "experiment.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        results.extend(training_rows(record))
        save_table(out / "stability.csv", results)
        print("Completed seed", seed, flush=True)


def training_rows(record):
    best = min(record["history"], key=lambda r: r[2])
    return [dict(seed=record["seed"], best_epoch=best[0], validation_loss=round(best[2], 6), **row)
            for row in score_table(record["scores"]) if row["repeat"] == "pooled"]


@torch.no_grad()
def generate(model, rng, order, batch=128):
    x = torch.full((batch, ex.LENGTH), ex.MASK, dtype=torch.long)
    y = x.clone()
    steps = torch.zeros_like(x)
    for t in range(ex.STEPS, 0, -1):
        time = torch.full((batch,), t, dtype=torch.long)
        reveal = x == ex.MASK
        if t > 1:
            reveal &= torch.rand(x.shape, generator=rng) < 1 / t
        steps[reveal] = t

        state = rng.get_state()
        x = torch.where(reveal, ex.draw(model(x, time), rng), x)
        priority = torch.rand(y.shape, generator=order).masked_fill(~reveal, 2)
        rank = priority.argsort(dim=1).argsort(dim=1)
        for j in range(int(reveal.sum(dim=1).max())):
            rng.set_state(state)
            update = reveal & (rank == j)
            y = torch.where(update, ex.draw(model(y, time), rng), y)
    return x.numpy(), y.numpy(), steps.numpy()


def compare_order(model, out):
    batches = []
    for seed in SAMPLE_SEEDS:
        rng = torch.Generator().manual_seed(seed)
        order = torch.Generator().manual_seed(seed + 10000)
        batches.extend(generate(model, rng, order) for _ in range(2))
        print("seed", seed, flush=True)
    parallel, serial, steps = (np.concatenate(items).astype(np.uint8) for items in zip(*batches))
    np.savez_compressed(out / "generation.npz", parallel=parallel, serial=serial, steps=steps, seeds=SAMPLE_SEEDS)
    for name, rows in sampling_tables(out).items():
        save_table(out / name, rows)


def load_model(path):
    model = ex.Denoiser()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("reconstruct", "refit", "generate"), nargs="?", default="reconstruct")
    parser.add_argument("--data", type=Path, default=Path("source-cache"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = args.out or Path("runs/refits" if args.task == "refit" else "runs/checks")
    out.mkdir(parents=True, exist_ok=True)
    if args.task == "refit":
        refit(args.data, out)
    elif args.task == "generate":
        compare_order(load_model(ROOT / "model.pt"), out)
    else:
        reconstruct(args.data, load_model(ROOT / "model.pt"), out)


if __name__ == "__main__":
    main()
