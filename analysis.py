import argparse
import csv
import json
from pathlib import Path

import numpy as np

from paired import collect, matched_tables, rhythm, song_average

LEVELS = (4, 10, 16)
METHODS = ("diffusion", "one_pass", "unigram", "position")
FIELDS = ("affected", "two_hidden", "retained", "correct", "inserted", "correct_two_hidden")
N_BOOT = 5000
BOOT_SEED = 61027


def read_table(path, delimiter=","):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def save_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ratio(num, den):
    return round(100 * int(num) / int(den), 5) if den else ""


def score_table(scores):
    table = []
    for step in LEVELS:
        for repeat in (0, 1, 2, "pooled"):
            rows = [r for r in scores if r["step"] == step
                    and (repeat == "pooled" or repeat == r["repeat"])]
            denominators = None
            for method in METHODS[:3]:
                a = np.sum([r["counts"][method] for r in rows if r["region"] == "all"], axis=0)
                regional = np.sum([r["counts"][method] for r in rows if r["region"] != "all"], axis=0)
                if not np.array_equal(a, regional):
                    raise ValueError(f"Inconsistent regional counts for {method}")
                if denominators is not None and not np.array_equal(a[1::2], denominators):
                    raise ValueError("Inconsistent denominators")
                denominators = a[1::2]
                table.append(dict(mask_pct=5 * step, repeat=repeat, method=method,
                                  correct_tokens=a[0], masked=a[1], correct_pitches=a[2],
                                  hidden_onsets=a[3], correct=a[4], affected=a[5],
                                  token_pct=ratio(*a[:2]), pitch_pct=ratio(*a[2:4]),
                                  contour_pct=ratio(*a[4:])))
    return table


def subsets(rows, overlaps):
    exact = np.zeros(len(rows), dtype=bool)
    shifted = exact.copy()
    for item in overlaps:
        i = int(item["test_index"])
        shifted[i] = True
        exact[i] = int(item["shift"]) == 0
    songs = [(r["region"], r["piece"]) for r in rows]
    seen = {songs[i] for i in np.flatnonzero(exact)}
    return {"all": np.ones(len(rows), dtype=bool), "no_exact": ~exact, "no_shift": ~shifted,
            "no_exact_song": np.array([s not in seen for s in songs])}


def song_weights(rows):
    songs, group = np.unique([(r["region"], r["piece"]) for r in rows], axis=0, return_inverse=True)
    group = group.ravel()
    rng = np.random.default_rng(BOOT_SEED)
    weights = np.zeros((N_BOOT, len(songs)), dtype=np.int64)
    for region in np.unique(songs[:, 0]):
        idx = np.flatnonzero(songs[:, 0] == region)
        weights[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), N_BOOT)
    return group, weights


def differences(values, group, weights):
    totals = np.zeros((weights.shape[1], values.shape[1]), dtype=np.int64)
    np.add.at(totals, group, values)
    n, first, *others = totals.sum(axis=0)
    size, score, *controls = (weights @ totals).T
    for other, control in zip(others, controls):
        low, high = np.percentile(100 * (score - control) / size, [2.5, 97.5])
        yield dict(delta_pp=ratio(first - other, n), low_pp=round(low, 5), high_pp=round(high, 5))


def comparisons(rows, counts, shared):
    group, weights = song_weights(rows)
    paired, common, songs, timing = [], [], [], []
    if shared.shape != counts.shape[:3] + (3,):
        raise ValueError("Unexpected shape for shared pairs")
    for step, values, pairs in zip(LEVELS, counts, shared):
        windows = values.sum(axis=0)
        totals = np.zeros((weights.shape[1], len(METHODS), len(FIELDS)), dtype=np.int64)
        np.add.at(totals, group, windows)
        songs.extend(song_average(totals, weights, step * 5, METHODS))
        timing.extend(rhythm(totals, weights, step * 5, METHODS))
        scores = np.column_stack((windows[:, 0, 0], windows[:, :, 3]))
        for method, diff in zip(METHODS[1:], differences(scores, group, weights), strict=True):
            paired.append(dict(mask_pct=step * 5, comparison="diffusion-" + method, **diff))

        for j, method in enumerate(("diffusion", "position"), 1):
            pred = values[:, :, METHODS.index(method)]
            if (np.any(pairs[..., 0] > pred[..., 2]) or np.any(pairs[..., j] > pairs[..., 0])
                    or np.any(pairs[..., j] > pred[..., 3])):
                raise ValueError("Invalid shared counts")
        affected, two, kept, correct, _, right_two = windows[:, 0].sum(axis=0)
        other = windows[:, METHODS.index("position")].sum(axis=0)
        fixed = (2 * (correct - right_two) / (affected - two) + right_two / two) / 3
        n, a, b = pairs.sum(axis=(0, 1))
        diff, = differences(pairs.sum(axis=0), group, weights)
        common.append(dict(mask_pct=step * 5, affected=affected, diffusion_kept=kept, position_kept=other[2],
                           common=n, diffusion_correct=a, position_correct=b,
                           diffusion_pct=ratio(a, n), position_pct=ratio(b, n), **diff,
                           diffusion_only=correct-a, position_only=other[3]-b, fixed_pct=round(100 * fixed, 5)))
    return {"paired.csv": paired, "common.csv": common,
            "song_average.csv": songs, "rhythm.csv": timing}


def distances(tokens):
    pitches = tokens[tokens < 128].astype(int)
    return np.abs(np.diff(pitches))


def interval_row(method, group, total, small, large):
    return dict(method=method, group=group, intervals=total, two_three=small, large=large,
                two_three_pct=ratio(small, total), large_pct=ratio(large, total))


def source_intervals(root, histogram):
    with np.load(root / "sequences.npz", allow_pickle=False) as data:
        generated = np.concatenate([distances(x) for x in data["generated"]])
    rows = []
    for name, h in (("real", histogram), ("generated", np.bincount(generated, minlength=128))):
        rows.append(interval_row(name, "all", h.sum(), h[2:4].sum(), h[7:].sum()))
    return rows


def step_counts(tokens, steps):
    d = distances(tokens)
    same = np.diff(steps[tokens < 128].astype(int)) == 0
    small = np.isin(d, [2, 3])
    large = d >= 7
    return [len(d), small.sum(), large.sum(), same.sum(), (small & same).sum(), (large & same).sum()]


def sampling_tables(checks):
    rows, totals = [], []
    with np.load(checks / "generation.npz", allow_pickle=False) as data:
        seeds, steps = data["seeds"], data["steps"]
        if steps.shape != (len(seeds) * 256, 32) or steps.min() < 1 or steps.max() > 20:
            raise ValueError("Invalid sampling schedule")
        for name in ("parallel", "serial"):
            x = data[name]
            if x.shape != steps.shape or np.any(x >= 130):
                raise ValueError("Invalid generated sequence")
            counts = np.array([step_counts(v, t) for v, t in zip(x, steps)])
            totals.append(counts.reshape(len(seeds), 256, 6).sum(axis=1))
            all_pairs, same = counts.sum(axis=0).reshape(2, 3)
            for group, v in (("all", all_pairs), ("same", same), ("different", all_pairs-same)):
                rows.append(interval_row(name, group, *v))

        matched = collect(data)
    first, second = totals
    rng = np.random.default_rng(61028)
    n = len(seeds)
    weights = rng.multinomial(n, np.full(n, 1 / n), N_BOOT)
    x, y = weights @ first, weights @ second
    low, high = np.percentile(100 * (x[:, 2] / x[:, 0] - y[:, 2] / y[:, 0]), [2.5, 97.5])
    pairs = []
    for seed, a, b in [*zip(seeds, first, second), ("pooled", first.sum(axis=0), second.sum(axis=0))]:
        pairs.append(dict(seed=seed, parallel_intervals=a[0], parallel_large=a[2],
                          serial_intervals=b[0], serial_large=b[2],
                          delta_pp=round(100 * (a[2] / a[0] - b[2] / b[0]), 5),
                          low_pp=round(low, 5) if seed == "pooled" else "",
                          high_pp=round(high, 5) if seed == "pooled" else ""))
    return {"sampling.csv": rows, "seeds.csv": pairs, **matched_tables(matched, seeds, weights)}


def summarize(root, checks):
    study = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    rows = [r for r in read_table(root / "split.tsv", "\t") if r["split"] == "test"]
    keep = subsets(rows, read_table(checks / "overlap.csv"))
    with np.load(checks / "counts.npz", allow_pickle=False) as data:
        counts = data["counts"].astype(np.int64)
        if tuple(data["steps"]) != LEVELS or tuple(data["methods"]) != METHODS or tuple(data["fields"]) != FIELDS:
            raise ValueError("Unexpected columns in counts.npz")
    if counts.shape != (len(LEVELS), 3, len(rows), len(METHODS), len(FIELDS)):
        raise ValueError("counts.npz and split.tsv do not match")
    if np.any(counts[..., :2] != counts[..., :1, :2]):
        raise ValueError("Methods use different masked pairs")
    table = []
    for step, values in zip(LEVELS, counts):
        for name, select in keep.items():
            for method, vector in zip(METHODS, values[:, select].sum(axis=(0, 1))):
                n, two, both, right, extra, right_two = vector
                table.append(dict(mask_pct=step * 5, subset=name, windows=select.sum(), method=method,
                                  **dict(zip(FIELDS, vector)), retention_pct=ratio(both, n),
                                  conditional_pct=ratio(right, both), contour_pct=ratio(right, n),
                                  adjacent_pct=ratio(right - extra, n),
                                  one_hidden_pct=ratio(right - right_two, n - two),
                                  two_hidden_pct=ratio(right_two, two)))
    with np.load(checks / "onsets.npz", allow_pickle=False) as data:
        reconstruction = comparisons(rows, counts, data["shared"].astype(np.int64))
        intervals = source_intervals(root, data["distances"])
    tables = {"original.csv": score_table(study["scores"]), "summary.csv": table,
              "distances.csv": intervals, **reconstruction}
    if (checks / "generation.npz").exists():
        tables.update(sampling_tables(checks))
    return tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks", type=Path, default=Path("results/checks"))
    parser.add_argument("--out", type=Path, default=Path("runs/tables"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, records in summarize(Path("results"), args.checks).items():
        save_table(args.out / filename, records)
        if (args.checks / filename).exists():
            if read_table(args.checks / filename) != read_table(args.out / filename):
                raise ValueError(f"{filename} differs from the archived table")
        print(filename, len(records))


if __name__ == "__main__":
    main()
