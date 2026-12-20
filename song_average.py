"""测试曲目等权的敏感性分析。沿用 analysis.py 的分卷配对重抽样。"""
import argparse
from pathlib import Path
import numpy as np
from analysis import FIELDS, LEVELS, METHODS, read_table, save_table, song_weights

ROOT = Path(__file__).resolve().parent


def compare(c, groups, weights, mask):
    # 先合并同一曲目的所有片段及三次重复，再求比率，避免短窗口放大。
    sums = np.zeros((weights.shape[1], len(METHODS), 2), dtype=np.int64)
    np.add.at(sums, groups, c.sum(axis=0)[:, :, [FIELDS.index("affected"), FIELDS.index("correct")]])
    n, hits = sums.transpose(2, 0, 1)
    if np.any(n == 0) or np.any(n != n[:, :1]) or np.any(hits > n):
        raise ValueError("Invalid song denominators")
    rates = 100 * hits / n
    pooled = 100 * hits.sum(0) / n.sum(0)
    for j, name in enumerate(METHODS[1:], 1):
        diff = rates[:, 0] - rates[:, j]
        lo, hi = np.percentile(weights @ diff / len(n), [2.5, 97.5])
        yield dict(mask_pct=mask, control=name, songs=len(n), min_pairs=n[:, 0].min(),
                   max_pairs=n[:, 0].max(), pooled_delta_pp=round(pooled[0]-pooled[j], 5),
                   diffusion_pct=round(rates[:, 0].mean(), 5), control_pct=round(rates[:, j].mean(), 5),
                   song_delta_pp=round(diff.mean(), 5), low_pp=round(lo, 5), high_pp=round(hi, 5),
                   wins=(diff > 0).sum(), ties=(diff == 0).sum(), losses=(diff < 0).sum())


def run():
    rows = [r for r in read_table(ROOT / "results/split.tsv", "\t") if r["split"] == "test"]
    group, weights = song_weights(rows)
    with np.load(ROOT / "results/checks/counts.npz", allow_pickle=False) as d:
        if (tuple(d["steps"]), tuple(d["methods"]), tuple(d["fields"])) != (LEVELS, METHODS, FIELDS):
            raise ValueError("Incompatible counts")
        counts = d["counts"].astype(np.int64)
    if counts.shape != (3, 3, len(rows), len(METHODS), len(FIELDS)):
        raise ValueError("Incompatible test set")
    return [r for t, c in zip(LEVELS, counts) for r in compare(c, group, weights, 5*t)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/song_average")
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    path = out / "song_average.csv"
    save_table(path, run())
    ref = ROOT / "supplement_song/song_average.csv"
    if ref.exists() and read_table(path) != read_table(ref):
        raise ValueError("Archive mismatch")
    print(path.read_text(encoding="utf8"))
