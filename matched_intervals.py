"""比较两版中起奏格完全相同且仍相邻的音对。只读项目存档。"""
import argparse
from pathlib import Path
import numpy as np
from analysis import read_table, save_table
from examples import make_audio, make_score

ROOT = Path(__file__).resolve().parent
GROUPS = ("all", "same", "different")


def intervals(x):
    idx = np.flatnonzero(x < 128)
    return {(i, j): abs(int(x[j]) - int(x[i])) for i, j in zip(idx[:-1], idx[1:])}


def collect(data):
    a, b, t, seeds = (data[k] for k in ("parallel", "serial", "steps", "seeds"))
    if a.shape != b.shape or a.shape != t.shape or a.shape != (256 * len(seeds), 32):
        raise ValueError("Expected 256 paired excerpts per seed")
    if np.any(a > 129) or np.any(b > 129) or t.min() < 1 or t.max() > 20:
        raise ValueError("Token or step outside the recorded range")
    rows = []
    for k, (x, y, step) in enumerate(zip(a, b, t)):
        p, q = intervals(x), intervals(y)
        for i, j in sorted(p.keys() & q.keys()):
            rows.append((k // 256, k, i, j, step[i] == step[j], p[i, j], q[i, j]))
    return np.asarray(rows, dtype=np.int64)


def summarize(r, seeds):
    n = len(seeds)
    weights = np.random.default_rng(61028).multinomial(n, np.full(n, 1/n), 5000)
    results, details = [], []
    for cut in [7, 5, 9, 12]:
        for label, s in zip(GROUPS, (r, r[r[:, 4] == 1], r[r[:, 4] == 0])):
            p, q = s[:, 5] >= cut, s[:, 6] >= cut
            counts = np.zeros((n, 5), dtype=np.int64)
            np.add.at(counts, s[:, 0], np.column_stack((np.ones_like(p), p & q,
                                                        p & ~q, ~p & q, ~p & ~q)))
            total, both, left, right, neither = counts.sum(0)
            if total != len(s):
                raise ValueError("Inconsistent paired classification")
            draws = weights @ counts
            if np.any(draws[:, 0] == 0):
                raise ValueError("No matched pairs in a resample")
            lo, hi = np.percentile(100*(draws[:, 2]-draws[:, 3])/draws[:, 0], [2.5, 97.5])
            results.append(dict(threshold=cut, group=label, pairs=total, both=both,
                                parallel_only=left, serial_only=right, neither=neither,
                                parallel_pct=round(100*(both+left)/total, 5),
                                serial_pct=round(100*(both+right)/total, 5),
                                delta_pp=round(100*(left-right)/total, 5),
                                low_pp=round(lo, 5), high_pp=round(hi, 5),
                                positive_groups=int((counts[:, 2] > counts[:, 3]).sum())))
            for seed, (m, d, l, h, z) in zip(seeds, counts):
                details.append(dict(threshold=cut, group=label, seed=seed, pairs=m,
                                    both=d, parallel_only=l, serial_only=h, neither=z))
    return results, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "matched")
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    with np.load(ROOT / "results/checks/generation.npz", allow_pickle=False) as data:
        r = collect(data)
        results, details = summarize(r, data["seeds"])
        if tuple(data["seeds"]) != tuple(range(50301, 50317)):
            raise ValueError("Check seed order")
        # 首个同一步、仅逐格版大跳且全段仅改一个符号的反例。
        candidates = [int(k) for _, k, i, j, same, p, q in r if same and p < 7 <= q
                      and np.count_nonzero(data["parallel"][k] != data["serial"][k]) == 1]
        k = min(candidates)
        print("Counterexample (zero based):", k)
        for method in ("parallel", "serial"):
            tokens = data[method][k].astype(int).tolist()
            make_score(tokens, out / f"example_{method}.musicxml")
            make_audio(tokens, out / f"example_{method}.wav")
    for name, table in [("matched.csv", results), ("by_seed.csv", details)]:
        save_table(out / name, table)
        ref = ROOT / "supplement_matched" / name
        if ref.exists() and read_table(ref) != read_table(out/name):
            raise ValueError(f"Archive mismatch: {name}")
    print(*results[:3], sep="\n")


if __name__ == "__main__":
    main()
