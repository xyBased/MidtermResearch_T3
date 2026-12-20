import numpy as np


def song_average(totals, weights, mask, methods):
    n = totals[:, :, 0]
    hits = totals[:, :, 3]
    if np.any(n == 0) or np.any(n != n[:, :1]) or np.any(hits > n):
        raise ValueError("Invalid song denominators")
    rates = 100 * hits / n
    pooled = 100 * hits.sum(0) / n.sum(0)
    for j, name in enumerate(methods[1:], 1):
        diff = rates[:, 0] - rates[:, j]
        lo, hi = np.percentile(weights @ diff / len(n), [2.5, 97.5])
        yield dict(mask_pct=mask, control=name, songs=len(n), min_pairs=n[:, 0].min(),
                   max_pairs=n[:, 0].max(), pooled_delta_pp=round(pooled[0]-pooled[j], 5),
                   diffusion_pct=round(rates[:, 0].mean(), 5), control_pct=round(rates[:, j].mean(), 5),
                   song_delta_pp=round(diff.mean(), 5), low_pp=round(lo, 5), high_pp=round(hi, 5),
                   wins=(diff > 0).sum(), ties=(diff == 0).sum(), losses=(diff < 0).sum())


def rhythm(totals, weights, mask, methods):
    affected, _, retained, correct, inserted, _ = totals.sum(axis=0).T
    rates = 100 * inserted / correct
    samples = 100 * (weights @ totals[:, :, 4]) / (weights @ totals[:, :, 3])
    bounds = np.percentile(samples, [2.5, 97.5], axis=0)
    differences = np.percentile(samples[:, :1] - samples, [2.5, 97.5], axis=0)
    for i, method in enumerate(methods):
        yield dict(mask_pct=mask, method=method, affected=affected[i], retained=retained[i],
                   correct=correct[i], inserted=inserted[i],
                   onset_keep_pct=round(100 * retained[i] / affected[i], 5),
                   cut_pct=round(rates[i], 5), cut_lo=round(bounds[0, i], 5),
                   cut_hi=round(bounds[1, i], 5),
                   delta_pp=round(rates[0] - rates[i], 5) if i else "",
                   low_pp=round(differences[0, i], 5) if i else "",
                   high_pp=round(differences[1, i], 5) if i else "")


GROUPS = ("all", "same", "different")


def intervals(x):
    idx = np.flatnonzero(x < 128)
    return {(i, j): abs(int(x[j]) - int(x[i])) for i, j in zip(idx[:-1], idx[1:])}


def collect(data):
    a, b, t = (data[k] for k in ("parallel", "serial", "steps"))
    rows = []
    for k, (x, y, step) in enumerate(zip(a, b, t)):
        p, q = intervals(x), intervals(y)
        for i, j in sorted(p.keys() & q.keys()):
            rows.append((k // 256, k, i, j, step[i] == step[j], p[i, j], q[i, j]))
    return np.asarray(rows, dtype=np.int64)


def matched_tables(r, seeds, weights):
    n = len(seeds)
    results, details = [], []
    for cut in [7, 5, 9, 12]:
        for label, s in zip(GROUPS, (r, r[r[:, 4] == 1], r[r[:, 4] == 0])):
            p, q = s[:, 5] >= cut, s[:, 6] >= cut
            counts = np.zeros((n, 5), dtype=np.int64)
            np.add.at(counts, s[:, 0], np.column_stack((np.ones_like(p), p & q,
                                                        p & ~q, ~p & q, ~p & ~q)))
            total, both, left, right, neither = counts.sum(0)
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
            for seed, (size, shared, parallel, serial, other) in zip(seeds, counts):
                details.append(dict(threshold=cut, group=label, seed=seed, pairs=size,
                                    both=shared, parallel_only=parallel, serial_only=serial, neither=other))
    return {"matched.csv": results, "matched_by_seed.csv": details}
