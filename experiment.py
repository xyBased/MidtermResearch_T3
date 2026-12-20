import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REST, HOLD, MASK = 128, 129, 130
LENGTH, STRIDE, STEPS = 32, 16, 20
SEED = 2026
LEVELS = (4, 10, 16)
REGIONS = ("beijing", "hainan")
PITCH = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def parse_score(data):
    root = ET.fromstring(data)
    parts = root.findall("part")
    if len(parts) != 1:
        return None
    events = []
    pending_tie = False
    cursor = Fraction(0)
    divisions = 1
    for measure in parts[0].findall("measure"):
        divisions = int(measure.findtext("attributes/divisions", str(divisions)))
        for item in measure:
            if item.tag == "backup" or item.find("chord") is not None:
                return None
            if item.tag not in ("note", "forward"):
                continue
            duration = int(item.findtext("duration", "0"))
            if duration <= 0 or item.find("grace") is not None:
                continue
            start = round(cursor * 4)
            cursor += Fraction(duration, divisions)
            end = round(cursor * 4)
            pitch = item.find("pitch")
            if pitch is None or end <= start:
                continue
            midi = 12 * (int(pitch.findtext("octave")) + 1)
            midi += PITCH[pitch.findtext("step")] + int(float(pitch.findtext("alter", "0")))
            if not 0 <= midi < 128:
                return None
            ties = {tie.get("type") for tie in item.findall("tie")}
            if events and "stop" in ties and events[-1][1:] == (start, midi) and pending_tie:
                events[-1] = events[-1][0], end, midi
            else:
                events.append((start, end, midi))
            pending_tie = "start" in ties
    tokens = np.full(round(cursor * 4), REST, dtype=np.int16)
    for start, end, midi in events:
        tokens[start] = midi
        tokens[start + 1:end] = HOLD
    return tokens


def load_songs(data_dir):
    songs = []
    audit = {}
    for region in REGIONS:
        count = Counter()
        path = data_dir / f"ACFS-v261103-scores-{region}.zip"
        with ZipFile(path) as archive:
            names = sorted(n for n in archive.namelist() if n.endswith(".musicxml"))
            for name in names:
                count["files"] += 1
                try:
                    tokens = parse_score(archive.read(name))
                except (ET.ParseError, ValueError, ZeroDivisionError, KeyError):
                    count["invalid"] += 1
                    continue
                if tokens is None:
                    count["non_monophonic"] += 1
                    continue
                windows = [
                    (start, tokens[start:start + LENGTH])
                    for start in range(0, len(tokens) - LENGTH + 1, STRIDE)
                    if tokens[start] != HOLD and (tokens[start:start + LENGTH] < REST).sum() >= 4
                ]
                if not windows:
                    count["no_window"] += 1
                    continue
                notes = tokens[tokens < REST].astype(np.int16)
                signature = tuple(np.diff(notes))
                songs.append((region, Path(name).stem, signature, windows))
                count["usable"] += 1
        audit[region] = dict(count)
    return songs, audit


def split_songs(songs):
    rng = np.random.default_rng(SEED)
    unique = set()
    rows = defaultdict(list)
    for region in REGIONS:
        regional = [song for song in songs if song[0] == region]
        rng.shuffle(regional)
        n = len(regional)
        for i, (_, name, signature, windows) in enumerate(regional):
            if signature in unique:
                continue
            unique.add(signature)
            split = "test" if i < round(n * .15) else "valid" if i < round(n * .30) else "train"
            rows[split].extend((region, name, start, tokens) for start, tokens in windows)
    return rows


class Denoiser(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.token = nn.Embedding(MASK + 1, width)
        self.step = nn.Embedding(STEPS + 1, width)
        self.encoder = nn.GRU(2 * width, width, batch_first=True, bidirectional=True)
        self.predict = nn.Linear(2 * width, MASK)

    def forward(self, tokens, step):
        time = self.step(step)[:, None, :].expand(-1, tokens.shape[1], -1)
        hidden, _ = self.encoder(torch.cat((self.token(tokens), time), dim=-1))
        return self.predict(hidden)


def corrupt(clean, step, rng, trace=None):
    first = torch.randint(1, STEPS + 1, clean.shape, device=clean.device, generator=rng)
    if trace is not None:
        trace["first"] = first[trace["index"]].tolist()
    missing = first <= step[:, None]
    return clean.masked_fill(missing, MASK), missing


def loss_items(model, clean, step, rng):
    noisy, missing = corrupt(clean, step, rng)
    losses = F.cross_entropy(model(noisy, step).transpose(1, 2), clean, reduction="none")
    return (losses * missing).sum(), missing.sum()


def fit(model, train, valid, out, epochs, train_seed=SEED):
    rng = torch.Generator(device=train.device).manual_seed(train_seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    history, best = [], float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_n = 0., 0
        order = torch.randperm(len(train), device=train.device, generator=rng)
        for index in order.split(96):
            clean = train[index]
            step = torch.randint(1, STEPS + 1, (len(clean),), device=train.device, generator=rng)
            total, n = loss_items(model, clean, step, rng)
            optimizer.zero_grad(set_to_none=True)
            (total / n.clamp_min(1)).backward()
            optimizer.step()
            train_loss += float(total.detach())
            train_n += int(n)
        model.eval()
        valid_rng = torch.Generator(device=train.device).manual_seed(SEED + 1)
        valid_loss, valid_n = 0., 0
        with torch.no_grad():
            for clean in valid.split(96):
                step = torch.randint(1, STEPS + 1, (len(clean),), device=train.device, generator=valid_rng)
                total, n = loss_items(model, clean, step, valid_rng)
                valid_loss += float(total)
                valid_n += int(n)
        train_value, valid_value = train_loss / train_n, valid_loss / valid_n
        history.append([epoch, train_value, valid_value])
        print(f"epoch {epoch:02d}  train {train_value:.4f}  valid {valid_value:.4f}", flush=True)
        if valid_value < best:
            best = valid_value
            torch.save(model.state_dict(), out / "model.pt")
    model.load_state_dict(torch.load(out / "model.pt", map_location=train.device, weights_only=True))
    return history


def draw(logits, rng):
    probs = logits.flatten(0, 1).softmax(dim=-1)
    return torch.multinomial(probs, 1, generator=rng).reshape(logits.shape[:2])


@torch.no_grad()
def restore(model, noisy, step, rng, once=False, trace=None):
    x = noisy
    for t in range(step, 0, -1):
        time = torch.full((len(x),), t, dtype=torch.long, device=x.device)
        reveal = x == MASK
        if not once and t > 1:
            reveal &= torch.rand(x.shape, device=x.device, generator=rng) < 1 / t
        x = torch.where(reveal, draw(model(x, time), rng), x)
        if trace is not None:
            trace.append(x)
        if once:
            break
    return x


def contour_pairs(clean, mask, pred):
    notes = np.flatnonzero(clean < REST)
    use = mask[notes[:-1]] | mask[notes[1:]]
    a, b = notes[:-1][use], notes[1:][use]
    left, right = pred[..., a].astype(int), pred[..., b].astype(int)
    kept = (left < REST) & (right < REST)
    correct = kept & (np.sign(right - left) == np.sign(clean[b].astype(int) - clean[a].astype(int)))
    return a, b, kept, correct


def measure(clean, mask, pred):
    onset = (clean < REST) & mask
    a, _, _, correct = contour_pairs(clean, mask, pred)
    return np.array([
        ((pred == clean) & mask).sum(), mask.sum(),
        ((pred == clean) & onset).sum(), onset.sum(),
        correct.sum(), len(a)
    ], dtype=int)


def metrics(clean, mask, pred):
    return np.array([measure(y, m, x) for y, m, x in zip(clean, mask, pred)])


def summarize_sequences(sequences):
    intervals = []
    orphans, onsets = 0, 0
    for tokens in sequences:
        notes = tokens[tokens < REST].astype(int)
        intervals.extend(np.diff(notes).tolist())
        onsets += len(notes)
        active = False
        for token in tokens:
            if token == HOLD:
                orphans += not active
            else:
                active = token < REST
    intervals = np.array(intervals)
    return dict(
        windows=len(sequences), intervals=len(intervals), onsets=float(onsets / len(sequences)),
        up=int((intervals > 0).sum()), down=int((intervals < 0).sum()),
        flat=int((intervals == 0).sum()), large=int((abs(intervals) >= 7).sum()), orphans=int(orphans)
    )


def predict(model, train, noisy, step, rep, method, trace=None):
    rng = torch.Generator(device=noisy.device).manual_seed(40200 + rep)
    if method in ("unigram", "position"):
        period = 4 if method == "position" else 1
        samples = torch.empty_like(noisy)
        for i in range(period):
            freq = torch.bincount(train[:, i::period].flatten(), minlength=MASK).float()
            part = samples[:, i::period]
            part[:] = torch.multinomial(freq, part.numel(), True, generator=rng).reshape(part.shape)
        return torch.where(noisy == MASK, samples, noisy)

    if method not in ("diffusion", "one_pass"):
        raise ValueError(method)
    batches = []
    for i, batch in enumerate(noisy.split(128)):
        path = [] if trace is not None and i == trace["index"] // 128 else None
        batches.append(restore(model, batch, step, rng, once=method == "one_pass", trace=path))
        if path is not None:
            trace["reverse"] = [x[trace["index"] % 128].tolist() for x in [batch, *path]]
    return torch.cat(batches)


def trial(model, train, test, step, rep, methods, trace=None):
    rng = torch.Generator(device=test.device).manual_seed(30100 + rep)
    steps = torch.full((len(test),), step, device=test.device)
    noisy, mask = corrupt(test, steps, rng, trace)
    predictions = {}
    for method in methods:
        path = trace if method == "diffusion" else None
        predictions[method] = predict(model, train, noisy, step, rep, method, path).cpu().numpy()
    return mask.cpu().numpy(), predictions


def score_model(model, train, test, rows):
    clean = test.cpu().numpy()
    groups = np.array([row[0] for row in rows])
    results = []
    examples = {}
    for step in LEVELS:
        for rep in range(3):
            mask, predictions = trial(model, train, test, step, rep, ("unigram", "one_pass", "diffusion"))
            if rep == 0:
                examples[step] = (mask, predictions["diffusion"])
            methods = {name: metrics(clean, mask, pred) for name, pred in predictions.items()}
            for region in ("all", *REGIONS):
                selected = (groups == region) if region != "all" else slice(None)
                results.append(dict(step=step, repeat=rep, region=region,
                                    counts={name: value[selected].sum(axis=0).tolist() for name, value in methods.items()}))
    return results, examples


def evaluate(model, train, test, rows):
    results, examples = score_model(model, train, test, rows)
    device = test.device
    clean = test.cpu().numpy()
    rng = torch.Generator(device=device).manual_seed(50301)
    full = torch.full((256, LENGTH), MASK, device=device, dtype=torch.long)
    generated = torch.cat([restore(model, batch, STEPS, rng) for batch in full.split(128)]).cpu().numpy()
    generation = dict(real=summarize_sequences(clean), generated=summarize_sequences(generated))
    train_keys = {tuple(row.tolist()) for row in train.cpu().numpy()}
    gen_keys = [tuple(row.tolist()) for row in generated]
    generation["train_exact"] = sum(row in train_keys for row in gen_keys)
    generation["unique"] = len(set(gen_keys))
    examples_out = []
    losses = []
    mask_50, pred_50 = examples[10]
    for idx, (ref, miss, pred) in enumerate(zip(clean, mask_50, pred_50)):
        counts = measure(ref, miss, pred)
        if counts[5] >= 5:
            losses.append((counts[4] / counts[5], idx))
    for region, quantile in zip(REGIONS, (.75, .25)):
        regional = sorted((score, idx) for score, idx in losses if rows[idx][0] == region)
        idx = regional[round((len(regional) - 1) * quantile)][1]
        _, name, start, ref = rows[idx]
        examples_out.append(dict(
            region=region, name=name, offset=start, ref=ref.tolist(),
            variants={str(step): dict(mask=mask[idx].tolist(), pred=pred[idx].tolist(),
                                      counts=measure(ref, mask[idx], pred[idx]).tolist())
                      for step, (mask, pred) in examples.items()}
        ))
    candidates = [(i, summarize_sequences([row])) for i, row in enumerate(generated)]
    typical = min((abs(s["onsets"] - generation["generated"]["onsets"]), i)
                  for i, s in candidates if 0 < s["up"] and 0 < s["down"] and s["orphans"] == 0)[1]
    unusual = max((s["orphans"], s["flat"], i) for i, s in candidates)[2]
    return results, generation, examples_out, generated, [typical, unusual]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("source-cache"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    songs, audit = load_songs(args.data)
    rows = split_songs(songs)
    splits = {
        region: {split: dict(songs=len({r[1] for r in subset if r[0] == region}),
                            windows=sum(r[0] == region for r in subset))
                 for split, subset in rows.items()}
        for region in REGIONS
    }
    print(json.dumps(dict(audit=audit, splits=splits)), flush=True)
    tensors = {
        split: torch.tensor(np.stack([row[3] for row in subset]), dtype=torch.long, device=device)
        for split, subset in rows.items()
    }
    model = Denoiser().to(device)
    history = fit(model, tensors["train"], tensors["valid"], args.out, args.epochs)
    scores, generation, examples, generated, selected = evaluate(
        model, tensors["train"], tensors["test"], rows["test"]
    )
    summary = dict(audit=audit, splits=splits, history=history, scores=scores,
                   generation=generation, examples=examples, selected=selected, torch=torch.__version__,
                   numpy=np.__version__, device=str(device), params=sum(x.numel() for x in model.parameters()))
    (args.out / "experiment.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(args.out / "sequences.npz", generated=generated)
    with (args.out / "split.tsv").open("w", encoding="utf-8") as file:
        file.write("split\tregion\tpiece\twindow_start\n")
        for split, subset in rows.items():
            for region, piece, start, _ in subset:
                file.write(f"{split}\t{region}\t{piece}\t{start}\n")
    print("Evaluation complete.", flush=True)


if __name__ == "__main__":
    main()

