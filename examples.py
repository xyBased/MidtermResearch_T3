import argparse
import json
import wave
from importlib.resources import files
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

REST, HOLD = 128, 129
KEYS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
TYPES = {1: ("16th", False), 2: ("eighth", False), 3: ("eighth", True),
         4: ("quarter", False), 6: ("quarter", True), 8: ("half", False),
         12: ("half", True), 16: ("whole", False)}
METHODS = {"diffusion": "逐步去噪", "one_pass": "单步填充", "unigram": "随机填充"}
COLORS = {"diffusion": "#12655f", "one_pass": "#577393", "unigram": "#897365"}


def events(tokens):
    cursor = 0
    while cursor < len(tokens):
        first = cursor
        token = tokens[cursor]
        cursor += 1
        if token < REST:
            while cursor < len(tokens) and tokens[cursor] == HOLD:
                cursor += 1
            yield first, cursor, int(token)
        else:
            while cursor < len(tokens) and tokens[cursor] >= REST:
                cursor += 1
            yield first, cursor, None


def element(parent, tag, value=None, **attributes):
    node = ET.SubElement(parent, tag, attributes)
    if value is not None:
        node.text = str(value)
    return node


def make_score(tokens, file):
    root = ET.Element("score-partwise", version="4.0")
    elements = element(root, "part-list")
    element(element(elements, "score-part", id="P1"), "part-name", "Melody")
    part = element(root, "part", id="P1")
    measures = [element(part, "measure", number=str(i)) for i in (1, 2)]
    attributes = element(measures[0], "attributes")
    element(attributes, "divisions", 4)
    time = element(attributes, "time")
    element(time, "beats", 4)
    element(time, "beat-type", 4)
    clef = element(attributes, "clef")
    element(clef, "sign", "G")
    element(clef, "line", 2)
    element(measures[0], "sound", tempo="96")
    for start, end, midi in events(tokens):
        position = start
        while position < end:
            measure = measures[position // 16]
            room = min(end - position, 16 - position % 16)
            duration = max(n for n in TYPES if n <= room)
            if position % 4:
                aligned = min(room, 4 - position % 4)
                duration = max(n for n in TYPES if n <= aligned)
            note = element(measure, "note")
            if midi is None:
                element(note, "rest")
            else:
                key = KEYS[midi % 12]
                pitch = element(note, "pitch")
                element(pitch, "step", key[0])
                if len(key) == 2:
                    element(pitch, "alter", 1)
                element(pitch, "octave", midi // 12 - 1)
            element(note, "duration", duration)
            ties = []
            if midi is not None:
                if position != start:
                    ties.append("stop")
                if position + duration < end:
                    ties.append("start")
            for tie in ties:
                element(note, "tie", type=tie)
            kind, dotted = TYPES[duration]
            element(note, "type", kind)
            if dotted:
                element(note, "dot")
            if ties:
                markings = element(note, "notations")
                for tie in ties:
                    element(markings, "tied", type=tie)
            position += duration
    ET.ElementTree(root).write(file, encoding="UTF-8", xml_declaration=True)


def make_audio(tokens, file):
    rate = 24000
    stride = round(rate * 60 / 96 / 4)
    signal = np.zeros(stride * len(tokens), dtype=float)
    for start, end, midi in events(tokens):
        if midi is None:
            continue
        size = (end - start) * stride
        time = np.arange(size) / rate
        fundamental = 440 * 2 ** ((midi - 69) / 12)
        tone = sum(np.sin(2 * np.pi * fundamental * time * k) / k ** 1.6 for k in (1, 2, 3, 4))
        attack = np.minimum(time / .012, 1)
        release = np.minimum(time[::-1] / .035, 1)
        envelope = attack * release * np.exp(-2 * time)
        signal[start * stride:end * stride] = .36 * tone * envelope
    with wave.open(str(file), "wb") as audio:
        audio.setparams((1, 2, rate, len(signal), "NONE", "not compressed"))
        audio.writeframes(np.round(signal * 32767).astype("<i2").tobytes())


def measure_totals(records, region, step, method):
    return np.sum([row["counts"][method] for row in records if row["region"] == region and row["step"] == step], axis=0)


def set_type(font=None):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = [Path("C:/Windows/Fonts/msyh.ttc"),
                  Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                  Path("/System/Library/Fonts/STHeiti Medium.ttc")]
    if font is not None:
        if not font.is_file():
            raise FileNotFoundError(font)
        candidates.insert(0, font)
    for font in candidates:
        if font.exists():
            font_manager.fontManager.addfont(font)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def curves(summary, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), layout="constrained")
    rates = [20, 50, 80]
    markers = {"diffusion": "o", "one_pass": "D", "unigram": "s"}
    for axis, label, k in zip(axes, ("遮盖起奏音正确率", "旋律轮廓正确率"), (2, 4)):
        for method, name in METHODS.items():
            values = [measure_totals(summary["scores"], "all", t, method) for t in (4, 10, 16)]
            axis.plot(rates, [100 * v[k] / v[k + 1] for v in values],
                      marker=markers[method], markersize=4, linewidth=1.6, color=COLORS[method],
                      linestyle="--" if method == "one_pass" else "-", label=name)
        axis.set(title=label, xlabel="期望遮盖率（%）", ylabel="正确率（%）", xticks=rates, ylim=(0, 36))
        axis.grid(axis="y", color="#e5e9ed")
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(out / "curves.png", dpi=235)
    plt.close(fig)


def rolls(example, out):
    import matplotlib.pyplot as plt

    ref = np.array(example["ref"])
    tracks = [("原谱", ref, None)]
    for t in ("4", "10", "16"):
        variant = example["variants"][t]
        tracks.append((f"{int(t) * 5}% 重建", np.array(variant["pred"]), np.array(variant["mask"])))
    fig, axes = plt.subplots(len(tracks), 1, figsize=(8.1, 4.15), sharex=True, sharey=True, layout="constrained")
    pitches = [tokens[tokens < REST] for _, tokens, _ in tracks]
    limits = min(int(p.min()) for p in pitches if len(p)) - 1, max(int(p.max()) for p in pitches if len(p)) + 1
    for axis, (label, tokens, mask) in zip(axes, tracks):
        if mask is not None:
            for index in np.flatnonzero(mask):
                axis.axvspan(index, index + 1, color="#e6eef1", lw=0)
        for start, end, note in events(tokens):
            if note is None:
                continue
            color = "#ad502e" if mask is not None and mask[start] else "#12655f"
            axis.hlines(note, start + .06, end - .08, color=color, lw=2.3)
            axis.plot(start + .07, note, marker="o", color=color, markersize=2.7)
        axis.set(ylabel=label, xlim=(0, 32), ylim=limits)
        axis.set_yticks(sorted(set(range((limits[0] // 12 + 1) * 12, limits[1], 12))) or [int(np.median(pitches[0]))])
        axis.set_xticks(range(0, 33, 4))
        axis.grid(axis="x", color="#bec6cc", lw=.5)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("时间格（每格为四分音符的 1/4）")
    fig.savefig(out, dpi=235)
    plt.close(fig)


def load_examples(root):
    summary = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    with np.load(root / "sequences.npz") as data:
        generated = data["generated"][summary["selected"]].tolist()
    music = dict(examples=summary["examples"], generated=generated)
    trace = root / "checks/trace.json"
    if trace.exists():
        music["trace"] = json.loads(trace.read_text(encoding="utf-8"))
    order = root / "checks/generation.npz"
    if order.exists():
        with np.load(order) as data:
            for key, index in (("comparison", 8), ("counterexample", 583)):
                music[key] = {name: data[name][index].tolist() for name in ("parallel", "serial")}
    return summary, music


def tracks(music):
    for example in music["examples"]:
        region = example["region"]
        yield region + "_original", example["ref"]
        for step, values in example["variants"].items():
            yield f"{region}_reconstruction_{int(step) * 5:02d}", values["pred"]
    for suffix, tokens in zip("AB", music["generated"]):
        yield "generated_" + suffix, tokens
    for key, prefix in (("comparison", "sampling"), ("counterexample", "counterexample")):
        for method, tokens in music.get(key, {}).items():
            yield f"{prefix}_{method}", tokens


def main():
    import matplotlib
    import verovio

    matplotlib.use("Agg")
    cli = argparse.ArgumentParser()
    cli.add_argument("--results", type=Path, default=Path("results"))
    cli.add_argument("--out", type=Path, default=Path("appendix"))
    cli.add_argument("--font", type=Path)
    args = cli.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    summary, music = load_examples(args.results)
    toolkit = verovio.toolkit()
    toolkit.setResourcePath(str(files("verovio").joinpath("data")))
    toolkit.setOptions({"adjustPageHeight": True, "pageWidth": 1100, "scale": 49,
                        "pageMarginTop": 4, "pageMarginBottom": 4,
                        "pageMarginLeft": 15, "pageMarginRight": 15, "breaks": "none",
                        "header": "none", "footer": "none"})
    for name, tokens in tracks(music):
        score = out / (name + ".musicxml")
        make_score(tokens, score)
        make_audio(tokens, out / (name + ".wav"))
        if not toolkit.loadData(score.read_text(encoding="utf-8")):
            raise ValueError(f"Could not render {score}")
        (out / (name + ".svg")).write_text(toolkit.renderToSVG(1), encoding="utf-8")
    if "trace" in music:
        data = json.dumps(music, ensure_ascii=False, separators=(",", ":"))
        (out / "listen-data.js").write_text("const music = " + data + ";\n", encoding="utf-8", newline="\n")
    set_type(args.font)
    curves(summary, out)
    for example in summary["examples"]:
        rolls(example, out / (example["region"] + "_roll.png"))


if __name__ == "__main__":
    main()

