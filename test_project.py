import hashlib
import json
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch

import analysis
import examples
import experiment as ex
import rerun
from analysis import read_table
from rerun import ROOT, TRAIN_SEEDS

CHECKS = ROOT / "checks"
MEDIA = Path("appendix")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def counts(clean, mask, pred):
    predictions = np.tile(pred, (len(analysis.METHODS), 1))
    return rerun.pair_counts(clean, mask, predictions)[0][0]


class Metrics(unittest.TestCase):
    def test_leaving_out_the_turn_loses_two_edges(self):
        y = np.array([74, 72, 74])
        m = np.array([False, True, False])
        self.assertEqual(counts(y, m, [74, ex.HOLD, 74]), [2, 0, 0, 0, 0, 0])
        self.assertEqual(counts(y, m, [74, 70, 74]), [2, 0, 2, 2, 0, 0])

    def test_extra_note_changes_adjacency(self):
        y, x = np.array([72, ex.HOLD, 69]), np.array([76, 80, 69])
        mask = np.ones(3, dtype=bool)
        self.assertEqual(counts(y, mask, x), [1, 1, 1, 1, 1, 1])
        self.assertEqual(ex.measure(y, mask, x)[4:].tolist(), [1, 1])
        mask[:] = False
        self.assertEqual(counts(y, mask, x), [0] * 6)

    def test_paired_draws_keep_whole_songs(self):
        rows = [dict(region="a", piece="1"), dict(region="a", piece="1"), dict(region="b", piece="1")]
        group, weights = analysis.song_weights(rows)
        diff, = analysis.differences(np.array([[2, 1, 0], [2, 2, 0], [2, 0, 0]]), group, weights)
        self.assertEqual(diff, dict(delta_pp=50., low_pp=50., high_pp=50.))

    def test_common_onsets(self):
        x = np.array([60, 64, 67, 65])
        y = np.array([60, 63, 61, ex.HOLD])
        z = np.array([ex.HOLD, 64, 68, 60])
        mask = np.ones(4, dtype=bool)
        pred = np.stack([y, y, y, z])
        self.assertEqual(rerun.pair_counts(x, mask, pred)[1], [1, 0, 1])
        mask[1:3] = False
        self.assertEqual(rerun.pair_counts(x, mask, pred)[1], [0, 0, 0])

    def test_fill_steps(self):
        seq = np.array([69, 129, 62, 64, 128, 64], dtype=np.uint8)
        steps = np.array([3, 1, 3, 2, 2, 1])
        self.assertEqual(analysis.step_counts(seq, steps), [3, 1, 1, 1, 0, 1])

    def test_repeated_pitch(self):
        y = np.array([70, 70])
        m = np.array([True, True])
        self.assertEqual(counts(y, m, np.array([74, 74]))[3], 1)
        self.assertEqual(counts(y, m, np.array([74, 75]))[3], 0)

    def test_shift_does_not_move_rests_or_holds(self):
        def row(*x):
            return "beijing", "song", 0, np.array(x)
        ref = row(67, 129, 128, 69)
        shifted = row(65, 129, 128, 67)
        other = row(65, 128, 129, 67)
        self.assertEqual(rerun.overlap([ref], [shifted])[0]["shift"], -2)
        self.assertEqual(rerun.overlap([ref], [other]), [])
        self.assertEqual(rerun.overlap([ref, shifted], [shifted])[0]["shift"], 0)


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study, cls.music = examples.load_examples(ROOT)
        with np.load(ROOT / "sequences.npz", allow_pickle=False) as data:
            cls.gen = data["generated"]

    def test_tables(self):
        for filename, records in analysis.summarize(ROOT, CHECKS).items():
            self.assertEqual(read_table(CHECKS / filename), [{k: str(v) for k, v in r.items()} for r in records])
        refits = []
        for seed in TRAIN_SEEDS:
            record = read_json(ROOT / "refits" / str(seed) / "experiment.json")
            refits.extend(rerun.training_rows(record))
        self.assertEqual(read_table(ROOT / "refits/stability.csv"),
                         [{k: str(v) for k, v in r.items()} for r in refits])

    def test_song_groups(self):
        groups = {}
        rows = read_table(ROOT / "split.tsv", "\t")
        for r in rows:
            key = r["region"], r["piece"]
            self.assertEqual(groups.setdefault(key, r["split"]), r["split"])
        for region, detail in self.study["splits"].items():
            for split, counts in detail.items():
                group = [r for r in rows if r["region"] == region and r["split"] == split]
                self.assertEqual(counts, dict(songs=len(set(r["piece"] for r in group)), windows=len(group)))
        pairs = read_table(CHECKS / "overlap.csv")
        self.assertEqual((len(pairs), sum(x["shift"] == "0" for x in pairs)), (27, 25))

    def test_saved_weights_and_reverse_path(self):
        self.assertEqual(hashlib.sha256((ROOT / "model.pt").read_bytes()).hexdigest(),
                         read_json(CHECKS / "environment.json")["model_sha256"])
        paths = [ROOT / "model.pt"] + [ROOT / "refits" / str(seed) / "model.pt" for seed in TRAIN_SEEDS]
        for path in paths:
            model = rerun.load_model(path)
            self.assertEqual(sum(t.numel() for t in model.parameters()), self.study["params"])
            x = torch.tensor([[60, ex.MASK, ex.HOLD, ex.MASK]])
            trace = []
            pred = ex.restore(model, x, 4, torch.Generator().manual_seed(7), trace=trace)
            self.assertEqual(len(trace), 4)
            self.assertFalse((pred == ex.MASK).any())
            torch.testing.assert_close(pred[x != ex.MASK], x[x != ex.MASK])
        trace = read_json(CHECKS / "trace.json")
        path = np.array(trace["reverse"])
        np.testing.assert_array_equal(path[0], np.where(np.array(trace["first"]) <= 10, ex.MASK, trace["ref"]))
        self.assertEqual(path.shape, (11, 32))
        for before, after in zip(path, path[1:]):
            known = before != ex.MASK
            np.testing.assert_array_equal(before[known], after[known])
        self.assertFalse(np.any(path[-1] == ex.MASK))

    def test_generated(self):
        self.assertEqual(ex.summarize_sequences(self.gen), self.study["generation"]["generated"])
        self.assertEqual(len(set(map(tuple, self.gen))), self.study["generation"]["unique"])
        js = (MEDIA / "listen-data.js").read_text(encoding="utf-8")
        self.assertEqual(json.loads(js.removeprefix("const music = ").rstrip(";\n")), self.music)

    def test_generation_order(self):
        model = rerun.load_model(ROOT / "model.pt")
        seed = rerun.SAMPLE_SEEDS[0]
        rng = torch.Generator().manual_seed(seed)
        order = torch.Generator().manual_seed(seed + 10000)
        first, second, steps = rerun.generate(model, rng, order, batch=8)
        full = torch.full((8, ex.LENGTH), ex.MASK, dtype=torch.long)
        trace = []
        ref = ex.restore(model, full, ex.STEPS, torch.Generator().manual_seed(seed), trace=trace)
        np.testing.assert_array_equal(first, ref.numpy())
        np.testing.assert_array_equal(steps, (torch.stack(trace) != ex.MASK).sum(dim=0).numpy())
        self.assertFalse(np.any(second >= ex.MASK))
        with np.load(CHECKS / "generation.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["seeds"], rerun.SAMPLE_SEEDS)
            self.assertEqual(data["parallel"].shape, (4096, 32))
            self.assertEqual(data["serial"].shape, data["parallel"].shape)
            self.assertEqual(data["steps"][8, [0, 4]].tolist(), [4, 4])
            a, b = data["parallel"][8], data["serial"][8]
            self.assertEqual(np.flatnonzero(a != b).tolist(), [4])
            self.assertEqual((a[0], a[4], b[4], a[6]), (69, 62, 69, 67))

    def test_shared_counts(self):
        for row in read_table(CHECKS / "distances.csv"):
            record = self.study["generation"][row["method"]]
            self.assertEqual(int(row["intervals"]), record["intervals"])
            self.assertEqual(int(row["large"]), record["large"])
        with np.load(CHECKS / "onsets.npz", allow_pickle=False) as z:
            shared = z["shared"].sum(axis=(1, 2))
            self.assertEqual(z["distances"].sum(), self.study["generation"]["real"]["intervals"])
        for item, total in zip(read_table(CHECKS / "common.csv"), shared, strict=True):
            self.assertEqual(total.tolist(), [int(item[k]) for k in
                                              ("common", "diffusion_correct", "position_correct")])
        self.assertEqual(shared[2].tolist(), [11167, 4680, 4666])
        self.assertEqual([self.study["examples"][1]["variants"][k]["counts"][4:]
                          for k in ("4", "10", "16")], [[0, 1], [1, 9], [0, 9]])

    def test_examples_and_audio(self):
        for example in self.study["examples"]:
            ref = np.array(example["ref"])
            for variant in example["variants"].values():
                m, x = np.array(variant["mask"]), np.array(variant["pred"])
                np.testing.assert_array_equal(x[~m], ref[~m])
                self.assertEqual(ex.measure(ref, m, x).tolist(), variant["counts"])
        tracks = dict(examples.tracks(self.music))
        self.assertEqual(len(tracks), 12)
        with TemporaryDirectory() as folder:
            for name, tokens in tracks.items():
                with self.subTest(name=name):
                    notes = np.array(tokens)
                    for i, token in enumerate(notes):
                        if token == ex.HOLD and (i == 0 or notes[i-1] == ex.REST):
                            notes[i] = ex.REST
                    xml = (MEDIA / (name + ".musicxml")).read_bytes()
                    np.testing.assert_array_equal(ex.parse_score(xml), notes)
                    self.assertTrue(ET.parse(MEDIA / (name + ".svg")).getroot().tag.endswith("svg"))
                    target = Path(folder) / (name + ".wav")
                    examples.make_audio(tokens, target)
                    with wave.open(str(MEDIA / target.name)) as saved, wave.open(str(target)) as fresh:
                        self.assertEqual(saved.getparams(), fresh.getparams())
                        self.assertEqual((saved.getnchannels(), saved.getframerate(), saved.getsampwidth()), (1, 24000, 2))
                        self.assertEqual(saved.getnframes(), 120000)
                        a, b = [np.frombuffer(w.readframes(120000), "<i2") for w in (saved, fresh)]
                        np.testing.assert_allclose(a, b, rtol=0, atol=1)

    def test_report_numbers(self):
        with ZipFile("第三题研究报告.docx") as archive:
            root = ET.fromstring(archive.read("word/document.xml"))
        tables = [[["".join(t.text or "" for t in c.findall(".//{*}t")) for c in r.findall("{*}tc")]
                   for r in tbl.findall("{*}tr")] for tbl in root.findall(".//{*}tbl")]
        source = [r for r in analysis.score_table(self.study["scores"]) if r["repeat"] == "pooled"]
        self.assertEqual(len(tables), 12)
        # 先核对插入的 4a、9a，再用原编号检查已有各表。
        matched = read_table(Path("supplement_matched/matched.csv"))
        songs = read_table(Path("supplement_song/song_average.csv"))
        for r, cells in zip(matched[:3], tables[4][1:], strict=True):
            self.assertEqual(cells[1], f"{int(r['pairs']):,}")
            self.assertEqual(cells[2:4], [f"{float(r[k]):.2f}%" for k in ("parallel_pct", "serial_pct")])
            v, lo, hi = (float(r[k]) for k in ("delta_pp", "low_pp", "high_pp"))
            self.assertEqual(cells[4], f"{v:.2f}（{lo:.2f} 至 {hi:.2f}）")
        for r, cells in zip(songs[::3], tables[10][1:], strict=True):
            self.assertEqual(cells[0], r["mask_pct"]+"%")
            self.assertEqual(cells[1:3], [f"{float(r[k]):.2f}%" for k in ("diffusion_pct", "control_pct")])
            v, lo, hi = (float(r[k]) for k in ("song_delta_pp", "low_pp", "high_pp"))
            self.assertEqual(cells[3], f"{float(r['pooled_delta_pp']):+.2f}".replace("-", "−"))
            self.assertEqual(cells[4], f"{v:+.2f}（{lo:+.2f} 至 {hi:+.2f}）".replace("-", "−"))
        tables = [table for i, table in enumerate(tables) if i not in (4, 10)]
        for record, cells in zip(source, tables[1][1:], strict=True):
            self.assertEqual([f'{record[k]:.2f}%' for k in ("token_pct", "pitch_pct", "contour_pct")],
                             cells[2:])
        for name, cells in zip(("real", "generated"), tables[2][1:], strict=True):
            g = self.study["generation"][name]
            self.assertEqual([f'{100 * g[k] / g["intervals"]:.2f}%' for k in ("up", "down", "flat", "large")],
                             cells[3:])
        cpu = [r for r in read_table(CHECKS / "summary.csv") if r["subset"] == "all"]
        for r, cells in zip(cpu[::4], tables[4][1:], strict=True):
            self.assertEqual([f"{float(r[k]):.2f}%" for k in ("retention_pct", "conditional_pct", "contour_pct")],
                             cells[2:])
        for r, cells in zip(cpu[3::4], tables[5][1:], strict=True):
            self.assertEqual(f"{float(r['contour_pct']):.2f}%", cells[1])
        sampling = read_table(CHECKS / "sampling.csv")
        for i, cells in zip((0, 3), tables[3][1:], strict=True):
            row, same = sampling[i:i+2]
            self.assertEqual(cells[1:4], [f"{int(row['intervals']):,}", f"{int(row['large']):,}",
                                          f"{float(row['large_pct']):.2f}%"])
            self.assertIn(f"{float(same['large_pct']):.2f}%", cells[4])
        common = read_table(CHECKS / "common.csv")
        for row, cells, fixed in zip(common, tables[6][1:], tables[7][1:], strict=True):
            self.assertEqual(cells[1], f"{int(row['common']):,}")
            self.assertEqual(cells[2:4], [f"{float(row[k]):.2f}%" for k in ("diffusion_pct", "position_pct")])
            self.assertEqual(fixed[4], f"{float(row['fixed_pct']):.2f}%")
        fits = read_table(ROOT / "refits/stability.csv")
        for seed, cells in zip(TRAIN_SEEDS, tables[8][2:], strict=True):
            rs = [r for r in fits if int(r["seed"]) == seed and r["method"] != "unigram"]
            diffs = [100 * (int(a["correct"]) - int(b["correct"])) / int(a["affected"])
                     for a, b in zip(rs[::2], rs[1::2])]
            self.assertEqual([f"{x:+.2f}".replace("-", "−") for x in diffs], cells[1:4])


if __name__ == "__main__":
    unittest.main()
