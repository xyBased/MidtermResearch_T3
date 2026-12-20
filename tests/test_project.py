import hashlib
import json
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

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

    def test_unsigned_descending_intervals(self):
        y = np.array([71, 69, 73], dtype=np.uint8)
        pred = np.array([72, 73, 74], dtype=np.uint8)
        mask = np.ones(3, dtype=bool)
        self.assertEqual(ex.measure(y, mask, pred)[4:].tolist(), [1, 2])
        self.assertEqual(ex.summarize_sequences([y])["down"], 1)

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
        self.assertEqual(len(tracks), 14)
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
