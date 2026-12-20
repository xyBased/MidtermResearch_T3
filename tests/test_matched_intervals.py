import unittest
import wave
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from paired import collect, intervals
from analysis import sampling_tables

ROOT = Path("results/checks")


class MatchedTest(unittest.TestCase):
    def test_onsets(self):
        a = np.array([71, 129, 128, 60], dtype=np.uint8)
        b = np.array([71, 67, 128, 60], dtype=np.uint8)
        self.assertEqual(intervals(a), {(0, 3): 11})
        self.assertFalse(intervals(a).keys() & intervals(b).keys())

    def test_archive(self):
        with np.load(ROOT / "generation.npz", allow_pickle=False) as d:
            r = collect(d)
            rows = sampling_tables(ROOT)["matched.csv"]
            candidates = [k for _, k, i, j, same, p, q in r if same and p < 7 <= q
                          and np.count_nonzero(d["parallel"][k] != d["serial"][k]) == 1]
            self.assertEqual(min(candidates), 583)
            for x in rows:
                self.assertEqual(x["pairs"], sum(x[k] for k in
                                 ("both", "parallel_only", "serial_only", "neither")))
            self.assertEqual([x["pairs"] for x in rows[:3]], [39414, 1838, 37576])
            self.assertEqual([rows[0][k] for k in ("both", "parallel_only", "serial_only")],
                             [3541, 561, 256])
            self.assertEqual(rows[0]["positive_groups"], 16)
            self.assertEqual(np.flatnonzero(d["parallel"][583] != d["serial"][583]).tolist(), [10])
            self.assertEqual(d["steps"][583, [8, 10]].tolist(), [1, 1])

    def test_media(self):
        for name in ["parallel", "serial"]:
            base = Path("appendix") / ("counterexample_" + name)
            with wave.open(str(base.with_suffix(".wav")), "rb") as w:
                self.assertEqual((w.getframerate(), w.getnframes()), (24000, 120000))
            xml = ET.parse(base.with_suffix(".musicxml"))
            self.assertEqual([sum(int(n.text) for n in m.findall("note/duration"))
                              for m in xml.findall(".//measure")], [16, 16])


if __name__ == "__main__":
    unittest.main()
