import unittest
import wave
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from matched_intervals import collect, intervals, summarize, ROOT


class MatchedTest(unittest.TestCase):
    def test_onsets(self):
        a = np.array([71, 129, 128, 60], dtype=np.uint8)
        b = np.array([71, 67, 128, 60], dtype=np.uint8)
        self.assertEqual(intervals(a), {(0, 3): 11})
        self.assertFalse(intervals(a).keys() & intervals(b).keys())

    def test_archive(self):
        with np.load(ROOT / "results/checks/generation.npz", allow_pickle=False) as d:
            r = collect(d)
            rows, _ = summarize(r, d["seeds"])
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
            base = ROOT / "supplement_matched" / ("example_" + name)
            with wave.open(str(base.with_suffix(".wav")), "rb") as w:
                self.assertEqual((w.getframerate(), w.getnframes()), (24000, 120000))
            xml = ET.parse(base.with_suffix(".musicxml"))
            self.assertEqual([sum(int(n.text) for n in m.findall("note/duration"))
                              for m in xml.findall(".//measure")], [16, 16])


if __name__ == "__main__":
    unittest.main()
