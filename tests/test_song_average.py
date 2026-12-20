import unittest
import numpy as np
from pathlib import Path
from analysis import METHODS, read_table, summarize
from paired import song_average

ROOT = Path("results")


class SongTest(unittest.TestCase):
    def test_weights(self):
        c = np.zeros((2, 4, 6), dtype=int)
        c[0, :, 0] = 1
        c[1, :, 0] = 9
        c[0, 0, 3] = 1
        row = next(song_average(c, np.array([[1, 1]]), 50, METHODS))
        self.assertEqual(row["pooled_delta_pp"], 10)
        self.assertEqual(row["song_delta_pp"], 50)
        c[0, :, 0] = 0
        with self.assertRaises(ValueError):
            next(song_average(c, np.array([[1, 1]]), 50, METHODS))

    def test_reference(self):
        rows = summarize(ROOT, ROOT / "checks")["song_average.csv"]
        self.assertEqual(len(rows), 9)
        old = read_table(ROOT / "checks/paired.csv")
        for r in rows:
            self.assertEqual(r["wins"]+r["ties"]+r["losses"], 220)
            ref = next(x for x in old if x["comparison"] == "diffusion-"+r["control"]
                       and int(x["mask_pct"]) == r["mask_pct"])
            self.assertAlmostEqual(float(ref["delta_pp"]), r["pooled_delta_pp"], places=5)
        mid = rows[3]
        self.assertEqual((mid["wins"], mid["ties"], mid["losses"]), (112, 7, 101))
        self.assertAlmostEqual(mid["song_delta_pp"], -0.03215)


if __name__ == "__main__":
    unittest.main()
