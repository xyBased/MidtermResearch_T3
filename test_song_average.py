import unittest
import numpy as np
from song_average import run, compare
from analysis import read_table
from song_average import ROOT


class SongTest(unittest.TestCase):
    def test_weights(self):
        # 两首歌，一首一对全对，一首九对全错。对照全错。
        c = np.zeros((1, 2, 4, 6), dtype=int)
        c[0, 0, :, 0] = 1
        c[0, 1, :, 0] = 9
        c[0, 0, 0, 3] = 1
        row = next(compare(c, np.arange(2), np.array([[1, 1]]), 50))
        self.assertEqual(row["pooled_delta_pp"], 10)
        self.assertEqual(row["song_delta_pp"], 50)
        c[0, 0, :, 0] = 0
        with self.assertRaises(ValueError):
            next(compare(c, np.arange(2), np.array([[1, 1]]), 50))

    def test_reference(self):
        rows = run()
        self.assertEqual(len(rows), 9)
        old = read_table(ROOT / "results/checks/paired.csv")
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
