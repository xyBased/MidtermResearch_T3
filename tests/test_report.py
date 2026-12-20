import json
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from analysis import read_table


def percentages(row, fields):
    return [f"{float(row[key]):.2f}%" for key in fields.split()]


def signed(value):
    return f"{float(value):+.2f}".replace("-", "−")


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with ZipFile("report/音乐与数学-第3题-组20.docx") as archive:
            root = ET.fromstring(archive.read("word/document.xml"))
        cls.tables = [
            [["".join(cell.itertext()) for cell in row.findall("{*}tc")]
             for row in table.findall("{*}tr")[1:]]
            for table in root.findall(".//{*}tbl")
        ]
        cls.data = json.loads(Path("results/experiment.json").read_text(encoding="utf-8"))

    def test_samples(self):
        self.assertEqual(len(self.tables), 7)
        splits = self.data["splits"]
        for region, row in zip(("beijing", "hainan"), self.tables[0][:2], strict=True):
            for split, cell in zip(("train", "valid", "test"), row[1:], strict=True):
                counts = splits[region][split]
                self.assertEqual(cell, f"{counts['songs']} / {counts['windows']:,}")

    def test_reconstruction(self):
        checks = Path("results/checks")
        original = [r for r in read_table(checks / "original.csv") if r["repeat"] == "pooled"]
        for r, cells in zip(original, self.tables[1], strict=True):
            self.assertEqual(percentages(r, "token_pct pitch_pct contour_pct"), cells[2:])
        cpu = [r for r in read_table(checks / "summary.csv")
               if r["subset"] == "all" and r["method"] == "diffusion"]
        rhythm = [r for r in read_table(checks / "rhythm.csv") if r["method"] == "diffusion"]
        common = read_table(checks / "common.csv")
        for r, t, c, onset, mask in zip(cpu, rhythm, common, self.tables[2], self.tables[3], strict=True):
            self.assertEqual(percentages(r, "retention_pct conditional_pct contour_pct"), onset[1:4])
            self.assertEqual(percentages(t, "cut_pct") + percentages(r, "adjacent_pct"), onset[4:])
            self.assertEqual(percentages(r, "one_hidden_pct two_hidden_pct")
                             + percentages(c, "fixed_pct") + percentages(r, "contour_pct"), mask[1:])
        songs = [r for r in read_table(checks / "song_average.csv") if r["control"] == "one_pass"]
        for r, cells in zip(songs, self.tables[4], strict=True):
            self.assertEqual(cells[1:3], [signed(r["pooled_delta_pp"]), signed(r["song_delta_pp"])])
            self.assertEqual(cells[3], f"{signed(r['low_pp'])} 至 {signed(r['high_pp'])}")

    def test_generation(self):
        for name, cells in zip(("real", "generated"), self.tables[5], strict=True):
            g = self.data["generation"][name]
            self.assertEqual([f'{100 * g[k] / g["intervals"]:.2f}%' for k in ("up", "down", "flat", "large")],
                             cells[3:])
        sampling = read_table(Path("results/checks/sampling.csv"))
        for i, cells in enumerate(self.tables[6][:2]):
            a, b = sampling[i], sampling[i+3]
            self.assertEqual(cells[1], f"{int(a['intervals']):,} / {int(b['intervals']):,}")
            self.assertEqual(cells[2:], percentages(a, "large_pct") + percentages(b, "large_pct"))
        matched = read_table(Path("results/checks/matched.csv"))
        for r, cells in zip(matched[:2], self.tables[6][2:], strict=True):
            self.assertEqual(cells[1], " / ".join([f"{int(r['pairs']):,}"] * 2))
            self.assertEqual(cells[2:], percentages(r, "parallel_pct serial_pct"))
