"""Slower tests on the real model: engine statistics, availability sampling, minutes, market anchoring, pipeline locks."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import market as MK  # noqa: E402
from engine import simlib  # noqa: E402
from model import World  # noqa: E402

W = World()
HOME, AWAY, DATE = "BOS", "NYK", "2026-12-20"


def setup(injuries=()):
    return W.setup(HOME, AWAY, DATE, [], list(injuries))


class TestEngine(unittest.TestCase):
    def test_margin_distribution(self):
        Th, Ta, G, meta = setup()
        out = simlib.run(Th, Ta, G, 3000, 11)
        m = out["scores"][:, 0] - out["scores"][:, 1]
        self.assertTrue(11.0 <= m.std() <= 16.5, m.std())
        tot = out["scores"].sum(axis=1)
        self.assertTrue(200 <= tot.mean() <= 250, tot.mean())

    def test_minutes_sum_to_240(self):
        Th, Ta, G, meta = setup()
        out = simlib.run(Th, Ta, G, 400, 5)
        nsim = 400
        for side, rot in ((0, meta["rot_home"]), (1, meta["rot_away"])):
            mins = out["box_sum"][side, : len(rot), 0].sum() / 60.0 / nsim      # column 0 = seconds played
            # 240 in regulation, a little more on average because of overtime
            self.assertTrue(238.0 <= mins <= 250.0, mins)

    def test_out_and_questionable_sampling(self):
        rot, _ = setup()[3]["rot_home"], None
        star = max(rot, key=lambda x: x["base"])
        # Out: never plays
        Th, Ta, G, meta = setup([dict(team=HOME, player=star["name"], status="Out", note="")])
        self.assertNotIn(star["pid"], [x["pid"] for x in meta["rot_home"]])
        # Questionable (50%): plays in roughly half of the simulated games
        Th, Ta, G, meta = setup([dict(team=HOME, player=star["name"], status="Questionable", note="")])
        idx = [x["pid"] for x in meta["rot_home"]].index(star["pid"])
        played = 0
        for s in range(120):
            o = simlib.run(Th, Ta, G, 1, 1000 + s)
            played += int(o["box_sum"][0, idx, 0] > 0)
        self.assertTrue(40 <= played <= 80, played)

    def test_anchor_hits_target(self):
        Th, Ta, G, meta = setup()
        tm, tt = 6.0, 226.0
        MK.anchor(Th, Ta, G, tm, tt, 77)
        o = simlib.run(Th, Ta, G, 4000, 99)
        m = (o["scores"][:, 0] - o["scores"][:, 1]).mean()
        t = o["scores"].sum(axis=1).mean()
        self.assertLess(abs(m - tm), 0.8, m)
        self.assertLess(abs(t - tt), 1.2, t)


class TestPipeline(unittest.TestCase):
    """Runs the CLI on a throw-away copy of the repository."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.repo = os.path.join(cls.tmp, "repo")
        shutil.copytree(ROOT, cls.repo, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.so"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def cli(self, *a):
        return subprocess.run([sys.executable, "run.py", *a], cwd=self.repo, capture_output=True, text=True, timeout=600)

    def test_locked_predictions_are_not_overwritten(self):
        r = self.cli("predict", "--date", "2026-12-19", "--nsim", "200", "--include-started")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("locked", r.stdout + r.stderr)

    def test_results_idempotent(self):
        r = self.cli("results", "--date", "2026-12-18")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("already applied", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
