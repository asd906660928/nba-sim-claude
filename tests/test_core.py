"""Fast unit tests: normalisation, market maths, ledger settlement, blend fitting, leakage guard, scheduler, locking."""
import copy
import datetime as dt
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import auto  # noqa: E402
import ledger as LG  # noqa: E402
import market as MK  # noqa: E402
import pit  # noqa: E402
from model import norm_team  # noqa: E402


class TestNormalise(unittest.TestCase):
    def test_team_codes(self):
        for a, b in [("GS", "GSW"), ("NY", "NYK"), ("NO", "NOP"), ("SA", "SAS"), ("UTAH", "UTA"), ("WSH", "WAS"),
                     ("BOS", "BOS")]:
            self.assertEqual(norm_team(a), b)

    def test_spread_sign(self):
        v = MK.view(dict(open_spread=-3.5, spread=-4.5, open_total=220.5, total=221.5))
        self.assertAlmostEqual(v["mkt_margin_open"], 3.5)   # home gives 3.5 -> market expects home +3.5
        self.assertAlmostEqual(v["mkt_margin"], 4.5)


class TestLedger(unittest.TestCase):
    def test_grades(self):
        self.assertEqual(LG.grade("spread", "home", -9.5, 117, 106), "win")
        self.assertEqual(LG.grade("spread", "home", -11.5, 117, 106), "loss")
        self.assertEqual(LG.grade("spread", "home", -11, 117, 106), "push")
        self.assertEqual(LG.grade("spread", "away", 11.5, 117, 106), "win")
        self.assertEqual(LG.grade("total", "over", 222.5, 117, 106), "win")
        self.assertEqual(LG.grade("total", "under", 223, 117, 106), "push")
        self.assertEqual(LG.grade("ml", "away", None, 117, 106), "loss")

    def test_odds_and_net(self):
        self.assertAlmostEqual(LG.to_american(2.02), 102.0)
        self.assertAlmostEqual(LG.to_american(1.87), -114.9, places=1)
        self.assertAlmostEqual(LG.to_american(-110), -110.0)
        self.assertAlmostEqual(LG.net_of("win", 10, 102), 10.2)
        self.assertAlmostEqual(LG.net_of("win", 5, -110), 4.55)
        self.assertEqual(LG.net_of("push", 5, -110), 0.0)
        self.assertEqual(LG.net_of("loss", 10, -110), -10.0)

    def test_wilson(self):
        lo, hi = LG.wilson(12, 16)
        self.assertAlmostEqual(lo, 0.505, places=2)
        self.assertAlmostEqual(hi, 0.898, places=2)


class TestBlend(unittest.TestCase):
    def rows(self, slope, n=15):
        out = []
        for i in range(n):
            d = (i - n / 2) * 1.0
            out.append(dict(open_spread=-2.0, model_margin=2.0 + d, act_margin=2.0 + slope * d,
                            open_total=220.0, model_total=220.0 + d, act_total=220.0 + slope * d))
        return out

    def test_negative_slope_is_bounded(self):
        w, n = MK.fit_blend(self.rows(-3.0), "total", 0.35, 60.0)
        self.assertAlmostEqual(w, 0.35 * 60 / 75, places=6)   # slope clipped to 0, then shrunk
        self.assertGreaterEqual(w, 0.05)

    def test_large_slope_is_bounded(self):
        w, _ = MK.fit_blend(self.rows(5.0, n=200), "margin", 0.35, 60.0)
        self.assertLessEqual(w, 0.8)
        self.assertAlmostEqual(w, min(0.8, (200 * 1.0 + 60 * 0.35) / 260), places=6)


def _synthetic_cache():
    pg, tg = [], []
    for d, gid, pts in (("2026-12-01", "A1", 10), ("2026-12-02", "A2", 20), ("2026-12-03", "A3", 30)):
        for team, opp, home in (("BOS", "NYK", 1), ("NYK", "BOS", 0)):
            tg.append(dict(date=d, gid=gid, team=team, opp=opp, home=home, pts=100 + pts, opp_pts=100, fga=85, fgm=40,
                           fg3a=35, fg3m=12, fta=20, ftm=16, oreb=10, dreb=33, tov=13, pf=19, ast=25, stl=7, blk=5,
                           poss=100.0, minutes=240.0, o_ra_a=30, o_ra_m=19, o_j2_a=20, o_j2_m=9, o_3a=35, o_3m=12,
                           refs="A;B;C"))
            pg.append(dict(date=d, gid=gid, team=team, opp=opp, home=home, pid=1 if team == "BOS" else 2,
                           name=f"P{team}", pos="G", starter=1, min=34.0, pts=pts, fgm=8, fga=18, fg3m=3, fg3a=8,
                           ftm=4, fta=5, oreb=1, dreb=5, ast=6, stl=1, blk=0, tov=2, pf=2, ra_m=3, ra_a=5, j2_m=2,
                           j2_a=5, c3_m=1, c3_a=2, ab_m=2, ab_a=6, inactive=""))
    return pg, tg


class TestLeakage(unittest.TestCase):
    def test_future_games_never_used(self):
        pg, tg = _synthetic_cache()
        C = pit.Cache(pg=pg, tg=tg)
        a = pit.players_as_of(C, "2026-12-03")
        self.assertEqual(a[1]["gp"], 2)
        # change everything on or after the as-of date: nothing as of that date may move
        pg2, tg2 = copy.deepcopy(pg), copy.deepcopy(tg)
        for r in pg2 + tg2:
            if r["date"] >= "2026-12-03":
                r["pts"] = r.get("pts", 0) + 999
                r["min"] = r.get("min", 0) + 10
        C2 = pit.Cache(pg=pg2, tg=tg2)
        self.assertEqual(pit.players_as_of(C2, "2026-12-03"), a)
        self.assertEqual(pit.games_as_of(C2, "2026-12-03"), pit.games_as_of(C, "2026-12-03"))
        self.assertTrue(all(g["date"] < "2026-12-03" for g in pit.games_as_of(C, "2026-12-03")))

    def test_shot_zones(self):
        self.assertEqual(pit.shot_zone("3pt", 232, -18, 23.3), "c3")
        self.assertEqual(pit.shot_zone("3pt", 50, 240, 24.6), "ab")
        self.assertEqual(pit.shot_zone("2pt", 0, 0, 0.0), "ra")
        self.assertEqual(pit.shot_zone("2pt", 34, 22, 4.07), "j2")


class TestScheduler(unittest.TestCase):
    def setUp(self):
        self.tip = dt.datetime(2026, 12, 21, 0, 0, tzinfo=dt.timezone.utc)      # 19:00 ET on 12-20
        self.sched = lambda d: [dict(key="AAA@BBB", tip_utc=self.tip.isoformat())] if d == "2026-12-20" else []
        self.status = lambda d: (0, 0)
        self._state = os.path.join(auto.STATE, "auto_state.json")
        self._backup = open(self._state).read() if os.path.exists(self._state) else None
        if os.path.exists(self._state):
            os.remove(self._state)

    def tearDown(self):
        if self._backup is not None:
            open(self._state, "w").write(self._backup)
        elif os.path.exists(self._state):
            os.remove(self._state)

    def at(self, h, m=0):
        return dt.datetime(2026, 12, 20, h, m, tzinfo=auto.ET).astimezone(dt.timezone.utc)

    def test_main_waits_for_morning(self):
        p = auto.plan(self.at(8, 0), self.sched, self.status, log=lambda *a: None)
        self.assertFalse(p["main"])
        p = auto.plan(self.at(9, 45), self.sched, self.status, log=lambda *a: None)
        self.assertTrue(p["main"])

    def test_refresh_window_absorbs_runner_delay(self):
        # a run that should have started at 17:37 but only starts at 18:30 is still before tip and still refreshes
        for h, m, due in ((16, 30, False), (17, 30, True), (18, 30, True), (19, 5, False)):
            p = auto.plan(self.at(h, m), self.sched, self.status, log=lambda *a: None)
            self.assertEqual("AAA@BBB" in p["refresh"], due, (h, m))

    def test_refresh_gap(self):
        auto._jsave(self._state, {"main": {"2026-12-20": "x"},
                                  "refresh": {"2026-12-20": {"AAA@BBB": self.at(18, 0).isoformat()}}})
        p = auto.plan(self.at(18, 20), self.sched, self.status, log=lambda *a: None)
        self.assertNotIn("AAA@BBB", p["refresh"])
        p = auto.plan(self.at(18, 40), self.sched, self.status, log=lambda *a: None)
        self.assertIn("AAA@BBB", p["refresh"])

    def test_early_game_forces_main(self):
        early = lambda d: [dict(key="CCC@DDD", tip_utc=self.at(9, 0).replace(hour=self.at(9, 0).hour).isoformat())] \
            if d == "2026-12-20" else []
        # 07:30 ET, game at 09:00 ET (90 minutes away): before MAIN_AFTER but must still be predicted
        p = auto.plan(self.at(7, 30), early, self.status, log=lambda *a: None)
        self.assertTrue(p["main"])


class TestLock(unittest.TestCase):
    def test_lock_started(self):
        import run as R
        now = dt.datetime(2026, 12, 20, 12, tzinfo=dt.timezone.utc)
        plog = {"dates": {"2026-12-20": {"A@B": {"tip_utc": "2026-12-20T11:00:00Z"},
                                         "C@D": {"tip_utc": "2026-12-21T00:00:00Z"}}}}
        self.assertEqual(R.lock_started(plog, now), 1)
        self.assertTrue(plog["dates"]["2026-12-20"]["A@B"]["locked"])
        self.assertFalse(plog["dates"]["2026-12-20"]["C@D"].get("locked", False))


if __name__ == "__main__":
    unittest.main()
