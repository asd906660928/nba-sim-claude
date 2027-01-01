"""notify.py: what is due when, the cover (击穿) logic, message text, and recording only successful sends."""
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import auto  # noqa: E402
import notify as NT  # noqa: E402

UTC = dt.timezone.utc
ENV = {"TELEGRAM_BOT_TOKEN": "123:abc", "TELEGRAM_CHAT_ID": "42"}


def pred(home, away, mh, ma, p_home, spread, total, p_cover, p_over, tip, created, open_spread=None, **kw):
    return dict(home=home, away=away, mean_home=mh, mean_away=ma, margin=mh - ma, total=mh + ma, p_home=p_home,
                tip_utc=tip, created_utc=created,
                market=dict(open_spread=open_spread if open_spread is not None else spread, spread=spread,
                            open_total=total, total=total),
                vs_market=dict(p_cover_cur=p_cover, p_over_cur=p_over),
                blend=dict(p_cover_cur=0.5, p_over_cur=0.5), **kw)


def cal(home, away, hpts, apts, pred_h, pred_a, close_spread, close_total, paper=()):
    return dict(home=home, away=away, act_margin=hpts - apts, act_total=hpts + apts, pred_margin=pred_h - pred_a,
                pred=f"{pred_a}-{pred_h}", actual=f"{apts}-{hpts}", correct=int((pred_h > pred_a) == (hpts > apts)),
                close_spread=close_spread, close_total=close_total, paper=list(paper))


class NotifyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.state = os.path.join(self.tmp, "state")
        self.inputs = os.path.join(self.tmp, "inputs")
        os.makedirs(self.state)
        os.makedirs(self.inputs)
        self.patches = [mock.patch.object(NT, "STATE", self.state), mock.patch.object(auto, "STATE", self.state),
                        mock.patch.object(NT, "INPUTS", self.inputs), mock.patch.dict(os.environ, ENV)]
        for p in self.patches:
            p.start()
        # yesterday (ET) = 12-28: three finished games; today = 12-29: two games at 19:00 and 22:00 ET
        self.write("meta.json", {"results_applied": ["2026-12-28"]})
        self.write("prediction_log.json", {"dates": {
            "2026-12-28": {
                # home favourite -4.5, home wins by 13 -> covered; model gave the home side 51 %
                "NOP@TOR": pred("TOR", "NOP", 113, 109, 0.6, -4.5, 223.5, 0.51, 0.45,
                                "2026-12-29T00:30:00Z", "2026-12-28T23:20:00+00:00"),
                # away favourite (home +3), away wins by 2 -> not covered; model: home covers 0.70 -> away 30 %
                "MIN@DEN": pred("DEN", "MIN", 110, 112, 0.45, 3.0, 230.5, 0.70, 0.60,
                                "2026-12-29T03:30:00Z", "2026-12-29T02:20:00+00:00"),
                # favourite won by exactly the spread -> push
                "GSW@PHX": pred("PHX", "GSW", 112, 109, 0.58, -3.0, 219.5, 0.55, 0.53,
                                "2026-12-29T02:00:00Z", "2026-12-29T01:20:00+00:00"),
            },
            "2026-12-29": {
                "PHI@CHA": pred("CHA", "PHI", 107, 108, 0.49, 1.5, 214.5, 0.60, 0.51,
                                "2026-12-30T00:00:00Z", "2026-12-29T22:25:00+00:00", open_spread=2.5),
                "DEN@LAC": pred("LAC", "DEN", 110, 115, 0.35, 9.5, 230.5, 0.62, 0.37,
                                "2026-12-30T03:00:00Z", "2026-12-29T14:30:00+00:00"),
            }}})
        self.write("calibration_log.json", {"days": [{"date": "2026-12-28", "games": [
            cal("TOR", "NOP", 108, 95, 113, 109, -4.5, 223.5,
                [dict(market="spread", result="win", stake=5.0, net=4.5, edge=0.1)]),
            cal("DEN", "MIN", 101, 103, 110, 112, 3.0, 229.5,
                [dict(market="spread", result="loss", stake=5.0, net=-5.0, edge=1.0)]),
            cal("PHX", "GSW", 110, 107, 112, 109, -3.0, 219.5),
        ], "cumulative": {"n": 3, "accuracy": 1.0, "margin_mae": 5.0, "total_mae": 10.0}}]})

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name, obj):
        with open(os.path.join(self.state, name), "w", encoding="utf-8") as f:
            json.dump(obj, f)

    def read(self, name):
        with open(os.path.join(self.state, name), encoding="utf-8") as f:
            return json.load(f)

    # -------------------------------------------------------------- due
    def test_nothing_due_without_secrets(self):
        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""}):
            self.assertEqual(NT.due(dt.datetime(2026, 12, 29, 23, 30, tzinfo=UTC)), [])

    def test_review_in_the_morning_sim_only_close_to_first_tip(self):
        morning = dt.datetime(2026, 12, 29, 12, 0, tzinfo=UTC)          # 07:00 ET, first tip 19:00 ET
        self.assertEqual(NT.due(morning), ["review 2026-12-28"])
        evening = dt.datetime(2026, 12, 29, 22, 30, tzinfo=UTC)         # 17:30 ET, 90 min before the first tip
        self.assertEqual(NT.due(evening), ["review 2026-12-28", "sim 2026-12-29"])
        early = dt.datetime(2026, 12, 29, 21, 0, tzinfo=UTC)            # 16:00 ET, 3 h before
        self.assertNotIn("sim 2026-12-29", NT.due(early))

    def test_review_waits_for_results(self):
        self.write("meta.json", {"results_applied": []})
        self.assertEqual(NT.due(dt.datetime(2026, 12, 29, 12, 0, tzinfo=UTC)), [])

    def test_send_due_records_success_and_retries_failure(self):
        now = dt.datetime(2026, 12, 29, 22, 30, tzinfo=UTC)
        sent = []

        def flaky(text):
            if text.startswith("🏀 12-29 模拟"):
                raise RuntimeError("telegram HTTP 502")
            sent.append(text)
        notes = NT.send_due(now, log=lambda *a: None, send=flaky)
        self.assertEqual(notes, ["telegram review 2026-12-28"])
        st = self.read("notify_state.json")
        self.assertIn("2026-12-28", st["review"])
        self.assertNotIn("2026-12-29", st["sim"])
        self.assertEqual(NT.due(now), ["sim 2026-12-29"])                # the failed one is retried next run
        notes = NT.send_due(now, log=lambda *a: None, send=sent.append)
        self.assertEqual(notes, ["telegram sim 2026-12-29"])
        self.assertEqual(NT.due(now), [])
        self.assertEqual(len(sent), 2)

    def test_plan_is_not_idle_when_only_a_push_is_due(self):
        now = dt.datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
        p = auto.plan(now_utc=now, sched_games=lambda d: [], results_status=lambda d: (0, 0), log=lambda *a: None)
        self.assertEqual(p["notify"], ["review 2026-12-28"])
        self.assertFalse(p["idle"])

    # -------------------------------------------------------------- text
    def test_review_cover_logic(self):
        text = NT.review_text("2026-12-28")
        self.assertIn("NOP@TOR 95-108（模型 109-113）✓", text)
        self.assertIn("热门 TOR -4.5：击穿（模型击穿 51%）", text)
        self.assertIn("热门 MIN -3：未击穿（模型击穿 30%）", text)
        self.assertIn("热门 PHX -3：走盘", text)
        self.assertIn("总分 204 vs 229.5：小（模型大分 60%，赛前线 230.5）", text)
        self.assertIn("热门击穿 1/3", text)
        # model calls on the line it saw: TOR -4.5 covers (p 0.51, right); DEN +3 covers (p 0.70, right: lost by 2);
        # the push is not counted. Totals: under 223.5 (p 0.45, right), over 230.5 and 219.5 (wrong)
        self.assertIn("模型击穿判断 2/2｜大小判断 1/3", text)
        self.assertIn("让分 1-1", text)
        self.assertTrue(text.endswith(NT.FOOTER))

    def test_review_missing_day(self):
        self.assertIsNone(NT.review_text("2026-12-27"))

    def test_sim_text(self):
        now = dt.datetime(2026, 12, 29, 22, 30, tzinfo=UTC)
        text = NT.sim_text("2026-12-29", now)
        self.assertNotIn("伤停", text)                                     # no slate: no injury lines, no "none"
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith("🏀 12-29 模拟（2 场"))
        i = lines.index("19:00 PHI@CHA")
        # away favourite PHI -1.5: P(PHI covers) = 1 - P(CHA +1.5 covers) = 40 %; no odds stored -> the line is 50 %
        self.assertEqual([l.strip() for l in lines[i + 2:i + 6]], [
            "热门 PHI -1.5（初盘 PHI -2.5）",
            "击穿：盘口 50%（无赔率，按 50%）｜模型按 -1.5 算 40% / 融合 50%",
            "偏离 -10pp，还没有同等偏离的历史记录",
            "判断：没有证据表明盘口偏了"])
        self.assertIn("22:00 DEN@LAC（未刷新）", lines)                  # simulated 8.5 h before tip-off
        later = NT.sim_text("2026-12-29", dt.datetime(2026, 12, 30, 1, 0, tzinfo=UTC))
        self.assertIn("19:00 PHI@CHA 已开赛（模型 108-107）", later)

    def test_market_verdict(self):
        # spread odds: CHA +1.5 at -120, PHI -1.5 at +100 -> no-vig P(CHA covers) = 0.5455 / (0.5455 + 0.5) = 52.2 %,
        # so the line gives PHI 47.8 %; the model gives PHI 40 % -> 8 pp under the line
        log = self.read("prediction_log.json")
        log["dates"]["2026-12-29"]["PHI@CHA"]["market"].update(spread_odds_home=-120, spread_odds_away=100)
        self.write("prediction_log.json", log)
        self.assertAlmostEqual(NT._devig(-120, 100), 0.5455 / 1.0455, places=3)

        def block():
            lines = NT.sim_text("2026-12-29", dt.datetime(2026, 12, 29, 22, 30, tzinfo=UTC)).splitlines()
            i = lines.index("19:00 PHI@CHA")
            return [l.strip() for l in lines[i + 3:i + 6]]

        # past calls 8-12 pp from 50 %: the model's side came in 40/50 in the back-test, but only 9/20 live
        rows = lambda k, n: [dict(p_cover_open=0.60, cover_open=1)] * k + [dict(p_cover_open=0.60, cover_open=-1)] * (n - k)
        self.write("backtest_pit.json", {"rows": rows(40, 50)})
        cal_log = self.read("calibration_log.json")
        cal_log["days"].append({"date": "2026-12-20", "games": rows(9, 20)})
        self.write("calibration_log.json", cal_log)
        self.assertEqual(block(), ["击穿：盘口 48%（赔率去水）｜模型按 -1.5 算 40% / 融合 50%",
                                   "偏离 -8pp，历史上同等偏离时模型那边赢盘 80%（回测 50 场）、45%（实盘 20 场）",
                                   "判断：没有证据表明盘口偏了"])
        # live record agrees (16/20): both lower bounds above 50 % -> the line is called off, against PHI
        cal_log["days"][-1]["games"] = rows(16, 20)
        self.write("calibration_log.json", cal_log)
        self.assertEqual(block()[2], "判断：盘口可能高估 PHI 击穿")

    def test_sim_injuries(self):
        # slate uses ESPN codes (WSH-style "CHA" is the same in both); minutes per game come from the player table
        with open(os.path.join(self.inputs, "slate_20261229.json"), "w") as f:
            json.dump({"date": "2026-12-29", "games": [], "injuries": [
                {"team": "PHI", "player": "Joel Embiid", "status": "Out", "note": ""},
                {"team": "PHI", "player": "Tyrese Maxey", "status": "Questionable", "note": ""},
                {"team": "PHI", "player": "Deep Bench", "status": "Out", "note": ""},       # 5 min: not listed
                {"team": "PHI", "player": "Season Long", "status": "Out", "note": ""},      # no game this season
                {"team": "CHA", "player": "LaMelo Ball", "status": "Day-To-Day", "note": ""},
                {"team": "GS", "player": "Steph Curry", "status": "Out", "note": ""},       # not in today's games
            ]}, f)
        mpg = {"joelembiid": [("PHI", 31.6)], "tyresemaxey": [("PHI", 37.2)], "deepbench": [("PHI", 5.0)],
               "lameloball": [("CHA", 30.4)], "stephcurry": [("GSW", 32.0)]}
        with mock.patch.object(NT, "_player_mpg", return_value=mpg):
            self.assertIn("GSW", NT.injuries_by_team("2026-12-29"))            # ESPN code GS -> GSW
            lines = NT.sim_text("2026-12-29", dt.datetime(2026, 12, 29, 22, 30, tzinfo=UTC)).splitlines()
        i = lines.index("19:00 PHI@CHA")
        inj = next(l for l in lines[i:] if "伤停：" in l)
        self.assertEqual(inj.strip(), "伤停：PHI Tyrese Maxey 出战成疑（37分钟）、Joel Embiid 缺阵（32分钟）；"
                                      "CHA LaMelo Ball 每日观察（30分钟）")
        j = lines.index("22:00 DEN@LAC（未刷新）")
        self.assertIn("伤停：两队无主要伤停", [l.strip() for l in lines[j + 1:j + 10]])

    def test_chunks_split_on_lines(self):
        text = "\n".join("x" * 50 for _ in range(200))
        parts = NT._chunks(text, limit=1000)
        self.assertTrue(all(len(p) <= 1000 for p in parts))
        self.assertEqual("\n".join(parts), text)


if __name__ == "__main__":
    unittest.main()
