"""
Unattended scheduler for GitHub Actions (`python run.py auto`).

GitHub's scheduled workflows can start 5-60 minutes late (or be dropped when GitHub is busy), so the workflow fires
every 30 minutes and this module decides, from the US-Eastern clock and each game's tip-off time, what is due:

  postgame  yesterday's games are all final and not yet applied      -> fetch results, calibrate, settle ledgers
  main      today's slate not yet predicted and it is 09:30 ET or later -> fetch slate (injuries, refs, lines), predict all
  refresh   a game tips off within the next 100 minutes and it has not   -> refresh injuries + lines, re-predict that game
            been refreshed in the last 35 minutes                           (two runs normally land 60-90 and 20-40 min
                                                                            before tip; a late runner still lands in time)
  notify    Telegram configured and yesterday's review or today's        -> send it (notify.py), after the steps above
            simulation (first tip within 100 minutes) not sent yet

Every step is idempotent; predictions are locked at tip-off, so a late run can never touch a game already under way.
`python run.py auto --plan` prints the plan without doing anything (used by the workflow to skip idle runs early).
"""
import datetime as dt
import json
import os
import sys
from argparse import Namespace
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(ROOT, "data", "state")
INPUTS = os.path.join(ROOT, "data", "inputs")
ET = ZoneInfo("America/New_York")

MAIN_AFTER = dt.time(9, 30)          # referee crews are posted around 09:00 ET
REFRESH_WINDOW_MIN = 100             # refresh games tipping within this many minutes
REFRESH_GAP_MIN = 35                 # but not more often than this per game
POSTGAME_DAYS_BACK = 3               # catch up a few missed days if the workflow was down


def _jload(p, d):
    if not os.path.exists(p):
        return d
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _jsave(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def _ymd(d):
    return d.replace("-", "")


def plan(now_utc=None, sched_games=None, results_status=None, log=print):
    """Returns a dict of due actions. sched_games(date) -> list of {key, tip_utc}; results_status(date) -> (done, n)."""
    import fetch_data as FD
    now_utc = now_utc or dt.datetime.now(dt.timezone.utc)
    now_et = now_utc.astimezone(ET)
    today = now_et.date()
    sched_games = sched_games or (lambda d: [dict(key=f"{g['awayTeam']['teamTricode']}@{g['homeTeam']['teamTricode']}",
                                                  tip_utc=g.get("gameDateTimeUTC")) for g in FD.schedule_games(d)
                                             if not FD.postponed(g)])
    results_status = results_status or FD.results_status
    meta = _jload(os.path.join(STATE, "meta.json"), {})
    applied = set(meta.get("results_applied", []))
    plog = _jload(os.path.join(STATE, "prediction_log.json"), {"dates": {}})
    st = _jload(os.path.join(STATE, "auto_state.json"), {"main": {}, "refresh": {}})
    out = dict(now_et=now_et.isoformat(timespec="minutes"), today=today.isoformat(), postgame=[], main=False, refresh=[])
    # postgame: any of the last few days with logged predictions (or scheduled games) not yet applied
    for k in range(POSTGAME_DAYS_BACK, 0, -1):
        d = (today - dt.timedelta(days=k)).isoformat()
        if d in applied or not (plog["dates"].get(d) or k == 1):
            continue
        try:
            done, n = results_status(d)
        except Exception as e:  # noqa: BLE001
            log(f"results status {d}: {e}")
            continue
        if n and done == n:
            out["postgame"].append(d)
    # today's games
    t = today.isoformat()
    games = sched_games(t)
    upcoming = []
    for g in games:
        tip = dt.datetime.fromisoformat(g["tip_utc"].replace("Z", "+00:00")) if g.get("tip_utc") else None
        if tip and tip > now_utc:
            upcoming.append((g["key"], tip))
    if upcoming and not st["main"].get(t) and now_et.time() >= MAIN_AFTER:
        out["main"] = True
    # a game about to start that was never predicted (e.g. early tip, workflow was down) is due now
    if upcoming and not st["main"].get(t):
        if min(tp for _, tp in upcoming) - now_utc <= dt.timedelta(minutes=REFRESH_WINDOW_MIN):
            out["main"] = True
    last = st["refresh"].get(t, {})
    for key, tip in upcoming:
        mins = (tip - now_utc).total_seconds() / 60.0
        if mins > REFRESH_WINDOW_MIN:
            continue
        prev = last.get(key)
        if prev and (now_utc - dt.datetime.fromisoformat(prev)).total_seconds() / 60.0 < REFRESH_GAP_MIN:
            continue
        out["refresh"].append(key)
    out["games_today"] = len(games)
    import notify as NT
    out["notify"] = NT.due(now_utc, upcoming_tips=[tp for _, tp in upcoming])
    out["idle"] = not (out["postgame"] or out["main"] or out["refresh"] or out["notify"])
    return out


def execute(p, nsim=4000, log=print):
    import fetch_data as FD
    import report as RP
    import run as R
    st = _jload(os.path.join(STATE, "auto_state.json"), {"main": {}, "refresh": {}})
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    t = p["today"]
    did = []
    for d in p["postgame"]:
        FD.fetch_results(d, log)
        if os.path.exists(os.path.join(INPUTS, f"results_{_ymd(d)}.json")):
            R.cmd_results(Namespace(date=d, force=False))
            did.append(f"postgame {d}")
    if p["main"] or p["refresh"]:
        FD.fetch_slate(t, log)
        only = None if p["main"] else ",".join(p["refresh"])
        R.cmd_predict(Namespace(date=t, nsim=nsim, include_started=False, run_type="main" if p["main"] else "refresh",
                                force=False, only=only))
        if p["main"]:
            st["main"][t] = now
            did.append("main")
        day = st["refresh"].setdefault(t, {})
        for key in p["refresh"]:      # a main run inside the refresh window also counts as that game's refresh
            day[key] = now
        if p["refresh"]:
            did.append("refresh " + ",".join(p["refresh"]))
    # keep the state small: only the last 10 days
    for k in ("main", "refresh"):
        st[k] = {d: v for d, v in st[k].items() if d >= (dt.date.fromisoformat(t) - dt.timedelta(days=10)).isoformat()}
    _jsave(os.path.join(STATE, "auto_state.json"), st)
    if did:
        R.cmd_export(Namespace())
        RP.write_daily(t, did, log)
    import notify as NT                 # last, so the messages carry this run's results and refreshed predictions
    return did + NT.send_due(log=log)


def cmd_auto(args):
    p = plan()
    print(json.dumps(p, ensure_ascii=False))
    if getattr(args, "plan", False):
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write(f"idle={'true' if p['idle'] else 'false'}\n")
        return
    if p["idle"]:
        print("nothing due")
        return
    did = execute(p, nsim=getattr(args, "nsim", 4000))
    print("done:", "; ".join(did))


if __name__ == "__main__":
    cmd_auto(Namespace(plan="--plan" in sys.argv))
