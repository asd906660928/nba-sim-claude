"""
Point-in-time (leak-free) walk-forward backtest.

For every backtest date D the model is rebuilt only from games played before D:
  * player box scores and shot zones (cdn.nba.com boxscore + play-by-play),
  * team pace / ratings / allowed shot zones, referee tendencies, recent rotations,
  * global calibration (re-run every `recal_every` days on games < D) and the daily online updates.
The pre-game inactive list of D (published ~30 min before tip-off) stands in for that day's injury report,
and the DraftKings opening line is the market input (closing line only for evaluation).

Known, documented compromises (they are not results-based):
  * NBA tracking defence (defended FG%) is not available per game, so it is neutral in this backtest.
  * Synergy play-type *frequencies* (style) come from the season snapshot; their efficiencies (PPP) are
    replaced by the league average so no results leak in through them.

Data cache (committed to the repo, fetched incrementally): data/pit/player_games.csv.gz, team_games.csv.gz
"""
import csv
import datetime as dt
import gzip
import json
import math
import os
import random
import time
import urllib.request
from collections import defaultdict

import numpy as np

import calibrate as CAL
import ledger as LG
import market as MK
from model import (PLAYER_COLS, ROOT, STATE, World, build_ratings, default_params, fit_refs, jload, jsave,
                   league_baselines, load_players, load_teams, norm_team, team_profiles)
from predict import simulate_game

PIT = os.path.join(ROOT, "data", "pit")
PG_COLS = ["date", "gid", "team", "opp", "home", "pid", "name", "pos", "starter", "min", "pts", "fgm", "fga", "fg3m",
           "fg3a", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "ra_m", "ra_a", "j2_m", "j2_a",
           "c3_m", "c3_a", "ab_m", "ab_a", "inactive"]
TG_COLS = ["date", "gid", "team", "opp", "home", "pts", "opp_pts", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "oreb",
           "dreb", "tov", "pf", "ast", "stl", "blk", "poss", "minutes", "o_ra_a", "o_ra_m", "o_j2_a", "o_j2_m",
           "o_3a", "o_3m", "refs"]
STR_PG = {"date", "gid", "team", "opp", "name", "pos", "inactive"}
STR_TG = {"date", "gid", "team", "opp", "refs"}
UA = {"User-Agent": "Mozilla/5.0 (nba-sim-claude backtest)", "Accept": "application/json",
      "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com"}


# ------------------------------------------------------------------ fetching
def _get(url, tries=4, timeout=25):
    err = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(1.5 * (2 ** k))
    raise RuntimeError(f"{url}: {err}")


def _mins(s):
    if not s:
        return 0.0
    s = s.replace("PT", "")
    m = s.split("M")[0] if "M" in s else "0"
    sec = s.split("M")[1].replace("S", "") if "M" in s else s.replace("S", "")
    return round(float(m or 0) + float(sec or 0) / 60.0, 2)


def shot_zone(action_type, x, y, dist):
    """Zones as in the model: rim (restricted area), other 2s, corner 3s, above-the-break 3s.
    x / y are the legacy shot-chart coordinates (tenths of a foot from the basket)."""
    if action_type == "3pt":
        return "c3" if (x is not None and y is not None and abs(x) >= 220 and y <= 92.5) else "ab"
    return "ra" if (dist is not None and dist <= 4.0) else "j2"


def parse_game(box, pbp):
    """box / pbp: the 'game' objects of cdn.nba.com boxscore / playbyplay. Returns (player_rows, team_rows)."""
    date = (box.get("gameEt") or box.get("gameTimeUTC"))[:10]
    gid = box["gameId"]
    zones = defaultdict(lambda: defaultdict(float))       # pid -> zone counts
    tzone = defaultdict(lambda: defaultdict(float))       # shooting team -> zone counts
    for a in pbp.get("actions", []):
        if a.get("isFieldGoal") != 1 or a.get("actionType") not in ("2pt", "3pt"):
            continue
        z = shot_zone(a["actionType"], a.get("xLegacy"), a.get("yLegacy"), a.get("shotDistance"))
        made = 1.0 if a.get("shotResult") == "Made" else 0.0
        zones[a.get("personId")][z + "_a"] += 1
        zones[a.get("personId")][z + "_m"] += made
        tzone[a.get("teamTricode")][z + "_a"] += 1
        tzone[a.get("teamTricode")][z + "_m"] += made
    refs = ";".join(o.get("name", "") for o in (box.get("officials") or [])[:3])
    prow, trow = [], []
    sides = [(box["homeTeam"], box["awayTeam"], 1), (box["awayTeam"], box["homeTeam"], 0)]
    for T, O, is_home in sides:
        t, o = norm_team(T["teamTricode"]), norm_team(O["teamTricode"])
        for p in T.get("players", []):
            s = p.get("statistics", {})
            played = p.get("played") == "1"
            inactive = "" if played else (p.get("notPlayingReason") or p.get("status") or "DNP")
            z = zones.get(p["personId"], {})
            prow.append(dict(date=date, gid=gid, team=t, opp=o, home=is_home, pid=p["personId"], name=p.get("name", ""),
                             pos=p.get("position", ""), starter=1 if p.get("starter") == "1" else 0,
                             min=_mins(s.get("minutes")) if played else 0.0,
                             pts=s.get("points", 0), fgm=s.get("fieldGoalsMade", 0), fga=s.get("fieldGoalsAttempted", 0),
                             fg3m=s.get("threePointersMade", 0), fg3a=s.get("threePointersAttempted", 0),
                             ftm=s.get("freeThrowsMade", 0), fta=s.get("freeThrowsAttempted", 0),
                             oreb=s.get("reboundsOffensive", 0), dreb=s.get("reboundsDefensive", 0),
                             ast=s.get("assists", 0), stl=s.get("steals", 0), blk=s.get("blocks", 0),
                             tov=s.get("turnovers", 0), pf=s.get("foulsPersonal", 0),
                             ra_m=z.get("ra_m", 0), ra_a=z.get("ra_a", 0), j2_m=z.get("j2_m", 0), j2_a=z.get("j2_a", 0),
                             c3_m=z.get("c3_m", 0), c3_a=z.get("c3_a", 0), ab_m=z.get("ab_m", 0), ab_a=z.get("ab_a", 0),
                             inactive=inactive))
        S, OS = T["statistics"], O["statistics"]
        tov = S.get("turnoversTotal", S.get("turnovers", 0))
        poss = S["fieldGoalsAttempted"] + 0.44 * S["freeThrowsAttempted"] - S["reboundsOffensive"] + tov
        oz = tzone.get(O["teamTricode"], {})
        trow.append(dict(date=date, gid=gid, team=t, opp=o, home=is_home, pts=T["score"], opp_pts=O["score"],
                         fga=S["fieldGoalsAttempted"], fgm=S["fieldGoalsMade"], fg3a=S["threePointersAttempted"],
                         fg3m=S["threePointersMade"], fta=S["freeThrowsAttempted"], ftm=S["freeThrowsMade"],
                         oreb=S["reboundsOffensive"], dreb=S["reboundsDefensive"], tov=tov, pf=S["foulsPersonal"],
                         ast=S["assists"], stl=S["steals"], blk=S["blocks"], poss=round(poss, 1),
                         minutes=_mins(S.get("minutes")) or 240.0,
                         o_ra_a=oz.get("ra_a", 0), o_ra_m=oz.get("ra_m", 0), o_j2_a=oz.get("j2_a", 0),
                         o_j2_m=oz.get("j2_m", 0), o_3a=oz.get("c3_a", 0) + oz.get("ab_a", 0),
                         o_3m=oz.get("c3_m", 0) + oz.get("ab_m", 0), refs=refs))
    return prow, trow


def _read(path, cols, strs):
    if not os.path.exists(path):
        return []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        out = []
        for r in csv.DictReader(f):
            out.append({k: (r[k] if k in strs else float(r[k] or 0)) for k in cols})
        return out


def _write(path, rows, cols):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def sync_games(log=print, limit=None, sleep=0.25):
    """Download box score + play-by-play for every finished regular-season game not cached yet."""
    sched = _get("https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json")
    want = []
    for d in sched["leagueSchedule"]["gameDates"]:
        for g in d["games"]:
            if g.get("gameStatus") == 3 and g["gameId"].startswith("002"):
                want.append(g["gameId"])
    pg_path, tg_path = os.path.join(PIT, "player_games.csv.gz"), os.path.join(PIT, "team_games.csv.gz")
    pg, tg = _read(pg_path, PG_COLS, STR_PG), _read(tg_path, TG_COLS, STR_TG)
    have = {r["gid"] for r in tg}
    todo = [g for g in want if g not in have][: limit or None]
    log(f"pit: {len(have)} games cached, fetching {len(todo)}")
    for k, gid in enumerate(todo):
        try:
            box = _get(f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{gid}.json")["game"]
            pbp = _get(f"https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_{gid}.json")["game"]
            p, t = parse_game(box, pbp)
            pg.extend(p); tg.extend(t)
        except Exception as e:  # noqa: BLE001
            log(f"  skip {gid}: {e}")
        if (k + 1) % 50 == 0:
            _write(pg_path, pg, PG_COLS); _write(tg_path, tg, TG_COLS)
            log(f"  {k + 1}/{len(todo)}")
        time.sleep(sleep)
    _write(pg_path, pg, PG_COLS); _write(tg_path, tg, TG_COLS)
    return len(todo)


def sync_lines(log=print, sleep=0.25):
    """Back-fill DraftKings opening / closing lines (ESPN pickcenter) for every cached game date."""
    import fetch_data as FD
    path = os.path.join(ROOT, "data", "raw", "lines_hist.csv")
    have_dates = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for ln in f.read().splitlines()[1:]:
                if ln:
                    have_dates.add(ln.split("|")[0])
    tg = _read(os.path.join(PIT, "team_games.csv.gz"), TG_COLS, STR_TG)
    dates = sorted({r["date"] for r in tg})
    todo = [d for d in dates if d.replace("-", "") not in have_dates]
    log(f"lines: {len(todo)} dates to back-fill")
    cols = ("open_spread", "close_spread", "open_total", "close_total", "ml_home_open", "ml_home_close",
            "ml_away_open", "ml_away_close")
    fmt = lambda v: "" if v is None else f"{v:g}"
    new = []
    for d in todo:
        try:
            odds = FD.odds_closing(d)
        except Exception as e:  # noqa: BLE001
            log(f"  lines {d}: {e}"); odds = {}
        for k, o in sorted(odds.items()):
            if o.get("open_spread") is not None:
                new.append(f"{d.replace('-', '')}|{k}|" + "|".join(fmt(o.get(c)) for c in cols))
        time.sleep(sleep)
    if new:
        exists = os.path.exists(path)
        with open(path, "a", encoding="utf-8") as f:
            if not exists:
                f.write("date|game|open_spread_home|close_spread_home|open_total|close_total|ml_home_open|ml_home_close|"
                        "ml_away_open|ml_away_close\n")
            f.write("\n".join(new) + "\n")
    log(f"lines: +{len(new)} games")
    return len(new)


# ------------------------------------------------------------------ as-of builders
class Cache:
    def __init__(self, pg=None, tg=None):
        self.pg = pg if pg is not None else _read(os.path.join(PIT, "player_games.csv.gz"), PG_COLS, STR_PG)
        self.tg = tg if tg is not None else _read(os.path.join(PIT, "team_games.csv.gz"), TG_COLS, STR_TG)
        self.snap_players = {}
        self.snap_teams = {}
        try:
            self.snap_players = load_players()
            self.snap_teams = load_teams()
        except Exception:  # noqa: BLE001  (tests run without the snapshot)
            pass
        self.tg_by_gid_team = {(r["gid"], r["team"]): r for r in self.tg}


def _pos(box_pos, snap):
    if snap and snap.get("pos"):
        return snap["pos"]
    bp = (box_pos or "").upper()
    if bp in ("PG", "SG", "G"):
        return "G"
    if bp == "C":
        return "C"
    return "F"


def players_as_of(C, D):
    """PLAYER_COLS-shaped season-to-date rows built only from games dated before D."""
    rows = [r for r in C.pg if r["date"] < D]
    team_games = defaultdict(list)
    for r in C.tg:
        if r["date"] < D:
            team_games[r["team"]].append((r["date"], r["gid"]))
    last10 = {t: {g for _, g in sorted(v)[-10:]} for t, v in team_games.items()}
    out, last_team, last_date = {}, {}, {}
    for r in rows:
        pid = int(r["pid"])
        if r["date"] >= last_date.get(pid, ""):
            last_date[pid], last_team[pid] = r["date"], r["team"]
        if r["min"] <= 0:
            continue
        snap = C.snap_players.get(pid)
        p = out.get(pid)
        if p is None:
            p = {k: 0.0 for k in PLAYER_COLS}
            p.update(pid=pid, name=r["name"], team=r["team"], pos=_pos(r["pos"], snap),
                     age=(snap or {}).get("age", 26.0))
            p["_ev_team"] = 0.0; p["_ast_den"] = 0.0; p["_orb_den"] = 0.0; p["_drb_den"] = 0.0
            out[pid] = p
        T = C.tg_by_gid_team.get((r["gid"], r["team"]))
        O = C.tg_by_gid_team.get((r["gid"], r["opp"]))
        p["gp"] += 1; p["gs"] += r["starter"]; p["min"] += r["min"]
        for z in ("ra", "j2", "c3", "ab"):
            p[z + "_m"] += r[z + "_m"]; p[z + "_a"] += r[z + "_a"]
        for k in ("ftm", "fta", "oreb", "dreb", "ast", "tov", "stl", "blk", "pf"):
            p[k] += r[k]
        if T and O:
            share = r["min"] / max(T["minutes"] / 5.0, 1.0)            # fraction of team minutes on court
            p["_ev_team"] += share * (T["fga"] + 0.44 * T["fta"] + T["tov"])
            p["_ast_den"] += max(share * T["fgm"] - r["fgm"], 0.0)
            p["_orb_den"] += share * (T["oreb"] + O["dreb"])
            p["_drb_den"] += share * (T["dreb"] + O["oreb"])
            p["poss"] += share * (T["poss"] + O["poss"]) / 2.0
        if T and r["gid"] in last10.get(r["team"], ()):
            p["lgp"] += 1; p["lgs"] += r["starter"]; p["lmin"] += r["min"]; p["lpts"] += r["pts"]
            p["lfga"] += r["fga"]; p["lfta"] += r["fta"]; p["ltov"] += r["tov"]
            p["l3a"] += r["fg3a"]; p["l3m"] += r["fg3m"]
    for pid, p in out.items():
        ev = p["ra_a"] + p["j2_a"] + p["c3_a"] + p["ab_a"] + 0.44 * p["fta"] + p["tov"]
        p["usg"] = 1000.0 * ev / p["_ev_team"] if p["_ev_team"] > 0 else 0.0
        p["astp"] = 1000.0 * p["ast"] / p["_ast_den"] if p["_ast_den"] > 0 else 0.0
        p["orbp"] = 1000.0 * p["oreb"] / p["_orb_den"] if p["_orb_den"] > 0 else 0.0
        p["drbp"] = 1000.0 * p["dreb"] / p["_drb_den"] if p["_drb_den"] > 0 else 0.0
        p["dfga"] = p["dpm"] = p["rfga"] = p["rpm"] = 0.0     # tracking defence: not available per game
        p["team"] = last_team.get(pid, p["team"])
        for k in ("_ev_team", "_ast_den", "_orb_den", "_drb_den"):
            del p[k]
    return out


def teams_as_of(C, D):
    """teams.csv-shaped rows: box-score parts rebuilt from games before D; play-type PPP neutralised."""
    rows = defaultdict(list)
    for r in C.tg:
        if r["date"] < D:
            rows[r["team"]].append(r)
    opp = {(r["gid"], r["team"]): C.tg_by_gid_team.get((r["gid"], r["opp"])) for r in C.tg if r["date"] < D}
    base = C.snap_teams
    ppp_keys = [k for k in next(iter(base.values()), {}) if k.endswith("_ppp")] if base else []
    lg_ppp = {k: float(np.mean([t[k] for t in base.values()])) for k in ppp_keys}
    out = {}
    for ab, rs in rows.items():
        rs = sorted(rs, key=lambda r: r["date"])
        t = dict(base.get(ab, {"name": ab, "tid": 0, "coach": ""}))
        for k in ppp_keys:
            t[k] = lg_ppp[k]

        def agg(sub):
            S = defaultdict(float)
            for r in sub:
                o = opp.get((r["gid"], r["team"]))
                if not o:
                    continue
                S["n"] += 1; S["w"] += r["pts"] > r["opp_pts"]
                for k in ("pts", "fga", "fgm", "fg3a", "fg3m", "fta", "oreb", "dreb", "tov", "poss", "minutes",
                          "o_ra_a", "o_ra_m", "o_j2_a", "o_j2_m", "o_3a", "o_3m"):
                    S[k] += r[k]
                for k in ("pts", "fga", "fgm", "fg3a", "fg3m", "fta", "oreb", "dreb", "tov", "poss"):
                    S["opp_" + k] += o[k]
            return S
        S, L = agg(rs), agg(rs[-10:])
        if S["n"] == 0:
            continue
        pace = lambda X: 48.0 * (X["poss"] + X["opp_poss"]) / 2.0 / (X["minutes"] / 5.0) if X["minutes"] else 99.0
        t.update(gp=S["n"], w=S["w"], l=S["n"] - S["w"], pace=pace(S), ortg=100 * S["pts"] / S["poss"],
                 drtg=100 * S["opp_pts"] / S["opp_poss"],
                 efg=1000 * (S["fgm"] + 0.5 * S["fg3m"]) / S["fga"], fta_rate=1000 * S["fta"] / S["fga"],
                 tov=1000 * S["tov"] / (S["fga"] + 0.44 * S["fta"] + S["tov"]),
                 orb=1000 * S["oreb"] / (S["oreb"] + S["opp_dreb"]),
                 opp_efg=1000 * (S["opp_fgm"] + 0.5 * S["opp_fg3m"]) / S["opp_fga"],
                 opp_fta_rate=1000 * S["opp_fta"] / S["opp_fga"],
                 opp_tov=1000 * S["opp_tov"] / (S["opp_fga"] + 0.44 * S["opp_fta"] + S["opp_tov"]),
                 opp_orb=1000 * S["opp_oreb"] / (S["opp_oreb"] + S["dreb"]),
                 o_ra_a=S["o_ra_a"], o_ra_m=S["o_ra_m"], o_j2_a=S["o_j2_a"], o_j2_m=S["o_j2_m"],
                 o_3a=S["o_3a"], o_3m=S["o_3m"],
                 l10_pace=pace(L), l10_ortg=100 * L["pts"] / L["poss"], l10_drtg=100 * L["opp_pts"] / L["opp_poss"])
        t["abbr"] = ab
        out[ab] = t
    return out


def games_as_of(C, D):
    by = defaultdict(dict)
    for r in C.tg:
        if r["date"] < D:
            by[r["gid"]]["h" if r["home"] else "a"] = r
    out = []
    for gid, x in by.items():
        if "h" not in x or "a" not in x:
            continue
        h, a = x["h"], x["a"]
        out.append(dict(gid=gid, date=h["date"], home=h["team"], away=a["team"], hpts=int(h["pts"]), apts=int(a["pts"]),
                        hposs=int(round(h["poss"])), aposs=int(round(a["poss"])), hfta=int(h["fta"]), afta=int(a["fta"]),
                        hpf=int(h["pf"]), apf=int(a["pf"]), refs=[s for s in h["refs"].split(";") if s]))
    out.sort(key=lambda g: g["date"])
    return out


def recent_as_of(C, D, n_games=400):
    by = defaultdict(lambda: {"home": [], "away": [], "date": ""})
    for r in C.pg:
        if r["date"] < D and r["min"] > 0:
            g = by[r["gid"]]
            g["date"] = r["date"]
            g["home" if r["home"] else "away"].append((int(r["pid"]), r["min"], bool(r["starter"])))
    lst = sorted(({"gid": k, **v} for k, v in by.items()), key=lambda g: g["date"])
    return lst[-n_games:]


def slate_on(C, D):
    """Games on D with that night's inactive lists, referees and results (for evaluation only)."""
    by = defaultdict(dict)
    for r in C.tg:
        if r["date"] == D:
            by[r["gid"]]["h" if r["home"] else "a"] = r
    inactive = [dict(team=r["team"], player=r["name"], status="Out", note=r["inactive"])
                for r in C.pg if r["date"] == D and r["inactive"]]
    games = []
    for gid, x in sorted(by.items()):
        if "h" in x and "a" in x:
            h, a = x["h"], x["a"]
            games.append(dict(gid=gid, home=h["team"], away=a["team"], refs=[s for s in h["refs"].split(";") if s],
                              hpts=int(h["pts"]), apts=int(a["pts"]), hposs=h["poss"], aposs=a["poss"],
                              hfta=h["fta"], afta=a["fta"], hpf=h["pf"], apf=a["pf"]))
    return games, inactive


class PitWorld(World):
    """World rebuilt from data before D only (no snapshot results, no live state)."""

    def __init__(self, C, D, params):  # noqa: D401  (does not call World.__init__ on purpose)
        self.params = params
        self.players = players_as_of(C, D)
        self.moves = []
        self.lg = league_baselines(self.players)
        self.ratings = build_ratings(self.players, self.lg)
        self.teams = teams_as_of(C, D)
        self.tprof, self.lg_team = team_profiles(self.teams, self.players, self.ratings)
        self.games = games_as_of(C, D)
        self.recent = recent_as_of(C, D)
        self.ref_model, self.ref_lg = fit_refs(self.games, self.tprof, None)


# ------------------------------------------------------------------ walk-forward
def paired_bootstrap(a, b, n=4000, seed=7):
    """P(mean(a) >= mean(b)) under resampling of games; a, b: absolute errors of two forecasters."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 5:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = (a[idx] - b[idx]).mean(axis=1)
    return float((d >= 0).mean())


def run(start=None, end=None, nsim=1500, recal_every=7, warmup_days=14, log=print, C=None):
    C = C or Cache()
    if not C.tg:
        raise SystemExit("no cached games: run `python run.py pit-sync` first")
    dates = sorted({r["date"] for r in C.tg})
    start = start or (dt.date.fromisoformat(dates[0]) + dt.timedelta(days=warmup_days)).isoformat()
    end = end or dates[-1]
    days = [d for d in dates if start <= d <= end]
    lines = MK.load_hist_lines()
    P = default_params()
    P.update(blend_w_margin=0.35, blend_w_total=0.35, blend_w_margin_prior=0.35, blend_w_total_prior=0.35,
             temperature=1.0)
    store, daily, last_cal = {"games": []}, [], None
    t0 = time.time()
    for D in days:
        W = PitWorld(C, D, P)
        if last_cal is None or (dt.date.fromisoformat(D) - dt.date.fromisoformat(last_cal)).days >= recal_every:
            first = last_cal is None
            CAL.global_calibrate(W, iters=6 if first else 3, nsim=4, log=lambda *a: None)
            CAL.team_calibrate(W, passes=2 if first else 1, nsim=6, shrink=0.55 if first else 0.35, log=lambda *a: None)
            last_cal = D
        games, inactive = slate_on(C, D)
        preds, results = [], []
        for k, g in enumerate(games):
            ln = lines.get((D, f"{g['away']}@{g['home']}"))
            odds = None
            if ln and ln.get("open_spread") is not None:
                odds = dict(book="DraftKings", open_spread=ln["open_spread"], spread=ln["open_spread"],
                            open_total=ln.get("open_total"), total=ln.get("open_total"),
                            ml_home_open=ln.get("ml_home_open"), ml_home=ln.get("ml_home_open"),
                            ml_away_open=ln.get("ml_away_open"), ml_away=ln.get("ml_away_open"))
            try:
                res = simulate_game(W, g["home"], g["away"], D, g["refs"], inactive, nsim=nsim,
                                    seed=int(D.replace("-", "")) * 10 + k, with_pbp=False, odds=odds)
            except Exception as e:  # noqa: BLE001
                log(f"  {D} {g['away']}@{g['home']}: {e}")
                continue
            preds.append(res)
            r = dict(home=g["home"], away=g["away"], hpts=g["hpts"], apts=g["apts"], hposs=g["hposs"], aposs=g["aposs"],
                     hfta=g["hfta"], afta=g["afta"], hpf=g["hpf"], apf=g["apf"], refs=g["refs"])
            if ln:
                r.update(close_spread=ln.get("close_spread"), close_total=ln.get("close_total"),
                         open_spread=ln.get("open_spread"), open_total=ln.get("open_total"))
            results.append(r)
        rec = CAL.update_after_results(W, preds, results, log=lambda *a: None, date=D, store=store)
        if rec.get("day"):
            daily.append(dict(date=D, **rec["day"]))
        log(f"pit {D}: {len(preds)} games, cum n={len(store['games'])} ({time.time() - t0:.0f}s)")
    return summarize(store["games"], daily, P, start, end)


def summarize(rows, daily, P, start, end):
    allrows = [dict(p_raw=g["p_raw"], act_margin=g["act_margin"], pred_margin=g["pred_margin"],
                    pred_total=g["pred_total"], act_total=g["act_total"]) for g in rows]
    m_all = CAL.metrics(allrows, P["temperature"]) if allrows else {}
    with_lines = [g for g in rows if g.get("open_spread") is not None]
    mk = MK.evaluate(with_lines) if with_lines else {}
    paper = LG.paper_summary(with_lines)
    paper.pop("rows", None)
    boot = {}
    cl = [g for g in with_lines if g.get("close_spread") is not None]
    if cl:
        a = [abs(g["model_margin"] - g["act_margin"]) for g in cl]
        b = [abs(-g["close_spread"] - g["act_margin"]) for g in cl]
        boot["p_model_not_better_than_close_margin"] = paired_bootstrap(a, b)
        clt = [g for g in cl if g.get("close_total") is not None]
        a = [abs(g["model_total"] - g["act_total"]) for g in clt]
        b = [abs(g["close_total"] - g["act_total"]) for g in clt]
        boot["p_model_not_better_than_close_total"] = paired_bootstrap(a, b)
    # line moves toward the model (closing-line value of the model's lean)
    clv = [0, 0]
    for g in cl:
        lean = g["model_margin"] + g["open_spread"]
        mv = g["open_spread"] - g["close_spread"]
        if abs(lean) >= 0.5 and abs(mv) >= 0.5:
            clv[1] += 1; clv[0] += int((lean > 0) == (mv > 0))
    lo, hi = LG.wilson(*clv)
    months = defaultdict(list)
    for g in rows:
        months[(g.get("date") or "")[:7]].append(g)
    by_month = {}
    for m, gs in sorted(months.items()):
        by_month[m] = dict(n=len(gs), accuracy=round(float(np.mean([g["correct"] for g in gs])), 3),
                           margin_mae=round(float(np.mean([abs(g["act_margin"] - g["pred_margin"]) for g in gs])), 2),
                           total_mae=round(float(np.mean([abs(g["act_total"] - g["pred_total"]) for g in gs])), 2))
    return dict(start=start, end=end, n=len(rows), n_with_lines=len(with_lines), metrics=m_all, market=mk,
                paper=paper, bootstrap=boot, clv=dict(k=clv[0], n=clv[1], rate=round(clv[0] / clv[1], 3) if clv[1] else None,
                                                     ci_lo=lo, ci_hi=hi),
                move_base_rates=MK.move_base_rates(MK.history_rows([], with_lines), 1.0), by_month=by_month,
                final_params={k: P.get(k) for k in ("eff_scale", "pace_scale", "hca", "foul_scale", "temperature",
                                                    "blend_w_margin", "blend_w_total")},
                daily=daily, rows=rows,
                note="零泄漏滚动回测：每个日期只用此前的比赛重建全部数据；伤病用当晚官方名单；盘口用 DraftKings 初盘。")


def report_md(S):
    pc = lambda x: "—" if x is None else f"{x * 100:.1f}%"
    f2 = lambda x: "—" if x is None else f"{x:.2f}"
    M, K, B, PP = S.get("metrics", {}), S.get("market", {}), S.get("bootstrap", {}), S.get("paper", {})
    L = [f"# 零泄漏滚动回测（{S['start']} – {S['end']}）", "",
         f"共 {S['n']} 场，其中 {S['n_with_lines']} 场有 DraftKings 初盘和收盘。每个日期只用此前已完成的比赛重建球员、球队、裁判和校准；"
         "伤病用当晚官方伤停名单；追踪防守数据无法按日期还原，回测里设为中性。", "",
         "## 胜负与误差", "", "| 指标 | 数值 |", "|---|---|",
         f"| 猜中胜负 | {pc(M.get('accuracy'))} |", f"| Brier | {f2(M.get('brier'))} |",
         f"| 分差平均误差 | {f2(M.get('margin_mae'))} |", f"| 总分平均误差 | {f2(M.get('total_mae'))} |", "",
         "## 对比盘口（有盘口的场次）", "", "| | 纯模型 | 初盘 | 收盘 |", "|---|---|---|---|",
         f"| 分差平均误差 | {f2(K.get('margin_mae_model'))} | {f2(K.get('margin_mae_open'))} | {f2(K.get('margin_mae_close'))} |",
         f"| 总分平均误差 | {f2(K.get('total_mae_model'))} | {f2(K.get('total_mae_open'))} | {f2(K.get('total_mae_close'))} |", "",
         f"- 模型站初盘哪一边的命中率：{pc(K.get('spread_side_hit'))}（{K.get('spread_side_n', 0)} 场）；打平线 52.4%",
         f"- 大小分方向命中率：{pc(K.get('total_side_hit'))}（{K.get('total_side_n', 0)} 场）",
         f"- 盘口从初盘往模型方向移动的比例：{pc(S['clv'].get('rate'))}（{S['clv']['k']}/{S['clv']['n']}，95% 区间 {pc(S['clv'].get('ci_lo'))}–{pc(S['clv'].get('ci_hi'))}）",
         f"- 模型分差误差不比收盘小的概率（配对 bootstrap）：{pc(B.get('p_model_not_better_than_close_margin'))}；总分：{pc(B.get('p_model_not_better_than_close_total'))}",
         "", "## 模型模拟账本（每场虚拟 5 美元，初盘，-110）", "",
         "| 类别 | 场次 | 胜-负-走 | 命中率 | 95% 区间 | 净盈亏 |", "|---|---|---|---|---|---|"]
    for k, nm in (("spread", "让分 全部"), ("spread_3", "让分 差≥3"), ("total", "大小分 全部"), ("total_4", "大小分 差≥4")):
        x = PP.get(k) or {}
        if x:
            L.append(f"| {nm} | {x['n']} | {x['w']}-{x['l']}-{x['p']} | {pc(x['hit'])} | {pc(x['ci_lo'])}–{pc(x['ci_hi'])} | {x['net']:+.2f} |")
    L += ["", "## 按月", "", "| 月份 | 场次 | 猜中胜负 | 分差误差 | 总分误差 |", "|---|---|---|---|---|"]
    for m, x in S.get("by_month", {}).items():
        L.append(f"| {m} | {x['n']} | {pc(x['accuracy'])} | {x['margin_mae']} | {x['total_mae']} |")
    L += ["", "盘口数据只用于模型评估与对照，不构成投注建议。", ""]
    return "\n".join(L)


def save(S):
    jsave(os.path.join(STATE, "backtest_pit.json"), S, compact=True)
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "backtest_pit.md"), "w", encoding="utf-8") as f:
        f.write(report_md(S))
