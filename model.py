"""
Ratings, team styles, coach tendencies, referee factors, rotations and game setup.

Everything here turns raw stats (data/raw) + mutable state (data/state) into the C-engine inputs.
"""
import csv
import datetime as dt
import json
import math
import os
import unicodedata
from collections import defaultdict

import numpy as np

from engine import simlib

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
STATE = os.path.join(ROOT, "data", "state")
INPUTS = os.path.join(ROOT, "data", "inputs")
SEASON_YEAR = 2026  # dates in games.csv are MMDD; Oct-Dec -> 2026, Jan-Jun -> 2027

TEAM_NAME_TO_ABBR = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Cleveland Cavaliers": "CLE", "New Orleans Pelicans": "NOP",
    "Chicago Bulls": "CHI", "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU", "LA Clippers": "LAC", "Los Angeles Lakers": "LAL", "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL", "Minnesota Timberwolves": "MIN", "Brooklyn Nets": "BKN", "New York Knicks": "NYK",
    "Orlando Magic": "ORL", "Indiana Pacers": "IND", "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC", "San Antonio Spurs": "SAS",
    "Oklahoma City Thunder": "OKC", "Toronto Raptors": "TOR", "Utah Jazz": "UTA", "Memphis Grizzlies": "MEM",
    "Washington Wizards": "WAS", "Detroit Pistons": "DET", "Charlotte Hornets": "CHA",
}
TEAM_CN = {
    "ATL": "老鹰", "BOS": "凯尔特人", "CLE": "骑士", "NOP": "鹈鹕", "CHI": "公牛", "DAL": "独行侠", "DEN": "掘金",
    "GSW": "勇士", "HOU": "火箭", "LAC": "快船", "LAL": "湖人", "MIA": "热火", "MIL": "雄鹿", "MIN": "森林狼",
    "BKN": "篮网", "NYK": "尼克斯", "ORL": "魔术", "IND": "步行者", "PHI": "76人", "PHX": "太阳", "POR": "开拓者",
    "SAC": "国王", "SAS": "马刺", "OKC": "雷霆", "TOR": "猛龙", "UTA": "爵士", "MEM": "灰熊", "WAS": "奇才",
    "DET": "活塞", "CHA": "黄蜂",
}
ALT_CODES = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX",
             "BRK": "BKN", "BRO": "BKN", "CHO": "CHA", "NOR": "NOP", "SAN": "SAS", "GOS": "GSW"}


def norm_team(code):
    code = (code or "").strip().upper()
    return ALT_CODES.get(code, code)


STATUS_AVAIL = {"out": 0.0, "doubtful": 0.15, "questionable": 0.5, "day-to-day": 0.65, "game time decision": 0.5,
                "probable": 0.88, "available": 1.0, "active": 1.0}

PLAYER_COLS = ["pid", "name", "team", "pos", "age", "gp", "gs", "min", "ra_m", "ra_a", "j2_m", "j2_a", "c3_m", "c3_a",
               "ab_m", "ab_a", "ftm", "fta", "oreb", "dreb", "ast", "tov", "stl", "blk", "pf", "usg", "astp", "orbp",
               "drbp", "poss", "dfga", "dpm", "rfga", "rpm", "lgp", "lgs", "lmin", "lpts", "lfga", "lfta", "ltov",
               "l3a", "l3m"]
NUMERIC_SKIP = {"name", "team", "pos"}


def norm_name(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    for suf in [" jr.", " jr", " sr.", " iii", " ii", " iv"]:
        if s.endswith(suf):
            s = s[: -len(suf)]
    return "".join(ch for ch in s if ch.isalnum())


def jload(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def jsave(path, obj=None, compact=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        if compact:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


# ------------------------------------------------------------------ loading
def load_players():
    rows = []
    for fn in ["players_p1.csv", "players_p2.csv"]:
        with open(os.path.join(RAW, fn), encoding="utf-8") as f:
            rd = csv.reader(f)
            for r in rd:
                if not r or r[0] == "pid":
                    continue
                d = {}
                for k, v in zip(PLAYER_COLS, r):
                    d[k] = v if k in NUMERIC_SKIP else float(v)
                d["pid"] = int(d["pid"])
                rows.append(d)
    players = {p["pid"]: p for p in rows}
    # incremental box-score updates since the raw snapshot
    upd = jload(os.path.join(STATE, "player_updates.json"), {})
    for pid_s, u in upd.get("players", {}).items():
        pid = int(pid_s)
        if pid not in players:
            base = {k: 0.0 for k in PLAYER_COLS}
            base.update(pid=pid, name=u.get("name", str(pid)), team=u.get("team", ""), pos=u.get("pos", "F"))
            players[pid] = base
        p = players[pid]
        for k, v in u.get("add", {}).items():
            p[k] = p.get(k, 0.0) + v
        for k, v in u.get("set", {}).items():
            p[k] = v
    # roster moves (trades, signings)
    for mv in jload(os.path.join(STATE, "roster_moves.json"), {"moves": []})["moves"]:
        if mv["pid"] in players:
            players[mv["pid"]]["team"] = mv["to"]
    return players


def load_teams():
    teams = {}
    with open(os.path.join(RAW, "teams.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ab = TEAM_NAME_TO_ABBR[r["name"]]
            d = {k: (v if k in ("name", "coach") else float(v)) for k, v in r.items()}
            d["abbr"] = ab
            teams[ab] = d
    return teams


def load_refs():
    refs = {}
    with open(os.path.join(RAW, "refs.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            refs[int(r["idx"])] = r["name"]
    return refs


def game_date(mmdd):
    mmdd = str(mmdd).zfill(4)
    m, d = int(mmdd[:2]), int(mmdd[2:])
    y = SEASON_YEAR if m >= 8 else SEASON_YEAR + 1
    return dt.date(y, m, d)


def load_games():
    refs = load_refs()
    games = []
    with open(os.path.join(RAW, "games.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            g = dict(gid=r["gid"], date=game_date(r["date"]).isoformat(), home=r["home"], away=r["away"],
                     hpts=int(r["hpts"]), apts=int(r["apts"]), hposs=int(r["hposs"]), aposs=int(r["aposs"]),
                     hfta=int(r["hfta"]), afta=int(r["afta"]), hpf=int(r["hpf"]), apf=int(r["apf"]),
                     refs=[refs[int(x)] for x in r["refs"].split()])
            games.append(g)
    # results appended by the daily pipeline
    extra = jload(os.path.join(STATE, "results_games.json"), {"games": []})["games"]
    seen = {(g["date"], g["home"]) for g in games}
    for g in extra:
        if (g["date"], g["home"]) not in seen:
            games.append(g)
    games.sort(key=lambda g: g["date"])
    return games


def load_recent():
    """Most recent participation (starters / minutes) per game from recent_games.txt + state."""
    out = []
    path = os.path.join(RAW, "recent_games.txt")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                gid, h, a = line.split("|")

                def parse(side):
                    st, bn = side.split(";")
                    res = []
                    for i, chunk in enumerate([st, bn]):
                        for tok in chunk.split():
                            pid, m = tok.split(":")
                            res.append((int(pid), float(m), i == 0))
                    return res
                out.append(dict(gid=gid, home=parse(h), away=parse(a)))
    extra = jload(os.path.join(STATE, "recent_participation.json"), {"games": []})["games"]
    for g in extra:
        out.append(dict(gid=g["gid"], home=[tuple(x) for x in g["home"]], away=[tuple(x) for x in g["away"]],
                        date=g.get("date")))
    return out


# ------------------------------------------------------------- baselines
def pos_type(pos):
    pos = pos or "F"
    big = ("C" in pos)
    guard = pos.startswith("G")
    return big, guard


def league_baselines(players):
    P = [p for p in players.values() if p["min"] > 0]
    S = lambda k: sum(p[k] for p in P)
    lg = {}
    lg["ra"] = S("ra_m") / S("ra_a")
    lg["j2"] = S("j2_m") / S("j2_a")
    lg["c3"] = S("c3_m") / S("c3_a")
    lg["ab"] = S("ab_m") / S("ab_a")
    lg["fg3"] = (S("c3_m") + S("ab_m")) / (S("c3_a") + S("ab_a"))
    lg["ft"] = S("ftm") / S("fta")
    fga = S("ra_a") + S("j2_a") + S("c3_a") + S("ab_a")
    lg["fga"] = fga
    lg["ftr"] = S("fta") / fga
    lg["diet"] = [S("ra_a") / fga, S("j2_a") / fga, S("c3_a") / fga, S("ab_a") / fga]
    poss = S("poss")
    lg["stl_rate"] = S("stl") / poss
    lg["blk_rate"] = S("blk") / poss
    lg["pf_rate"] = S("pf") / poss
    lg["tov_ev"] = S("tov") / (fga + 0.44 * S("fta") + S("tov"))
    pts = 2 * (S("ra_m") + S("j2_m")) + 3 * (S("c3_m") + S("ab_m")) + S("ftm")
    lg["ts"] = pts / (2 * (fga + 0.44 * S("fta")))
    return lg


def shrink(x_sum, n, prior, k):
    return (x_sum + k * prior) / (n + k)


# ---------------------------------------------------------------- ratings
def build_ratings(players, lg):
    R = {}
    for pid, p in players.items():
        big, guard = pos_type(p["pos"])
        wing = not big and not guard
        mpg = p["min"] / max(p["gp"], 1)
        fga = p["ra_a"] + p["j2_a"] + p["c3_a"] + p["ab_a"]
        fg3a = p["c3_a"] + p["ab_a"]
        # free throws first (used as a prior for 3P skill)
        ft_prior = 0.72 if big else 0.79
        ft = shrink(p["ftm"], p["fta"], ft_prior, 50)
        # zone percentages
        ra_prior = lg["ra"] + (0.03 if big else (-0.03 if guard else 0.0))
        pct_ra = shrink(p["ra_m"], p["ra_a"], ra_prior, 50)
        pct_j2 = shrink(p["j2_m"], p["j2_a"], lg["j2"] + (-0.01 if big else 0.0), 80)
        p3_prior = lg["fg3"] + 0.30 * (ft - lg["ft"]) - (0.035 if big and fg3a < 40 else 0.0)
        s3 = shrink(p["c3_m"] + p["ab_m"], fg3a, p3_prior, 180)
        pct_c3 = s3 + (lg["c3"] - lg["fg3"])
        pct_ab = s3 + (lg["ab"] - lg["fg3"])
        # shot diet
        if big:
            dprior = [0.50, 0.26, 0.05, 0.19]
        elif guard:
            dprior = [0.22, 0.32, 0.09, 0.37]
        else:
            dprior = [0.28, 0.25, 0.14, 0.33]
        kd = 25.0
        diet = [(p["ra_a"] + kd * dprior[0]) / (fga + kd), (p["j2_a"] + kd * dprior[1]) / (fga + kd),
                (p["c3_a"] + kd * dprior[2]) / (fga + kd), (p["ab_a"] + kd * dprior[3]) / (fga + kd)]
        sd = sum(diet); diet = [x / sd for x in diet]
        # usage
        w = p["min"] / (p["min"] + 150.0)
        usg = w * (p["usg"] / 1000.0 if p["usg"] > 0 else 0.15) + (1 - w) * 0.165
        ev = fga + 0.44 * p["fta"] + p["tov"]
        tov = shrink(p["tov"], ev, lg["tov_ev"], 40)
        ftr = shrink(p["fta"], fga, lg["ftr"] * (1.15 if big else 0.95), 120)
        draw = ftr / lg["ftr"]
        astp = shrink(p["astp"] / 1000.0 * p["min"], p["min"], 0.19 if guard else (0.10 if big else 0.12), 300)
        orb = shrink(p["orbp"] / 1000.0 * p["min"], p["min"], 0.09 if big else (0.025 if guard else 0.045), 300)
        drb = shrink(p["drbp"] / 1000.0 * p["min"], p["min"], 0.20 if big else (0.11 if guard else 0.135), 300)
        poss = max(p["poss"], 1.0)
        stl_f = shrink(p["stl"], poss, lg["stl_rate"], 300) / lg["stl_rate"]
        blk_f = shrink(p["blk"], poss, lg["blk_rate"] * (2.0 if big else 0.6), 300) / lg["blk_rate"]
        pf_f = shrink(p["pf"], poss, lg["pf_rate"], 300) / lg["pf_rate"]
        d_perim = (p["dpm"] / 1000.0) * p["dfga"] / (p["dfga"] + 250.0) * 0.6
        d_rim = (p["rpm"] / 1000.0) * p["rfga"] / (p["rfga"] + 120.0) * 0.7
        d_rim -= 0.012 * (min(blk_f, 4.0) - 1.0) * (1.0 if big else 0.3)
        stamina = min(1.0, max(0.0, (mpg - 10.0) / 26.0))
        # recent form
        pts = 2 * (p["ra_m"] + p["j2_m"]) + 3 * (p["c3_m"] + p["ab_m"]) + p["ftm"]
        ts = pts / (2 * (fga + 0.44 * p["fta"])) if fga > 0 else lg["ts"]
        form = 0.0
        if p["lfga"] > 0 and fga > 0:
            lts = p["lpts"] / (2 * (p["lfga"] + 0.44 * p["lfta"]))
            form = 0.35 * (lts - ts) / max(ts, 0.3) * p["lfga"] / (p["lfga"] + 150.0)
            form = max(-0.04, min(0.04, form))
        uform = 0.0
        if p["lmin"] > 30 and p["min"] > 60:
            lu = (p["lfga"] + 0.44 * p["lfta"] + p["ltov"]) / p["lmin"]
            su = ev / p["min"]
            if su > 0:
                uform = max(-0.1, min(0.1, 0.3 * (lu / su - 1.0) * p["lmin"] / (p["lmin"] + 200)))
        pcts = [pct_ra * (1 + form), pct_j2 * (1 + form), pct_c3 * (1 + form), pct_ab * (1 + form)]
        # overall (game score per 36, shrunk) + tracking defense
        fgm = p["ra_m"] + p["j2_m"] + p["c3_m"] + p["ab_m"]
        gms = pts + 0.4 * fgm - 0.7 * fga - 0.4 * (p["fta"] - p["ftm"]) + 0.7 * p["oreb"] + 0.3 * p["dreb"] + \
            p["stl"] + 0.7 * p["ast"] + 0.7 * p["blk"] - 0.4 * p["pf"] - p["tov"]
        gms36 = shrink(gms / max(p["min"], 1) * 36 * p["min"], p["min"], 7.0, 250)
        overall_raw = gms36 - 40 * d_perim - 25 * d_rim * (1.0 if big else 0.4)
        R[pid] = dict(pid=pid, name=p["name"], team=p["team"], pos=p["pos"], big=int(big), guard=int(guard),
                      mpg=mpg, gp=p["gp"], gs=p["gs"], usg=usg * (1 + uform), tov=tov, diet=diet, pct=pcts, ft=ft,
                      draw=draw, ast=astp, orb=orb, drb=drb, stl=stl_f, blk=blk_f, pf=pf_f, d_perim=d_perim,
                      d_rim=d_rim, stamina=stamina, rating=overall_raw, form=form, uform=uform, ts=ts,
                      s3=s3, ppg=pts / max(p["gp"], 1), rpg=(p["oreb"] + p["dreb"]) / max(p["gp"], 1),
                      apg=p["ast"] / max(p["gp"], 1), age=p["age"])
    # 2K-style attribute grades (40-99) by percentile among qualified players
    qual = [r for r in R.values() if players[r["pid"]]["min"] >= 150]
    attrs = {
        "inside": lambda r: r["pct"][0] * (0.6 + r["diet"][0]),
        "mid": lambda r: r["pct"][1],
        "three": lambda r: r["s3"] + 0.02 * (r["diet"][2] + r["diet"][3]),
        "ft": lambda r: r["ft"],
        "playmaking": lambda r: r["ast"],
        "ball_security": lambda r: -r["tov"],
        "oreb": lambda r: r["orb"],
        "dreb": lambda r: r["drb"],
        "steal": lambda r: r["stl"],
        "block": lambda r: r["blk"],
        "perim_def": lambda r: -r["d_perim"],
        "rim_protect": lambda r: -r["d_rim"],
        "draw_foul": lambda r: r["draw"],
        "usage": lambda r: r["usg"],
        "stamina": lambda r: r["stamina"],
        "overall": lambda r: r["rating"],
    }
    for key, f in attrs.items():
        vals = np.array(sorted(f(r) for r in qual))
        for r in R.values():
            pr = np.searchsorted(vals, f(r)) / max(len(vals), 1)
            r.setdefault("grades", {})[key] = int(round(40 + 59 * pr))
    return R


# ----------------------------------------------------------- team styles
PLAYTYPES = ["Transition", "Isolation", "PRBallHandler", "PRRollman", "Postup", "Spotup", "Handoff", "Cut",
             "OffScreen", "OffRebound"]
PT_CN = {"Transition": "快攻", "Isolation": "单打", "PRBallHandler": "挡拆持球", "PRRollman": "挡拆顺下",
         "Postup": "背身", "Spotup": "定点投篮", "Handoff": "手递手", "Cut": "空切", "OffScreen": "绕掩护",
         "OffRebound": "二次进攻"}


def team_profiles(teams, players, ratings):
    T = list(teams.values())
    avg = lambda k: sum(t[k] for t in T) / len(T)
    lg = {k: avg(k) for k in ["pace", "ortg", "drtg", "tov", "opp_tov", "orb", "fta_rate", "opp_fta_rate"] +
          [f"o{p}_f" for p in PLAYTYPES] + [f"d{p}_f" for p in PLAYTYPES]}
    opp_tot = lambda t: t["o_ra_a"] + t["o_j2_a"] + t["o_3a"]
    lg_ra_freq = sum(t["o_ra_a"] for t in T) / sum(opp_tot(t) for t in T)
    lg_j2_freq = sum(t["o_j2_a"] for t in T) / sum(opp_tot(t) for t in T)
    lg_3_freq = sum(t["o_3a"] for t in T) / sum(opp_tot(t) for t in T)
    lg["ra_freq"], lg["j2_freq"], lg["3_freq"] = lg_ra_freq, lg_j2_freq, lg_3_freq
    prof = {}
    for ab, t in teams.items():
        tot = opp_tot(t)
        za = [(t["o_ra_a"] / tot / lg_ra_freq) ** 0.6, (t["o_j2_a"] / tot / lg_j2_freq) ** 0.6,
              (t["o_3a"] / tot / lg_3_freq) ** 0.6, (t["o_3a"] / tot / lg_3_freq) ** 0.6]
        pace = 0.7 * t["pace"] + 0.3 * t["l10_pace"]
        iso = 1.0 + 1.5 * (t["oIsolation_f"] - lg["oIsolation_f"]) / 1000.0 * 10
        roster = sorted([r for r in ratings.values() if r["team"] == ab], key=lambda r: -r["mpg"])
        l10_rot = [players[r["pid"]] for r in roster if players[r["pid"]]["lgp"] >= 3 and
                   players[r["pid"]]["lmin"] / max(players[r["pid"]]["lgp"], 1) >= 12]
        depth = len(l10_rot)
        top_load = max([players[r["pid"]]["lmin"] / max(players[r["pid"]]["lgp"], 1) for r in roster] + [0])
        # scheme labels
        style = {pt: dict(freq=t[f"o{pt}_f"] / 1000.0, ppp=t[f"o{pt}_ppp"] / 1000.0,
                          rank=None) for pt in PLAYTYPES}
        for pt in PLAYTYPES:
            vals = sorted([x[f"o{pt}_f"] for x in T], reverse=True)
            style[pt]["rank"] = vals.index(t[f"o{pt}_f"]) + 1
        dstyle = {pt: dict(freq=t[f"d{pt}_f"] / 1000.0, ppp=t[f"d{pt}_ppp"] / 1000.0) for pt in PLAYTYPES}
        prof[ab] = dict(
            abbr=ab, name=t["name"], cn=TEAM_CN[ab], coach=t["coach"], gp=int(t["gp"]), w=int(t["w"]), l=int(t["l"]),
            pace=pace, ortg=t["ortg"], drtg=t["drtg"], l10_ortg=t["l10_ortg"], l10_drtg=t["l10_drtg"],
            trans=t["oTransition_f"] / 1000.0,
            trans_allow=1.0 + 0.6 * (t["dTransition_f"] / lg["dTransition_f"] - 1.0),
            zone_allow=za,
            tov_force=(t["opp_tov"] / lg["opp_tov"]) ** 0.6,
            iso=max(0.9, min(1.15, iso)),
            opp_ra_freq=t["o_ra_a"] / tot, opp_3_freq=t["o_3a"] / tot,
            opp_ra_pct=t["o_ra_m"] / max(t["o_ra_a"], 1), opp_3_pct=t["o_3m"] / max(t["o_3a"], 1),
            fta_rate=t["fta_rate"] / 1000.0, opp_fta_rate=t["opp_fta_rate"] / 1000.0,
            orb=t["orb"] / 1000.0, opp_orb=t["opp_orb"] / 1000.0, tov=t["tov"] / 1000.0, opp_tov=t["opp_tov"] / 1000.0,
            style=style, dstyle=dstyle, depth=depth, top_load=top_load,
        )
    return prof, lg


def coach_profile(tp, lg):
    """Readable coach / tactical tendencies derived from data."""
    s = tp["style"]
    motion = s["Cut"]["freq"] + s["Handoff"]["freq"] + s["OffScreen"]["freq"]
    creation = s["Isolation"]["freq"] + s["PRBallHandler"]["freq"] + s["Postup"]["freq"]
    tags = []
    if tp["pace"] > lg["pace"] + 1.2: tags.append("快节奏")
    elif tp["pace"] < lg["pace"] - 1.2: tags.append("慢节奏/阵地战")
    if s["Transition"]["freq"] > lg["oTransition_f"] / 1000 + 0.02: tags.append("重视转换进攻")
    if s["Isolation"]["freq"] > lg["oIsolation_f"] / 1000 + 0.015: tags.append("单打比例高")
    if s["PRBallHandler"]["freq"] + s["PRRollman"]["freq"] > (lg["oPRBallHandler_f"] + lg["oPRRollman_f"]) / 1000 + 0.03:
        tags.append("挡拆为核心")
    if motion > (lg["oCut_f"] + lg["oHandoff_f"] + lg["oOffScreen_f"]) / 1000 + 0.02: tags.append("无球跑动/传切体系")
    if s["Postup"]["freq"] > lg["oPostup_f"] / 1000 + 0.02: tags.append("背身单打多")
    if s["Spotup"]["freq"] > lg["oSpotup_f"] / 1000 + 0.02: tags.append("外线定点投射多")
    if tp["opp_ra_freq"] < lg["ra_freq"] - 0.02: tags.append("防守收缩护框")
    if tp["opp_3_freq"] < lg["3_freq"] - 0.02: tags.append("防守封锁三分")
    if tp["tov_force"] > 1.06: tags.append("防守制造失误")
    if tp["opp_fta_rate"] < lg["opp_fta_rate"] / 1000 - 0.03: tags.append("防守犯规少")
    if tp["depth"] >= 10: tags.append("轮换深(10人+)")
    elif tp["depth"] <= 7: tags.append("轮换短(主力出场时间长)")
    return dict(coach=tp["coach"], tags=tags, motion=motion, creation=creation, depth=tp["depth"],
                top_load=round(tp["top_load"], 1))


# --------------------------------------------------------------- referees
def fit_refs(games, teams_prof, state_refs=None):
    """Ridge regression of game FTA / PF on team + referee effects; home-bias per ref."""
    refs = sorted({r for g in games for r in g["refs"]})
    tms = sorted(teams_prof)
    ri = {r: i for i, r in enumerate(refs)}
    ti = {t: i for i, t in enumerate(tms)}
    n = len(games)
    X = np.zeros((n, 2 * len(tms) + len(refs)))
    y_fta = np.zeros(n); y_pf = np.zeros(n); y_hd = np.zeros(n)
    for k, g in enumerate(games):
        # team offence draws fouls / team defence commits fouls
        X[k, ti[g["home"]]] += 1; X[k, ti[g["away"]]] += 1
        X[k, len(tms) + ti[g["home"]]] += 1; X[k, len(tms) + ti[g["away"]]] += 1
        for r in g["refs"][:3]:
            X[k, 2 * len(tms) + ri[r]] += 1
        y_fta[k] = g["hfta"] + g["afta"]
        y_pf[k] = g["hpf"] + g["apf"]
        y_hd[k] = g["hfta"] - g["afta"]
    lam = 25.0
    out = {}
    res = {}
    for nm, y in [("fta", y_fta), ("pf", y_pf)]:
        mu = y.mean()
        A = X.T @ X + lam * np.eye(X.shape[1])
        b = np.linalg.solve(A, X.T @ (y - mu))
        res[nm] = (mu, b)
    mu_hd = y_hd.mean()
    hd = defaultdict(list)
    for k, g in enumerate(games):
        for r in g["refs"][:3]:
            hd[r].append(y_hd[k] - mu_hd)
    for r in refs:
        j = 2 * len(tms) + ri[r]
        ng = int(X[:, j].sum())
        hb = sum(hd[r]) / (len(hd[r]) + 30.0)
        out[r] = dict(n=ng, fta=float(res["fta"][1][j]), pf=float(res["pf"][1][j]), home_diff=float(hb))
    if state_refs:
        for r, adj in state_refs.items():
            if r in out:
                out[r]["fta"] += adj.get("fta", 0.0)
                out[r]["home_diff"] += adj.get("home_diff", 0.0)
    lgs = dict(fta=float(res["fta"][0]), pf=float(res["pf"][0]), home_diff=float(mu_hd))
    return out, lgs


def crew_factors(names, ref_model, lgs):
    eff_fta, eff_pf, hd, known = 0.0, 0.0, 0.0, []
    for nm in names:
        r = ref_model.get(nm)
        if r is None:
            continue
        known.append(nm)
        eff_fta += r["fta"]; eff_pf += r["pf"]; hd += r["home_diff"]
    foul_mult = (lgs["fta"] + eff_fta) / lgs["fta"]
    team_fta = lgs["fta"] / 2.0
    # positive home_diff (crew gives the home side extra FTA) -> more fouls called on the away team
    home_bias = hd / (2.0 * team_fta)
    return dict(foul_mult=max(0.8, min(1.2, foul_mult)), home_foul_bias=max(-0.08, min(0.08, home_bias)),
                fta_delta=eff_fta, pf_delta=eff_pf, home_diff=hd, known=known)


# --------------------------------------------------------------- rotation
def status_avail(status):
    if status is None:
        return 1.0
    return STATUS_AVAIL.get(status.strip().lower(), 0.6)


def find_player(ratings, name, team=None):
    nn = norm_name(name)
    cands = [r for r in ratings.values() if norm_name(r["name"]) == nn]
    if team:
        ct = [r for r in cands if r["team"] == team]
        if ct:
            return ct[0]
    return cands[0] if cands else None


def last_starters(recent, team, ratings):
    """Starters of the team's most recent game in the participation log."""
    for g in reversed(recent):
        for side in ("home", "away"):
            lst = g[side]
            ids = [pid for pid, m, st in lst]
            teams_of = [ratings[pid]["team"] for pid in ids if pid in ratings]
            if not teams_of:
                continue
            maj = max(set(teams_of), key=teams_of.count)
            if maj == team:
                return [pid for pid, m, st in lst if st], {pid: m for pid, m, st in lst}
    return [], {}


def project_rotation(team, ratings, players, injuries, recent, max_players=15, new_arrivals=None):
    roster = [r for r in ratings.values() if r["team"] == team]
    inj = {}
    for it in injuries:
        if it.get("team") != team:
            continue
        r = find_player(ratings, it["player"], team)
        if r:
            inj[r["pid"]] = it
    last_st, last_min = last_starters(recent, team, ratings)
    rows = []
    for r in roster:
        p = players[r["pid"]]
        s_mpg = p["min"] / max(p["gp"], 1)
        l_mpg = p["lmin"] / p["lgp"] if p["lgp"] > 0 else 0.0
        if p["lgp"] >= 4:
            base = 0.65 * l_mpg + 0.35 * s_mpg
        elif p["lgp"] >= 1:
            base = 0.4 * l_mpg + 0.6 * s_mpg
        else:
            base = 0.75 * s_mpg
        # sporadic deep-bench players: scale by recent participation (stars who missed games keep their minutes)
        if base < 20.0:
            part = max(p["lgp"], 0.0) / 10.0
            if p["gp"] > 0 and p["lgp"] == 0:
                part = min(1.0, p["gp"] / 12.0) * 0.5
            base *= max(min(part, 1.0), 0.15) ** 0.7
        if r["pid"] in last_min:
            base = 0.75 * base + 0.25 * last_min[r["pid"]]
        arrived = bool(new_arrivals and r["pid"] in new_arrivals)
        if arrived:
            base *= 0.85  # new team, role not settled yet
        it = inj.get(r["pid"])
        avail = status_avail(it["status"]) if it else 1.0
        if p["gp"] == 0:
            avail = 0.0
        st_score = p["lgs"] + 0.3 * (p["gs"] / max(p["gp"], 1)) * 10 + (6 if r["pid"] in last_st else 0)
        if arrived:
            st_score *= 0.6
        rows.append(dict(pid=r["pid"], name=r["name"], base=base, avail=avail, st_score=st_score,
                         big=r["big"], guard=r["guard"], status=(it["status"] if it else "Active"),
                         note=(it.get("note", "") if it else "")))
    rows = [x for x in rows if x["avail"] > 0 and x["base"] >= 2.0] + \
           [x for x in rows if x["avail"] == 0 or x["base"] < 2.0]
    active = sorted([x for x in rows if x["avail"] > 0 and x["base"] >= 2.0], key=lambda x: -x["base"])[:max_players]
    out_list = [x for x in rows if x["avail"] == 0 and x["base"] >= 8.0]
    # starters: expected starters weighted by availability
    cand = sorted(active, key=lambda x: -(x["st_score"] * (0.4 + 0.6 * x["avail"]) + 0.15 * x["base"]))
    starters = cand[:5]
    names = {x["pid"] for x in starters}
    if not any(x["big"] for x in starters):
        bigs = [x for x in cand[5:] if x["big"]]
        if bigs:
            drop = min([x for x in starters if not x["guard"]] or starters, key=lambda x: x["st_score"])
            starters.remove(drop); starters.append(bigs[0])
    if not any(x["guard"] for x in starters):
        gs = [x for x in cand[5:] if x["guard"]]
        if gs:
            drop = min([x for x in starters if not x["big"]] or starters, key=lambda x: x["st_score"])
            starters.remove(drop); starters.append(gs[0])
    sset = {x["pid"] for x in starters}
    for x in active:
        x["starter"] = int(x["pid"] in sset)
    # expected minutes (normalised with availability) for display
    exp_total = sum(x["base"] * x["avail"] for x in active)
    for x in active:
        x["exp_min"] = min(42.0, x["base"] * 240.0 / exp_total) if exp_total > 0 else 0.0
    return active, out_list


# ---------------------------------------------------------- game assembly
def default_params():
    return dict(
        version=1, eff_scale=1.0, tov_scale=1.0, orb_scale=1.0, ft_scale=1.0, three_scale=1.0, rim_scale=1.0,
        mid_scale=1.0, foul_scale=1.0, trans_scale=1.0, pace_scale=1.0,
        sf_rate=[0.15, 0.075, 0.03, 0.025], nsf_rate=0.065, and1=[0.42, 0.33, 0.28, 0.28], blk_base=0.17,
        steal_share=0.56, b2b_pen=0.012, fatigue_pen=0.07, sub_energy_w=0.85, trans_bonus_rim=0.05,
        trans_bonus_3=0.015, putback_bonus=0.03, hca=0.012, temperature=1.0, margin_bias=0.0, min_gamma=1.1, rb_k=0.07, env_sd=0.015, pace_sd=0.025,
        team_adj={}, ref_adj={}, history=[],
    )


def load_params():
    p = jload(os.path.join(STATE, "params.json"))
    if p is None:
        p = default_params()
    d = default_params()
    for k, v in d.items():
        p.setdefault(k, v)
    return p


def make_tin(team, rot, ratings, tprof, params, b2b, lg_ortg):
    T = simlib.TIn()
    T.n = len(rot)
    for i, x in enumerate(rot):
        r = ratings[x["pid"]]
        P = T.p[i]
        P.avail = x["avail"]; P.base_min = x["base"]; P.starter = x.get("starter", 0)
        P.big = r["big"]; P.guard = r["guard"]
        P.usg = r["usg"]; P.tov = r["tov"]
        for z in range(4):
            P.diet[z] = r["diet"][z]; P.pct[z] = r["pct"][z]
        P.ft = r["ft"]; P.draw = r["draw"]; P.ast = r["ast"]; P.orb = r["orb"]; P.drb = r["drb"]
        P.stl = r["stl"]; P.blk = r["blk"]; P.pf = r["pf"]; P.d_perim = r["d_perim"]; P.d_rim = r["d_rim"]
        P.stamina = r["stamina"]; P.rating = r["rating"]
    tp = tprof[team]
    T.trans = tp["trans"]; T.trans_allow = tp["trans_allow"]
    for z in range(4):
        T.zone_allow[z] = tp["zone_allow"][z]
    adj = params["team_adj"].get(team, {})
    T.off_mult = 1.0 + adj.get("off", 0.0) / (0.8 * lg_ortg)
    T.def_mult = 1.0 + adj.get("def", 0.0) / (0.8 * lg_ortg)
    T.tov_force = tp["tov_force"]; T.orb_mult = 1.0; T.iso = tp["iso"]; T.b2b = 1.0 if b2b else 0.0
    T.depth_bias = 0.0
    return T


def make_gin(home, away, tprof, lg_team, params, crew):
    G = simlib.GIn()
    ph = tprof[home]["pace"] * (1 + params["team_adj"].get(home, {}).get("pace", 0.0))
    pa = tprof[away]["pace"] * (1 + params["team_adj"].get(away, {}).get("pace", 0.0))
    G.pace = ph * pa / lg_team["pace"]
    G.foul_mult = crew["foul_mult"]; G.home_foul_bias = crew["home_foul_bias"]; G.hca = params["hca"]
    for k in ["eff_scale", "tov_scale", "orb_scale", "ft_scale", "three_scale", "rim_scale", "mid_scale",
              "foul_scale", "trans_scale", "pace_scale", "nsf_rate", "blk_base", "steal_share", "b2b_pen",
              "fatigue_pen", "sub_energy_w", "trans_bonus_rim", "trans_bonus_3", "putback_bonus"]:
        setattr(G, k, float(params[k]))
    for z in range(4):
        G.sf_rate[z] = params["sf_rate"][z]; G.and1[z] = params["and1"][z]
    G.min_gamma = float(params["min_gamma"])
    G.rb_k = float(params["rb_k"]); G.env_sd = float(params["env_sd"]); G.pace_sd = float(params["pace_sd"])
    return G


class World:
    """Everything needed to set up games on a given date."""

    def __init__(self, extra_moves=None):
        self.params = load_params()
        self.players = load_players()
        self.moves = list(jload(os.path.join(STATE, "roster_moves.json"), {"moves": []})["moves"]) + list(extra_moves or [])
        for mv in extra_moves or []:
            if mv["pid"] in self.players:
                self.players[mv["pid"]]["team"] = mv["to"]
        self.lg = league_baselines(self.players)
        self.ratings = build_ratings(self.players, self.lg)
        self.teams = load_teams()
        self.tprof, self.lg_team = team_profiles(self.teams, self.players, self.ratings)
        self.games = load_games()
        self.recent = load_recent()
        self.ref_model, self.ref_lg = fit_refs(self.games, self.tprof, self.params.get("ref_adj"))

    def played_on(self, team, date_iso):
        return any(g["date"] == date_iso and team in (g["home"], g["away"]) for g in self.games)

    def setup(self, home, away, date_iso, refs, injuries, override_rot=None):
        prev = (dt.date.fromisoformat(date_iso) - dt.timedelta(days=1)).isoformat()
        b2b_h, b2b_a = self.played_on(home, prev), self.played_on(away, prev)
        if override_rot:
            rot_h, out_h = override_rot[home], []
            rot_a, out_a = override_rot[away], []
        else:
            d0 = dt.date.fromisoformat(date_iso)
            arr = {mv["pid"] for mv in self.moves
                   if "date" in mv and 0 <= (d0 - dt.date.fromisoformat(mv["date"])).days <= 10}
            rot_h, out_h = project_rotation(home, self.ratings, self.players, injuries, self.recent, new_arrivals=arr)
            rot_a, out_a = project_rotation(away, self.ratings, self.players, injuries, self.recent, new_arrivals=arr)
        crew = crew_factors(refs or [], self.ref_model, self.ref_lg)
        lo = self.lg_team["ortg"]
        Th = make_tin(home, rot_h, self.ratings, self.tprof, self.params, b2b_h, lo)
        Ta = make_tin(away, rot_a, self.ratings, self.tprof, self.params, b2b_a, lo)
        G = make_gin(home, away, self.tprof, self.lg_team, self.params, crew)
        meta = dict(home=home, away=away, date=date_iso, b2b_home=b2b_h, b2b_away=b2b_a, crew=crew,
                    refs=refs or [], rot_home=rot_h, rot_away=rot_a, out_home=out_h, out_away=out_a,
                    pace=G.pace * G.pace_scale)
        return Th, Ta, G, meta
