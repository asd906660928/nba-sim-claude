"""
Builds the daily input files from public NBA / ESPN feeds.

    python run.py fetch --date 2026-12-18

writes  data/inputs/slate_20261218.json     (today's games, referee crews, injury report)
        data/inputs/results_20261217.json   (yesterday's finals with team + player box scores and officials)

Needs outbound HTTPS to cdn.nba.com, official.nba.com and site.api.espn.com.  When the machine running the
model has no such access, collect the same two files with collect.js in a browser on nba.com (see README).
"""
import datetime as dt
import html
import json
import os
import re
import urllib.request

from model import INPUTS, jsave

UA = {"User-Agent": "Mozilla/5.0 (compatible; nba-sim/1.0)", "Accept": "application/json,text/html",
      "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com"}
PLAYER_ROW_KEYS = ["pid", "name", "team", "min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                   "ast", "stl", "blk", "tov", "pf", "starter"]


def get(url, as_json=True, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read().decode("utf-8", "replace")
    return json.loads(data) if as_json else data


def iso_minutes(s):
    m = re.match(r"PT(\d+)M([\d.]+)S", s or "")
    return round(int(m.group(1)) + float(m.group(2)) / 60, 1) if m else 0.0


_SCHED = {}


def schedule():
    if "s" not in _SCHED:
        _SCHED["s"] = get("https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json")
    return _SCHED["s"]


def schedule_games(date_iso):
    s = schedule()
    mdY = dt.date.fromisoformat(date_iso).strftime("%m/%d/%Y")
    for d in s["leagueSchedule"]["gameDates"]:
        if d["gameDate"].startswith(mdY):
            return [g for g in d["games"] if g["gameId"][:3] in ("002", "006", "004", "005")]
    return []


def box_to_result(gid):
    b = get(f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{gid}.json")["game"]
    h, a = b["homeTeam"], b["awayTeam"]

    def team_poss(t):
        s = t["statistics"]
        return round(s["fieldGoalsAttempted"] + 0.44 * s["freeThrowsAttempted"] - s["reboundsOffensive"] + s["turnoversTotal"])

    players = []
    for t in (h, a):
        for p in t["players"]:
            if p.get("played") != "1":
                continue
            st = p["statistics"]
            players.append(dict(pid=p["personId"], name=p["name"], team=t["teamTricode"], min=iso_minutes(st["minutes"]),
                                pts=st["points"], fgm=st["fieldGoalsMade"], fga=st["fieldGoalsAttempted"],
                                fg3m=st["threePointersMade"], fg3a=st["threePointersAttempted"], ftm=st["freeThrowsMade"],
                                fta=st["freeThrowsAttempted"], oreb=st["reboundsOffensive"], dreb=st["reboundsDefensive"],
                                ast=st["assists"], stl=st["steals"], blk=st["blocks"], tov=st["turnovers"],
                                pf=st["foulsPersonal"], starter=p.get("starter") == "1"))
    return dict(gid=gid, home=h["teamTricode"], away=a["teamTricode"], hpts=h["score"], apts=a["score"],
                hposs=team_poss(h), aposs=team_poss(a), hfta=h["statistics"]["freeThrowsAttempted"],
                afta=a["statistics"]["freeThrowsAttempted"], hpf=h["statistics"]["foulsPersonal"],
                apf=a["statistics"]["foulsPersonal"], refs=[o["name"] for o in b.get("officials", [])],
                players=players, status=b.get("gameStatus"))


def injuries():
    j = get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries")
    out = []
    for t in j.get("injuries", []):
        for i in t.get("injuries", []):
            ath = i.get("athlete", {})
            status = i.get("status", "")
            note = i.get("shortComment", "") or ""
            low = note.lower()
            if status.lower() in ("day-to-day", "out"):
                for word in ("questionable", "doubtful", "probable", "available", "ruled out", "won't play"):
                    if word in low:
                        status = {"ruled out": "Out", "won't play": "Out"}.get(word, word.capitalize())
                        break
            out.append(dict(team=ath.get("team", {}).get("abbreviation", ""), player=ath.get("displayName", ""),
                            status=status, note=note[:120]))
    return out


TEAM_CITY = {"Atlanta": "ATL", "Boston": "BOS", "Brooklyn": "BKN", "Charlotte": "CHA", "Chicago": "CHI",
             "Cleveland": "CLE", "Dallas": "DAL", "Denver": "DEN", "Detroit": "DET", "Golden State": "GSW",
             "Houston": "HOU", "Indiana": "IND", "LA Clippers": "LAC", "L.A. Clippers": "LAC", "L.A. Lakers": "LAL",
             "LA Lakers": "LAL", "Memphis": "MEM", "Miami": "MIA", "Milwaukee": "MIL", "Minnesota": "MIN",
             "New Orleans": "NOP", "New York": "NYK", "Oklahoma City": "OKC", "Orlando": "ORL", "Philadelphia": "PHI",
             "Phoenix": "PHX", "Portland": "POR", "Sacramento": "SAC", "San Antonio": "SAS", "Toronto": "TOR",
             "Utah": "UTA", "Washington": "WAS"}


def referee_assignments(date_iso):
    """Parse official.nba.com/referee-assignments (posted ~9am ET on game day). Returns {(away, home): [names]}."""
    page = get("https://official.nba.com/referee-assignments/", as_json=False)
    want = dt.date.fromisoformat(date_iso).strftime("%B %-d, %Y")
    if want not in page:
        return {}
    nba_part = page.split("G League")[0]
    out = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", nba_part, flags=re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)]
        if len(cells) < 4 or "@" not in cells[0]:
            continue
        away, home = [x.strip() for x in cells[0].split("@")]
        names = [re.sub(r"\s*\(#\d+\)", "", c).strip() for c in cells[1:4] if c.strip()]
        out[(TEAM_CITY.get(away, away), TEAM_CITY.get(home, home))] = names
    return out


ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
FIX = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHO": "PHX", "BRK": "BKN"}


def _num(s):
    if s is None:
        return None
    s = str(s)
    if s.lower() == "even":
        return 100.0
    try:
        return float(s.lstrip("ouOU"))
    except ValueError:
        return None


def _dk(o):
    if not o or not o.get("pointSpread"):
        return None
    ps, tt, ml = o["pointSpread"], o.get("total") or {}, o.get("moneyline") or {}
    g = lambda d, *ks: _num(__import__("functools").reduce(lambda a, k: (a or {}).get(k), ks, d))
    return dict(book=(o.get("provider") or {}).get("name", "DraftKings"),
                open_spread=g(ps, "home", "open", "line"), spread=g(ps, "home", "close", "line"),
                open_total=g(tt, "over", "open", "line"), total=g(tt, "over", "close", "line"),
                ml_home_open=g(ml, "home", "open", "odds"), ml_home=g(ml, "home", "close", "odds"),
                ml_away_open=g(ml, "away", "open", "odds"), ml_away=g(ml, "away", "close", "odds"),
                spread_odds_home=g(ps, "home", "close", "odds"), spread_odds_away=g(ps, "away", "close", "odds"),
                over_odds=g(tt, "over", "close", "odds"), under_odds=g(tt, "under", "close", "odds"))


def _ev_key(ev):
    c = ev["competitions"][0]["competitors"]
    ab = lambda t: FIX.get(t["team"]["abbreviation"], t["team"]["abbreviation"])
    return f"{ab(next(x for x in c if x['homeAway'] == 'away'))}@{ab(next(x for x in c if x['homeAway'] == 'home'))}"


def odds_today(date_iso, games):
    """DraftKings opening/current lines (ESPN) + the NBA odds feed. For model evaluation only."""
    out = {}
    for ev in get(f"{ESPN}/scoreboard?dates={date_iso.replace('-', '')}").get("events", []):
        o = _dk((ev["competitions"][0].get("odds") or [None])[0])
        if o:
            out[_ev_key(ev)] = o
    try:
        nb = get("https://cdn.nba.com/static/json/liveData/odds/odds_todaysGames.json").get("games", [])
        for g in games:
            x = next((z for z in nb if z.get("gameId") == g["gameId"]), None)
            if not x:
                continue
            mk = lambda n: next(((m.get("books") or [None])[0] for m in x.get("markets", []) if m.get("name") == n), None)
            w, sp = mk("2way"), mk("spread")
            oc = lambda b, t: next((q for q in (b or {}).get("outcomes", []) if q.get("type") == t), {})
            k = f"{g['awayTeam']['teamTricode']}@{g['homeTeam']['teamTricode']}"
            out.setdefault(k, dict(book=""))["nba"] = dict(
                book=(sp or w or {}).get("name", ""), open_spread=_num(oc(sp, "home").get("opening_spread")),
                spread=_num(oc(sp, "home").get("spread")), dec_home_open=_num(oc(w, "home").get("opening_odds")),
                dec_home=_num(oc(w, "home").get("odds")), dec_away_open=_num(oc(w, "away").get("opening_odds")),
                dec_away=_num(oc(w, "away").get("odds")))
    except Exception:  # noqa: BLE001
        pass
    return out


def odds_closing(date_iso):
    out = {}
    for ev in get(f"{ESPN}/scoreboard?dates={date_iso.replace('-', '')}").get("events", []):
        try:
            pc = get(f"{ESPN}/summary?event={ev['id']}").get("pickcenter") or []
            o = _dk(next((p for p in pc if p.get("pointSpread")), pc[0] if pc else None))
        except Exception:  # noqa: BLE001
            o = None
        if o:
            out[_ev_key(ev)] = dict(book=o["book"], open_spread=o["open_spread"], close_spread=o["spread"],
                                    open_total=o["open_total"], close_total=o["total"],
                                    ml_home_open=o["ml_home_open"], ml_home_close=o["ml_home"],
                                    ml_away_open=o["ml_away_open"], ml_away_close=o["ml_away"])
    return out


def postponed(g):
    t = (g.get("gameStatusText") or "").lower()
    return "ppd" in t or "postpon" in t or "cancel" in t


def results_status(y):
    """(n_final, n_scheduled_not_postponed) for date y, from the ESPN scoreboard (updates within minutes)."""
    ev = get(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={y.replace('-', '')}")
    ev = [e for e in ev.get("events", []) if (e.get("status", {}).get("type", {}).get("name") or "") != "STATUS_POSTPONED"]
    done = sum(1 for e in ev if e.get("status", {}).get("type", {}).get("completed"))
    return done, len(ev)


def build_inputs(date_iso, log=print, results=True, slate=True):
    y = (dt.date.fromisoformat(date_iso) - dt.timedelta(days=1)).isoformat()
    if results:
        fetch_results(y, log)
    if slate:
        fetch_slate(date_iso, log)


def fetch_results(y, log=print):
    # the static schedule's status can lag; the box score itself says whether the game is final
    res = []
    for g in schedule_games(y):
        if postponed(g):
            continue
        try:
            r = box_to_result(g["gameId"])
        except Exception as e:  # noqa: BLE001
            log("box fail", g["gameId"], e)
            continue
        if r.pop("status", 3) == 3:
            res.append(r)
    if res:
        try:
            yodds = odds_closing(y)
        except Exception as e:  # noqa: BLE001
            log("closing lines fail", e); yodds = {}
        jsave(os.path.join(INPUTS, f"results_{y.replace('-', '')}.json"), dict(date=y, games=res, odds=yodds))
        log(f"results {y}: {len(res)} games")
    return len(res)


def fetch_slate(date_iso, log=print):
    games = schedule_games(date_iso)
    try:
        refs = referee_assignments(date_iso)
    except Exception as e:  # noqa: BLE001
        log("refs fail", e); refs = {}
    try:
        inj = injuries()
    except Exception as e:  # noqa: BLE001
        log("injuries fail", e); inj = []
    try:
        odds = odds_today(date_iso, games)
    except Exception as e:  # noqa: BLE001
        log("lines fail", e); odds = {}
    slate = dict(date=date_iso, source="cdn.nba.com / official.nba.com / ESPN", games=[
        dict(gid=g["gameId"], home=g["homeTeam"]["teamTricode"], away=g["awayTeam"]["teamTricode"],
             tip_utc=g.get("gameDateTimeUTC"), refs=refs.get((g["awayTeam"]["teamTricode"], g["homeTeam"]["teamTricode"]), []))
        for g in games], injuries=inj, roster_moves=[], odds=odds)
    jsave(os.path.join(INPUTS, f"slate_{date_iso.replace('-', '')}.json"), slate)
    log(f"slate {date_iso}: {len(games)} games, refs for {len(refs)}, {len(inj)} injury rows, lines for {len(odds)}")
    return slate
