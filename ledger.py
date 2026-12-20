"""
Two ledgers, both settled automatically after each day's results:

* bets.json     - the user's own bets, as reported in chat (fixed stakes of $5 or $10)
* paper ledger  - the model's lean against the line that was available when the prediction was made,
                  a virtual $5 per pick, settled at the recorded juice (-110 when unknown)

A ledger is a record of what happened. It is not a recommendation.
"""
import datetime as dt
import math
import os

from model import INPUTS, STATE, jload, jsave, norm_team

BETS = os.path.join(STATE, "bets.json")
PAPER_STAKE = 5.0
ALLOWED_STAKES = (5.0, 10.0)


# ------------------------------------------------------------------ odds helpers
def to_american(odds):
    """Accept American (-110, +150) or decimal (1.91) odds; return American as float."""
    o = float(odds)
    if 1.0 < o < 20.0:  # decimal
        return round((o - 1.0) * 100.0, 1) if o >= 2.0 else round(-100.0 / (o - 1.0), 1)
    return o


def profit_per_unit(american):
    a = float(american)
    return a / 100.0 if a > 0 else 100.0 / -a


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def grade(market, pick, line, hpts, apts):
    """Returns 'win' | 'loss' | 'push'. line: for spread, the handicap on the picked side (e.g. -4.5)."""
    if market == "spread":
        m = (hpts - apts) if pick == "home" else (apts - hpts)
        v = m + float(line)
    elif market == "total":
        v = (hpts + apts - float(line)) * (1 if pick == "over" else -1)
    elif market == "ml":
        v = (hpts - apts) if pick == "home" else (apts - hpts)
    else:
        raise ValueError(market)
    return "push" if abs(v) < 1e-9 else ("win" if v > 0 else "loss")


def net_of(result, stake, american):
    if result == "win":
        return round(stake * profit_per_unit(american), 2)
    if result == "loss":
        return -round(stake, 2)
    return 0.0


def summarize(rows):
    """rows: dicts with result in win/loss/push/pending, stake, net."""
    done = [r for r in rows if r.get("result") in ("win", "loss", "push")]
    w = sum(r["result"] == "win" for r in done)
    l = sum(r["result"] == "loss" for r in done)
    p = sum(r["result"] == "push" for r in done)
    staked = round(sum(r["stake"] for r in done), 2)
    net = round(sum(r["net"] for r in done), 2)
    lo, hi = wilson(w, w + l)
    return dict(n=len(done), w=w, l=l, p=p, pending=len(rows) - len(done),
                hit=round(w / (w + l), 3) if w + l else None, ci_lo=lo, ci_hi=hi,
                staked=staked, net=net, roi=round(net / staked, 4) if staked else None)


# ------------------------------------------------------------------ results lookup
def results_by_key():
    """{(date, AWAY@HOME): (hpts, apts)} from the stored results and any results_*.json inputs."""
    out = {}
    for g in jload(os.path.join(STATE, "results_games.json"), {"games": []})["games"]:
        if g.get("date"):
            out[(g["date"], f"{g['away']}@{g['home']}")] = (g["hpts"], g["apts"])
    if os.path.isdir(INPUTS):
        for fn in sorted(os.listdir(INPUTS)):
            if fn.startswith("results_") and fn.endswith(".json"):
                r = jload(os.path.join(INPUTS, fn), {})
                for g in r.get("games", []):
                    if g.get("hpts") is None:
                        continue
                    k = f"{norm_team(g['away'])}@{norm_team(g['home'])}"
                    out[(r.get("date"), k)] = (g["hpts"], g["apts"])
    return out


# ------------------------------------------------------------------ user bets
def load_bets():
    return jload(BETS, {"bets": []})


def add_bet(date, game, market, pick, line=None, odds=None, stake=5.0, book="", note="", force=False):
    market = {"spread": "spread", "让分": "spread", "total": "total", "大小分": "total", "ml": "ml",
              "moneyline": "ml", "独赢": "ml"}.get(market.lower() if market.isascii() else market, market)
    if market not in ("spread", "total", "ml"):
        raise ValueError("market must be spread / total / ml")
    away, home = [norm_team(x) for x in game.upper().split("@")]
    pick = pick.lower()
    if pick in (away.lower(), "a", "客", "客队"):
        pick = "away"
    elif pick in (home.lower(), "h", "主", "主队"):
        pick = "home"
    elif pick in ("o", "大", "大分"):
        pick = "over"
    elif pick in ("u", "小", "小分"):
        pick = "under"
    if market in ("spread", "ml") and pick not in ("home", "away"):
        raise ValueError("pick must be home/away (or the team code) for spread and moneyline")
    if market == "total" and pick not in ("over", "under"):
        raise ValueError("pick must be over/under for totals")
    if market != "ml" and line is None:
        raise ValueError("line is required for spread and total bets")
    if market == "ml" and odds is None:
        raise ValueError("odds are required for moneyline bets")
    stake = float(stake)
    if stake not in ALLOWED_STAKES and not force:
        raise ValueError("stake must be 5 or 10 (use --force for another amount)")
    am = to_american(odds) if odds is not None else -110.0
    B = load_bets()
    bid = max([b["id"] for b in B["bets"]] + [0]) + 1
    b = dict(id=bid, date=date, game=f"{away}@{home}", market=market, pick=pick,
             line=None if line is None else float(line), odds=am, stake=stake, book=book, note=note,
             result="pending", net=0.0, added_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    B["bets"].append(b)
    settle(B)
    jsave(BETS, B)
    return b


def remove_bet(bid):
    B = load_bets()
    n0 = len(B["bets"])
    B["bets"] = [b for b in B["bets"] if b["id"] != int(bid)]
    jsave(BETS, B)
    return n0 - len(B["bets"])


def settle(B=None, log=None):
    save = B is None
    B = B or load_bets()
    res = results_by_key()
    n = 0
    for b in B["bets"]:
        if b["result"] != "pending":
            continue
        r = res.get((b["date"], b["game"]))
        if not r:
            continue
        b["result"] = grade(b["market"], b["pick"], b.get("line"), *r)
        b["net"] = net_of(b["result"], b["stake"], b["odds"])
        b["final"] = f"{r[1]}-{r[0]}"
        n += 1
    if save:
        jsave(BETS, B)
    if log and n:
        log(f"bets settled: {n}")
    return n


def bets_summary(B=None):
    B = B or load_bets()
    rows = B["bets"]
    months = {}
    for b in rows:
        months.setdefault(b["date"][:7], []).append(b)
    return dict(all=summarize(rows), months={m: summarize(v) for m, v in sorted(months.items())},
                by_market={k: summarize([b for b in rows if b["market"] == k]) for k in ("spread", "total", "ml")})


# ------------------------------------------------------------------ paper ledger
def paper_picks(pred, hpts, apts):
    """pred: logged prediction (with 'market' captured at prediction time). Returns settled picks."""
    mk = pred.get("market") or {}
    out = []
    sp, tt = mk.get("spread"), mk.get("total")
    if sp is not None:
        edge = pred["margin"] + sp          # >0: model likes the home side vs this line
        if abs(edge) > 1e-9:
            pick = "home" if edge > 0 else "away"
            line = sp if pick == "home" else -sp
            odds = mk.get("spread_odds_home" if pick == "home" else "spread_odds_away") or -110.0
            r = grade("spread", pick, line, hpts, apts)
            out.append(dict(market="spread", pick=pick, line=line, odds=odds, edge=round(abs(edge), 1),
                            result=r, stake=PAPER_STAKE, net=net_of(r, PAPER_STAKE, odds)))
    if tt is not None:
        edge = pred["total"] - tt
        if abs(edge) > 1e-9:
            pick = "over" if edge > 0 else "under"
            odds = mk.get("over_odds" if pick == "over" else "under_odds") or -110.0
            r = grade("total", pick, tt, hpts, apts)
            out.append(dict(market="total", pick=pick, line=tt, odds=odds, edge=round(abs(edge), 1),
                            result=r, stake=PAPER_STAKE, net=net_of(r, PAPER_STAKE, odds)))
    return out


def paper_summary(games):
    """games: calibration rows that carry 'paper' lists."""
    rows = []
    for g in games:
        for p in g.get("paper") or []:
            rows.append(dict(p, date=g.get("date"), game=f"{g['away']}@{g['home']}", actual=g.get("actual")))
    sel = lambda m, e: [r for r in rows if r["market"] == m and r["edge"] >= e]
    return dict(spread=summarize(sel("spread", 0)), spread_3=summarize(sel("spread", 3)),
                total=summarize(sel("total", 0)), total_4=summarize(sel("total", 4)),
                all=summarize(rows), rows=rows[-200:])
