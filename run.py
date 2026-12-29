#!/usr/bin/env python3
"""
NBA 比赛模拟模型 - command line.

  python run.py init                      # first-time calibration + backtest (uses data/raw)
  python run.py predict --date 2026-12-17 # simulate the slate in data/inputs/slate_YYYYMMDD.json
  python run.py results --date 2026-12-17 # ingest data/inputs/results_YYYYMMDD.json, calibrate, iterate
  python run.py export                    # write dashboard JSON (out/dashboard/*.json)
  python run.py fetch --date 2026-12-17   # (needs network) build slate/results inputs from NBA/ESPN feeds
"""
import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import calibrate as CAL
import market as MK
import ledger as LG  # noqa: E402
from model import (INPUTS, STATE, TEAM_CN, World, coach_profile, find_player, jload, jsave,  # noqa: E402
                   load_params, norm_name, norm_team)
from predict import simulate_game  # noqa: E402

OUT = os.path.join(ROOT, "out")


def ymd(d):
    return d.replace("-", "")


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ init
def cmd_init(args):
    W = World()
    log("== global calibration")
    tgt, sim = CAL.global_calibrate(W, iters=args.iters, nsim=6, log=log)
    log("== team calibration")
    CAL.team_calibrate(W, passes=2, nsim=10, log=log)
    log("== backtest (recent games, players who actually played)")
    rows, mae_min = CAL.backtest(W, nsim=args.nsim, log=log)
    m1 = CAL.metrics(rows, 1.0)
    T = CAL.fit_temperature(rows, prior=1.0, prior_n=40)
    W.params["temperature"] = T
    W.params["temperature_prior"] = T
    m2 = CAL.metrics(rows, T)
    log(f"  games={m1.get('n')} acc={m1.get('accuracy'):.3f} brier={m1.get('brier'):.4f} logloss(T=1)={m1.get('logloss'):.4f}"
        f" -> T={T:.2f} logloss={m2.get('logloss'):.4f}; margin MAE={m1.get('margin_mae'):.2f} total MAE={m1.get('total_mae'):.2f}"
        f" minutes MAE={mae_min:.2f}")
    W.params["history"].append(dict(ts=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), event="init",
                                    targets=tgt, sim=sim, backtest=m2, temperature=T, minutes_mae=mae_min))
    jsave(os.path.join(STATE, "params.json"), W.params)
    jsave(os.path.join(STATE, "backtest.json"), dict(rows=rows, metrics_T1=m1, metrics=m2, temperature=T,
                                                    minutes_mae=mae_min, note="样本内回测：能力值已包含这些比赛的数据，结果偏乐观"))
    log("saved params + backtest")
    cmd_market_backtest(args)


def cmd_bet(args):
    if args.action == "add":
        b = LG.add_bet(args.date, args.game, args.market, args.pick, line=args.line, odds=args.odds,
                       stake=args.stake, book=args.book or "", note=args.note or "", force=args.force)
        log("added", json.dumps(b, ensure_ascii=False))
    elif args.action == "remove":
        log("removed", LG.remove_bet(args.id))
    elif args.action == "settle":
        LG.settle(log=log)
    B = LG.load_bets()
    for b in B["bets"][-15:]:
        log(f"#{b['id']} {b['date']} {b['game']} {b['market']} {b['pick']} {b.get('line')} @{b['odds']:+g} "
            f"${b['stake']:g} -> {b['result']} {b['net']:+.2f}")
    s = LG.bets_summary(B)["all"]
    log(f"total: {s['w']}-{s['l']}-{s['p']} pending {s['pending']}, staked ${s['staked']}, net ${s['net']:+.2f}")


def cmd_market_backtest(args):
    bt = jload(os.path.join(STATE, "backtest.json"))
    if not bt:
        sys.exit("run init first")
    P = load_params()
    rows, met, (wm, wt, n) = CAL.market_backtest(bt["rows"], log=log)
    bt["market"] = dict(metrics=met, rows=rows, w_margin_insample=wm, w_total_insample=wt,
                        note="样本内：模型能力值和球队修正都已包含这些比赛，对模型有利；盘口为 DraftKings 初盘/收盘（ESPN）")
    jsave(os.path.join(STATE, "backtest.json"), bt)
    # the in-sample fit flatters the model, so the starting weights stay at a conservative prior (0.35)
    # and move only with live, out-of-sample games
    for k in ("blend_w_margin", "blend_w_total"):
        P.setdefault(k + "_prior", 0.35)
        P.setdefault(k, 0.35)
    jsave(os.path.join(STATE, "params.json"), P)
    log(f"in-sample weights margin={wm:.2f} total={wt:.2f} (n={n}); using prior "
        f"{P['blend_w_margin']:.2f}/{P['blend_w_total']:.2f}")


# --------------------------------------------------------------- predict
def merge_roster_moves(moves):
    path = os.path.join(STATE, "roster_moves.json")
    cur = jload(path, {"moves": []})
    have = {(m["pid"], m["to"]) for m in cur["moves"]}
    for m in moves or []:
        if (m["pid"], m["to"]) not in have:
            cur["moves"].append(m)
    jsave(path, cur)


def lock_started(plog, now=None):
    """Freeze every logged prediction whose game has tipped off: later runs may never overwrite it."""
    now = now or dt.datetime.now(dt.timezone.utc)
    n = 0
    for day in plog.get("dates", {}).values():
        for p in day.values():
            tip = p.get("tip_utc")
            if not p.get("locked") and tip and dt.datetime.fromisoformat(tip.replace("Z", "+00:00")) <= now:
                p["locked"] = True
                p["locked_utc"] = now.isoformat(timespec="seconds")
                n += 1
    return n


def cmd_predict(args):
    slate = jload(os.path.join(INPUTS, f"slate_{ymd(args.date)}.json"))
    if not slate:
        sys.exit(f"missing {INPUTS}/slate_{ymd(args.date)}.json")
    slate = normalize_slate(slate)
    if not slate.get("games"):
        log(f"no games on {args.date}")
        return
    merge_roster_moves(slate.get("roster_moves"))
    W = World(slate.get("roster_moves"))
    now = dt.datetime.now(dt.timezone.utc)
    preds = []
    plog = jload(os.path.join(STATE, "prediction_log.json"), {"dates": {}})
    lock_started(plog, now)
    prev_day = plog["dates"].get(args.date, {})
    run_type = getattr(args, "run_type", None) or "manual"
    bt = jload(os.path.join(STATE, "backtest.json"), {})
    hist_rows = MK.history_rows((bt.get("market") or {}).get("rows"),
                                jload(os.path.join(STATE, "calib_games.json"), {"games": []})["games"])
    base_rates = MK.move_base_rates(hist_rows, 1.0)
    only = set((getattr(args, "only", None) or "").replace(" ", "").split(",")) - {""}
    for k, g in enumerate(slate["games"]):
        if only and f"{g['away']}@{g['home']}" not in only:
            continue
        tip = g.get("tip_utc")
        logged = prev_day.get(f"{g['away']}@{g['home']}")
        started = bool(tip) and dt.datetime.fromisoformat(tip.replace("Z", "+00:00")) <= now
        if logged and (logged.get("locked") or started) and not getattr(args, "force", False):
            log(f"skip {g['away']}@{g['home']} (prediction locked at tip-off)")
            continue
        if started and not args.include_started:
            log(f"skip {g['away']}@{g['home']} (already started)")
            continue
        t0 = time.time()
        odds = (slate.get("odds") or {}).get(f"{g['away']}@{g['home']}")
        res = simulate_game(W, g["home"], g["away"], args.date, g.get("refs") or [], slate.get("injuries", []),
                            nsim=args.nsim, seed=int(ymd(args.date)) * 10 + k, odds=odds)
        res["gid"] = g.get("gid")
        res["tip_utc"] = tip
        if res.get("market"):
            pv = prev_day.get(f"{g['away']}@{g['home']}")
            prev = dict(model_margin=pv.get("margin"), spread=(pv.get("market") or {}).get("spread"),
                        created_utc=pv.get("created_utc")) if pv else None
            res["movement"] = MK.movement(res["market"], res["margin"], res["total"], res["home_cn"], res["away_cn"], prev)
        res["model_version"] = W.params.get("version", 1)
        res["run_type"] = run_type
        res["created_utc"] = now.isoformat(timespec="seconds")
        res["coach_home"] = coach_profile(W.tprof[g["home"]], W.lg_team)
        res["coach_away"] = coach_profile(W.tprof[g["away"]], W.lg_team)
        preds.append(res)
        msg = (f"{g['away']}@{g['home']}: model {res['mean_away']:.1f}-{res['mean_home']:.1f} P(home)={res['p_home']:.3f}"
               f" margin={res['margin']:+.1f} total={res['total']:.1f}")
        if res.get("market"):
            m, b = res["market"], res["blend"]
            msg += (f" | open {m['open_spread']}/{m['open_total']} now {m['spread']}/{m['total']}"
                    f" | blend {b['mean_away']:.1f}-{b['mean_home']:.1f} P(home)={b['p_home']:.3f}"
                    f" cover(open)={b.get('p_cover_open')} over(open)={b.get('p_over_open')}")
        log(msg + f" ({time.time() - t0:.1f}s)")
    os.makedirs(OUT, exist_ok=True)
    # keep games predicted earlier today (already tipped off now) in the day's file
    old = (jload(os.path.join(OUT, f"predictions_{ymd(args.date)}.json"))
           or jload(os.path.join(ROOT, "site", "data", f"pred_{ymd(args.date)}.json")) or {"games": []})
    have = {(p["away"], p["home"]) for p in preds}
    keep = [p for p in old.get("games", []) if (p["away"], p["home"]) not in have]
    order = {(g["away"], g["home"]): i for i, g in enumerate(slate["games"])}
    allp = sorted(keep + preds, key=lambda p: order.get((p["away"], p["home"]), 99))
    jsave(os.path.join(OUT, f"predictions_{ymd(args.date)}.json"),
          dict(date=args.date, games=allp, move_base_rates=base_rates))
    # prediction log (latest prediction per game wins; earlier versions kept in 'revisions')
    day = plog["dates"].setdefault(args.date, {})
    for p in preds:
        key = f"{p['away']}@{p['home']}"
        slim = {k: p[k] for k in ["home", "away", "mean_home", "mean_away", "margin", "total", "p_home",
                                  "p_home_raw", "pace", "team_stats", "sd_margin", "model_version", "created_utc", "gid"]}
        slim["tip_utc"] = p.get("tip_utc")
        slim["run_type"] = p.get("run_type")
        slim["locked"] = False
        if p.get("market"):
            m, b, vm = p["market"], p["blend"], p.get("vs_market", {})
            slim["market"] = {k: m.get(k) for k in ("open_spread", "spread", "open_total", "total", "p_home_open", "p_home",
                                                   "spread_odds_home", "spread_odds_away", "over_odds", "under_odds")
                              if m.get(k) is not None}
            if p.get("movement"):
                slim["movement"] = {k: v for k, v in p["movement"].items() if k != "notes"}
            slim["blend"] = {k: b.get(k) for k in ("mean_home", "mean_away", "margin", "total", "p_home",
                                                   "p_cover_open", "p_over_open", "p_cover_cur", "p_over_cur",
                                                   "w_margin", "w_total")}
            slim["vs_market"] = vm
        if key in day:
            day[key].setdefault("revisions", []).append({k: day[key].get(k) for k in ("mean_home", "mean_away", "p_home", "created_utc", "run_type")}
                                                        | {"spread": (day[key].get("market") or {}).get("spread"),
                                                           "total_line": (day[key].get("market") or {}).get("total")})
            slim["revisions"] = day[key]["revisions"]
        day[key] = slim
    jsave(os.path.join(STATE, "prediction_log.json"), plog)


# --------------------------------------------------------------- results
EWMA_KEYS = [("lgp", None), ("lgs", "starter"), ("lmin", "min"), ("lpts", "pts"), ("lfga", "fga"), ("lfta", "fta"),
             ("ltov", "tov"), ("l3a", "fg3a"), ("l3m", "fg3m")]


def apply_box_updates(W, games):
    """Season totals += box score; L10 fields decay like a 10-game window."""
    path = os.path.join(STATE, "player_updates.json")
    upd = jload(path, {"players": {}})
    n_upd = 0
    for g in games:
        for row in g.get("players", []):
            if row.get("min", 0) <= 0:
                continue
            team = row.get("team")
            pid = row.get("pid")
            r = W.ratings.get(pid) if pid else None
            if r is None:
                r = find_player(W.ratings, row["name"], team)
            if r is None:
                continue
            pid = r["pid"]
            p = W.players[pid]
            u = upd["players"].setdefault(str(pid), {"name": r["name"], "team": team, "pos": r["pos"], "add": {}, "set": {}})
            add = u["add"]
            fg2a = row["fga"] - row["fg3a"]; fg2m = row["fgm"] - row["fg3m"]
            ra_share = p["ra_a"] / max(p["ra_a"] + p["j2_a"], 1) if p["ra_a"] + p["j2_a"] > 0 else 0.5
            ra_pct = p["ra_m"] / max(p["ra_a"], 1) if p["ra_a"] > 0 else 0.65
            ra_a = fg2a * ra_share
            ra_m = min(fg2m, ra_a * ra_pct * (fg2m / max(fg2a, 1)) / max((p["ra_m"] + p["j2_m"]) / max(p["ra_a"] + p["j2_a"], 1), 0.3)) if fg2a else 0
            c3_share = p["c3_a"] / max(p["c3_a"] + p["ab_a"], 1) if p["c3_a"] + p["ab_a"] > 0 else 0.3
            inc = dict(gp=1, gs=1 if row.get("starter") else 0, min=row["min"], ra_a=ra_a, ra_m=ra_m, j2_a=fg2a - ra_a,
                       j2_m=fg2m - ra_m, c3_a=row["fg3a"] * c3_share, c3_m=row["fg3m"] * c3_share,
                       ab_a=row["fg3a"] * (1 - c3_share), ab_m=row["fg3m"] * (1 - c3_share), ftm=row["ftm"],
                       fta=row["fta"], oreb=row["oreb"], dreb=row["dreb"], ast=row["ast"], tov=row["tov"],
                       stl=row["stl"], blk=row["blk"], pf=row["pf"], poss=row["min"] * 2.08)
            for k, v in inc.items():
                add[k] = add.get(k, 0.0) + v
            cur = {k: u["set"].get(k, p.get(k, 0.0)) for k, _ in EWMA_KEYS}
            for k, src in EWMA_KEYS:
                val = 1.0 if src is None else (1.0 if (src == "starter" and row.get("starter")) else
                                               (0.0 if src == "starter" else row.get(src, 0.0)))
                u["set"][k] = cur[k] * 0.9 + val
            u["team"] = team or u.get("team")
            n_upd += 1
    jsave(path, upd)
    return n_upd


PLAYER_ROW_KEYS = ["pid", "name", "team", "min", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                   "ast", "stl", "blk", "tov", "pf", "starter"]


def normalize_results(res):
    for g in res.get("games", []):
        g["home"], g["away"] = norm_team(g["home"]), norm_team(g["away"])
        g["players"] = [dict(zip(PLAYER_ROW_KEYS, r)) if isinstance(r, list) else r for r in g.get("players", [])]
        for p in g["players"]:
            p["team"] = norm_team(p.get("team"))
    odds = {"@".join(norm_team(x) for x in k.split("@")): v for k, v in (res.get("odds") or {}).items() if "@" in k}
    res["odds"] = odds
    for g in res.get("games", []):
        o = odds.get(f"{g['away']}@{g['home']}")
        if o:
            for k in ("open_spread", "close_spread", "open_total", "close_total"):
                if o.get(k) is not None:
                    g.setdefault(k, o[k])
    return res


def normalize_slate(sl):
    for g in sl.get("games", []):
        g["home"], g["away"] = norm_team(g["home"]), norm_team(g["away"])
    for it in sl.get("injuries", []):
        it["team"] = norm_team(it.get("team"))
    for mv in sl.get("roster_moves", []):
        mv["to"] = norm_team(mv.get("to"))
    if sl.get("odds"):
        sl["odds"] = {"@".join(norm_team(x) for x in k.split("@")): v for k, v in sl["odds"].items() if "@" in k}
    return sl


def cmd_split(args):
    """Split the {slate, results} JSON produced by collect.js into the two input files."""
    with open(args.file, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, str):
        raw = json.loads(raw)
    sl, rs = raw.get("slate"), raw.get("results")
    if sl:
        if args.refs:
            refs = json.loads(args.refs)
            for g in sl["games"]:
                g["refs"] = refs.get(f"{g['away']}@{g['home']}", g.get("refs", []))
        jsave(os.path.join(INPUTS, f"slate_{ymd(sl['date'])}.json"), normalize_slate(sl))
        log("slate", sl["date"], len(sl["games"]), "games")
    if rs and rs.get("games"):
        jsave(os.path.join(INPUTS, f"results_{ymd(rs['date'])}.json"), normalize_results(rs))
        log("results", rs["date"], len(rs["games"]), "games")


def append_lines_hist(date_iso, odds):
    """Keep data/raw/lines_hist.csv growing with each day's opening/closing lines (benchmark data)."""
    path = os.path.join(ROOT, "data", "raw", "lines_hist.csv")
    have = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for ln in f.read().splitlines()[1:]:
                p = ln.split("|")
                if len(p) > 1:
                    have.add((p[0], p[1]))
    d = ymd(date_iso)
    cols = ("open_spread", "close_spread", "open_total", "close_total", "ml_home_open", "ml_home_close",
            "ml_away_open", "ml_away_close")
    fmt = lambda v: "" if v is None else (f"{v:g}" if isinstance(v, (int, float)) else str(v))
    new = [f"{d}|{k}|" + "|".join(fmt(o.get(c)) for c in cols) for k, o in sorted(odds.items())
           if (d, k) not in have and o.get("open_spread") is not None]
    if new:
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(new) + "\n")
        log(f"lines_hist: +{len(new)} games")


def cmd_results(args):
    res = jload(os.path.join(INPUTS, f"results_{ymd(args.date)}.json"))
    if not res:
        sys.exit(f"missing {INPUTS}/results_{ymd(args.date)}.json")
    res = normalize_results(res)
    append_lines_hist(args.date, res.get("odds") or {})
    LG.settle(log=log)
    meta_path = os.path.join(STATE, "meta.json")
    meta = jload(meta_path, {})
    if args.date in meta.get("results_applied", []) and not args.force:
        log(f"results for {args.date} were already applied: skipped (use --force to apply again)")
        return
    plog = jload(os.path.join(STATE, "prediction_log.json"), {"dates": {}})
    if lock_started(plog):
        jsave(os.path.join(STATE, "prediction_log.json"), plog)
    preds = list(plog["dates"].get(args.date, {}).values())
    W = World()
    rec = CAL.update_after_results(W, preds, res["games"], log=log, date=args.date)
    # store results for schedule / refs / back-to-back logic
    rg = jload(os.path.join(STATE, "results_games.json"), {"games": []})
    have = {(g["date"], g["home"]) for g in rg["games"]}
    for g in res["games"]:
        if (args.date, g["home"]) in have:
            continue
        rg["games"].append(dict(gid=g.get("gid", ""), date=args.date, home=g["home"], away=g["away"], hpts=g["hpts"],
                                apts=g["apts"], hposs=g.get("hposs", 100), aposs=g.get("aposs", 100),
                                hfta=g.get("hfta", 22), afta=g.get("afta", 22), hpf=g.get("hpf", 20),
                                apf=g.get("apf", 20), refs=g.get("refs", [])))
    jsave(os.path.join(STATE, "results_games.json"), rg)
    # participation (for starters / minutes) and player box updates; skip dates already inside the raw snapshot
    raw_through = jload(os.path.join(STATE, "meta.json"), {}).get("raw_through", "")
    if args.date <= raw_through:
        log(f"{args.date} is already in the raw season snapshot (through {raw_through}): box scores not re-applied")
        for g in res["games"]:
            g["players"] = []
    part = jload(os.path.join(STATE, "recent_participation.json"), {"games": []})
    for g in res["games"]:
        if not g.get("players"):
            continue
        side = {"home": [], "away": []}
        for row in g["players"]:
            r = W.ratings.get(row.get("pid")) or find_player(W.ratings, row["name"], row.get("team"))
            if r is None or row.get("min", 0) <= 0:
                continue
            key = "home" if row.get("team") == g["home"] else "away"
            side[key].append([r["pid"], row["min"], bool(row.get("starter"))])
        part["games"].append(dict(gid=g.get("gid", f"{args.date}{g['home']}"), date=args.date, **side))
    part["games"] = part["games"][-160:]
    jsave(os.path.join(STATE, "recent_participation.json"), part)
    # players who appeared for a different team than on file -> roster move (trades, signings)
    mv = jload(os.path.join(STATE, "roster_moves.json"), {"moves": []})
    known = {(m_["pid"], m_["to"]) for m_ in mv["moves"]}
    for g in res["games"]:
        for row in g.get("players", []):
            pid, team = row.get("pid"), row.get("team")
            if pid in W.players and team and W.players[pid]["team"] != team and (pid, team) not in known:
                mv["moves"].append(dict(pid=pid, player=row.get("name", ""), to=team, date=args.date, note="box score"))
                known.add((pid, team))
                W.players[pid]["team"] = team
                log(f"roster move detected: {row.get('name')} -> {team}")
    jsave(os.path.join(STATE, "roster_moves.json"), mv)
    n = apply_box_updates(W, res["games"])
    W.params["history"].append(dict(ts=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), event="results",
                                    date=args.date, day=rec["day"], cumulative=rec["cumulative"], params=rec["params"],
                                    player_rows=n))
    W.params["history"] = W.params["history"][-400:]
    jsave(os.path.join(STATE, "params.json"), W.params)
    meta = jload(meta_path, {})
    meta["results_applied"] = sorted(set(meta.get("results_applied", []) + [args.date]))[-400:]
    jsave(meta_path, meta)
    if rec["games"]:
        clog = jload(os.path.join(STATE, "calibration_log.json"), {"days": []})
        clog["days"] = [d for d in clog["days"] if d["date"] != args.date]
        clog["days"].append(dict(date=args.date, **rec, player_rows=n))
        jsave(os.path.join(STATE, "calibration_log.json"), clog)
    else:
        log("no logged predictions for these games: results stored, no calibration step")
    log(json.dumps(dict(day=rec["day"], cumulative=rec["cumulative"], params=rec["params"]), ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- export
def cmd_export(args):
    """Write the dashboard data files (site/data/*.json) read by index.html."""
    import glob
    W = World(jload(os.path.join(STATE, "roster_moves.json"), {"moves": []})["moves"])
    d = os.path.join(ROOT, "site", "data")
    os.makedirs(d, exist_ok=True)
    prow = []
    for r in sorted(W.ratings.values(), key=lambda r: -r["rating"]):
        p = W.players[r["pid"]]
        if p["min"] < 30:
            continue
        g = r["grades"]
        prow.append([r["name"], r["team"], r["pos"], int(r["age"]), int(p["gp"]), round(r["mpg"], 1),
                     round(r["ppg"], 1), round(r["rpg"], 1), round(r["apg"], 1), round(r["ts"] * 100, 1),
                     g["overall"], g["inside"], g["mid"], g["three"], g["ft"], g["playmaking"], g["ball_security"],
                     g["oreb"], g["dreb"], g["steal"], g["block"], g["perim_def"], g["rim_protect"], g["draw_foul"],
                     g["usage"], g["stamina"], round(r["form"] * 100, 1)])
    jsave(os.path.join(d, "players.json"), compact=True, obj=dict(
        cols=["球员", "球队", "位置", "年龄", "场次", "分钟", "得分", "篮板", "助攻", "TS%", "综合", "内线终结", "中投",
              "三分", "罚球", "组织", "控球", "前板", "后板", "抢断", "盖帽", "外线防守", "护框", "造犯规", "球权",
              "体能", "状态%"], rows=prow))
    trow = []
    for ab, tp in sorted(W.tprof.items(), key=lambda kv: -(kv[1]["ortg"] - kv[1]["drtg"])):
        cp = coach_profile(tp, W.lg_team)
        adj = W.params["team_adj"].get(ab, {})
        trow.append(dict(abbr=ab, cn=TEAM_CN[ab], coach=tp["coach"], w=tp["w"], l=tp["l"], pace=round(tp["pace"], 1),
                         ortg=tp["ortg"], drtg=tp["drtg"], net=round(tp["ortg"] - tp["drtg"], 1), tags=cp["tags"],
                         depth=cp["depth"], style={k: [round(v["freq"] * 100, 1), round(v["ppp"], 2), v["rank"]]
                                                    for k, v in tp["style"].items()},
                         adj_off=round(adj.get("off", 0.0), 2), adj_def=round(adj.get("def", 0.0), 2),
                         opp_ra=round(tp["opp_ra_freq"] * 100, 1), opp_3=round(tp["opp_3_freq"] * 100, 1),
                         tov_force=round(tp["tov_force"], 2)))
    jsave(os.path.join(d, "teams.json"), dict(teams=trow), compact=True)
    rrow = [dict(name=nm, n=r["n"], fta=round(r["fta"], 2), pf=round(r["pf"], 2), home=round(r["home_diff"], 2))
            for nm, r in sorted(W.ref_model.items(), key=lambda kv: -kv[1]["fta"]) if r["n"] >= 3]
    jsave(os.path.join(d, "refs.json"), dict(lg={k: round(v, 2) for k, v in W.ref_lg.items()}, refs=rrow), compact=True)
    # predictions per date (full file only for dates predicted on this machine) + incremental day index
    clog = jload(os.path.join(STATE, "calibration_log.json"), {"days": []})
    actual = {}
    for day in clog["days"]:
        for g in day["games"]:
            actual[(day["date"], g["away"], g["home"])] = g
    days_path = os.path.join(d, "days.json")
    by_date = {x["date"]: x for x in jload(days_path, {"days": []})["days"]}
    for f in sorted(glob.glob(os.path.join(OUT, "predictions_*.json"))):
        pr = jload(f)
        jsave(os.path.join(d, os.path.basename(f).replace("predictions_", "pred_")), pr, compact=True)
        old = {(x["away"], x["home"]): x for x in by_date.get(pr["date"], {}).get("games", [])}
        items = []
        for g in pr["games"]:
            o = old.get((g["away"], g["home"]), {})
            mk, bl = g.get("market") or {}, g.get("blend") or {}
            items.append(dict(home=g["home"], away=g["away"], home_cn=g["home_cn"], away_cn=g["away_cn"],
                              p_home=g["p_home"], mean_home=g["mean_home"], mean_away=g["mean_away"],
                              margin=g["margin"], total=g["total"], tip_utc=g.get("tip_utc"),
                              open_spread=mk.get("open_spread"), spread=mk.get("spread"),
                              open_total=mk.get("open_total"), mkt_total=mk.get("total"),
                              b_home=bl.get("mean_home"), b_away=bl.get("mean_away"), b_p=bl.get("p_home"),
                              actual=o.get("actual"), correct=o.get("correct")))
        by_date[pr["date"]] = dict(date=pr["date"], games=items)
    for dte, day in by_date.items():
        for it in day["games"]:
            a = actual.get((dte, it["away"], it["home"]))
            if a:
                it["actual"], it["correct"] = a["actual"], a["correct"]
    jsave(days_path, dict(days=[by_date[k] for k in sorted(by_date)]), compact=True)
    P = load_params()
    bt = jload(os.path.join(STATE, "backtest.json"), {})
    jsave(os.path.join(d, "model.json"), compact=True, obj=dict(
        version=P.get("version"), params={k: round(P[k], 4) for k in ["eff_scale", "pace_scale", "tov_scale", "orb_scale",
                                                                      "foul_scale", "three_scale", "rim_scale", "hca",
                                                                      "temperature", "min_gamma"]},
        backtest=dict(metrics=bt.get("metrics"), minutes_mae=bt.get("minutes_mae"), note=bt.get("note"),
                      rows=bt.get("rows", []), market=(bt.get("market") or {}).get("metrics"),
                      market_rows=(bt.get("market") or {}).get("rows", []), market_note=(bt.get("market") or {}).get("note")),
        blend=dict(w_margin=P.get("blend_w_margin"), w_total=P.get("blend_w_total")),
        market_live=(clog["days"][-1].get("market") if clog["days"] else None),
        pit={k: v for k, v in (jload(os.path.join(STATE, "backtest_pit.json"), {}) or {}).items() if k not in ("rows", "daily")},
        calibration=[dict(date=x["date"], day=x["day"], cumulative=x["cumulative"], params=x["params"],
                          market=x.get("market"), games=x["games"]) for x in clog["days"]][-90:],
        updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")))
    LG.settle()
    B = LG.load_bets()
    cg = jload(os.path.join(STATE, "calib_games.json"), {"games": []})["games"]
    hist_rows = MK.history_rows((bt.get("market") or {}).get("rows"), cg)
    jsave(os.path.join(d, "ledger.json"), compact=True, obj=dict(
        bets=B["bets"], bets_summary=LG.bets_summary(B), paper=LG.paper_summary(cg),
        move_base_rates=MK.move_base_rates(hist_rows, 1.0), move_base_rates_2=MK.move_base_rates(hist_rows, 2.0),
        updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")))
    log("exported", d)


# -------------------------------------------------------------- manifest
def cmd_manifest(args):
    """Files to upload back to the dashboard artifact after a daily run (publish_files 'files' argument)."""
    files = []
    site = os.path.join(ROOT, "site")
    for fn in ["days.json", "model.json", "ledger.json", "players.json", "teams.json", "refs.json",
               f"pred_{ymd(args.date)}.json"]:
        p = os.path.join(site, "data", fn)
        if os.path.exists(p):
            files.append({"as": f"data/{fn}", "path": p})
    for fn in sorted(os.listdir(STATE)):
        if fn.endswith(".json"):
            files.append({"as": f"app/data/state/{fn}", "path": os.path.join(STATE, fn)})
    lh = os.path.join(ROOT, "data", "raw", "lines_hist.csv")
    if os.path.exists(lh):
        files.append({"as": "app/data/raw/lines_hist.csv", "path": lh})
    y = (dt.date.fromisoformat(args.date) - dt.timedelta(days=1)).isoformat()
    for fn in [f"slate_{ymd(args.date)}.json", f"results_{ymd(y)}.json"]:
        p = os.path.join(INPUTS, fn)
        if os.path.exists(p):
            files.append({"as": f"app/data/inputs/{fn}", "path": p})
    print(json.dumps(files, ensure_ascii=False))


# ----------------------------------------------------------------- fetch
def cmd_auto(args):
    import auto
    auto.cmd_auto(args)


def cmd_pit_sync(args):
    import pit
    pit.sync_games(log=log, limit=args.limit)
    pit.sync_lines(log=log)


def cmd_pit_backtest(args):
    import pit
    S = pit.run(start=args.start, end=args.end, nsim=args.nsim, recal_every=args.recal_every, log=log)
    pit.save(S)
    m, k = S["metrics"], S["market"]
    log(f"PIT {S['start']}..{S['end']}: n={S['n']} acc={m.get('accuracy')} margin MAE model/open/close="
        f"{k.get('margin_mae_model')}/{k.get('margin_mae_open')}/{k.get('margin_mae_close')}")


def cmd_report(args):
    import report
    report.write_daily(args.date, log=log)


def cmd_private_ledger(args):
    """Settle the user's own bets (kept outside this public repository) against the results stored here and merge
    them into a copy of the dashboard ledger. Used by the private Claude dashboard sync, never by GitHub Actions."""
    B = jload(args.bets, {"bets": []})
    n = LG.settle(B)
    jsave(args.bets, B)
    L = jload(args.ledger, {})
    L["bets"] = B["bets"]
    L["bets_summary"] = LG.bets_summary(B)
    jsave(args.ledger, L, compact=True)
    s = L["bets_summary"]["all"]
    log(f"private ledger: settled {n}; {s['w']}-{s['l']}-{s['p']} pending {s['pending']}, net {s['net']:+.2f}")


def cmd_fetch(args):
    import fetch_data
    fetch_data.build_inputs(args.date, log=log)


def cmd_notify(args):
    import notify
    notify.cmd_notify(args)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("init"); a.add_argument("--iters", type=int, default=10); a.add_argument("--nsim", type=int, default=400)
    a = sp.add_parser("predict"); a.add_argument("--date", required=True); a.add_argument("--nsim", type=int, default=2000)
    a.add_argument("--include-started", action="store_true")
    a.add_argument("--run-type", choices=["main", "refresh", "manual"], default="manual")
    a.add_argument("--force", action="store_true", help="overwrite even a locked prediction (testing only)")
    a.add_argument("--only", help="comma-separated AWAY@HOME keys to (re)predict")
    a = sp.add_parser("results"); a.add_argument("--date", required=True); a.add_argument("--force", action="store_true")
    sp.add_parser("export")
    a = sp.add_parser("fetch"); a.add_argument("--date", required=True)
    a = sp.add_parser("split"); a.add_argument("--file", required=True); a.add_argument("--refs", default="")
    a = sp.add_parser("manifest"); a.add_argument("--date", required=True)
    sp.add_parser("market-backtest")
    a = sp.add_parser("auto"); a.add_argument("--plan", action="store_true"); a.add_argument("--nsim", type=int, default=4000)
    a = sp.add_parser("pit-sync"); a.add_argument("--limit", type=int)
    a = sp.add_parser("pit-backtest"); a.add_argument("--start"); a.add_argument("--end")
    a.add_argument("--nsim", type=int, default=1500); a.add_argument("--recal-every", type=int, default=7)
    a = sp.add_parser("report"); a.add_argument("--date", required=True)
    a = sp.add_parser("notify"); a.add_argument("--kind", choices=["test", "review", "sim"], default="test")
    a.add_argument("--date")
    a = sp.add_parser("private-ledger"); a.add_argument("--bets", required=True); a.add_argument("--ledger", required=True)
    a = sp.add_parser("bet"); a.add_argument("action", choices=["add", "remove", "list", "settle"])
    a.add_argument("--date"); a.add_argument("--game", help="AWAY@HOME"); a.add_argument("--market", default="spread")
    a.add_argument("--pick", help="home/away/team code, or over/under"); a.add_argument("--line", type=float)
    a.add_argument("--odds", type=float, help="American (-110) or decimal (1.91); default -110")
    a.add_argument("--stake", type=float, default=5.0); a.add_argument("--book"); a.add_argument("--note")
    a.add_argument("--id", type=int); a.add_argument("--force", action="store_true")
    args = ap.parse_args()
    {"init": cmd_init, "predict": cmd_predict, "results": cmd_results, "export": cmd_export, "fetch": cmd_fetch,
     "split": cmd_split, "manifest": cmd_manifest, "market-backtest": cmd_market_backtest, "bet": cmd_bet,
     "auto": cmd_auto, "pit-sync": cmd_pit_sync, "pit-backtest": cmd_pit_backtest, "report": cmd_report,
     "private-ledger": cmd_private_ledger, "notify": cmd_notify}[args.cmd](args)


if __name__ == "__main__":
    main()
