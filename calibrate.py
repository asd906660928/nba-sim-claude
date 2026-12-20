"""
Calibration & iteration.

* global_calibrate   - match league-level rates (pace, TOV, OREB, FTA, PF, 2P%, 3P%, FT%, home edge)
* team_calibrate     - team offence/defence/pace residuals the player ratings do not explain
* backtest           - re-play recent games with the players who actually dressed; metrics + temperature
* update_after_results - daily online update from actual results (teams, refs, globals, temperature)
"""
import datetime as dt
import math
import os

import numpy as np

from engine import simlib
from model import (STATE, crew_factors, jload, jsave, make_gin, make_tin, project_rotation)
from predict import logit, sigmoid
import market as MK
import ledger as LG

TS = {k: i for i, k in enumerate(simlib.TS_KEYS)}


# ------------------------------------------------------------ helpers
def season_rotation(W, team):
    """Season-average roster: availability = share of team games played."""
    rot, _ = project_rotation(team, W.ratings, W.players, [], W.recent)
    tgp = W.tprof[team]["gp"]
    for x in rot:
        gp = W.players[x["pid"]]["gp"]
        x["avail"] = max(0.05, min(1.0, gp / max(tgp, 1)))
    return rot


def league_targets(W):
    G = W.games
    P = [p for p in W.players.values() if p["min"] > 0]
    S = lambda k: sum(p[k] for p in P)
    fga = S("ra_a") + S("j2_a") + S("c3_a") + S("ab_a")
    teams = list(W.teams.values())
    return dict(
        poss=float(np.mean([(g["hposs"] + g["aposs"]) / 2 for g in G])),
        ppp=sum(g["hpts"] + g["apts"] for g in G) / sum(g["hposs"] + g["aposs"] for g in G),
        fta=float(np.mean([(g["hfta"] + g["afta"]) / 2 for g in G])),
        pf=float(np.mean([(g["hpf"] + g["apf"]) / 2 for g in G])),
        home_margin=float(np.mean([g["hpts"] - g["apts"] for g in G])),
        fg2=(S("ra_m") + S("j2_m")) / (S("ra_a") + S("j2_a")),
        fg3=(S("c3_m") + S("ab_m")) / (S("c3_a") + S("ab_a")),
        rate3=(S("c3_a") + S("ab_a")) / fga,
        ft=S("ftm") / S("fta"),
        # player-credited turnovers per play (+ a small allowance for team turnovers: shot-clock, 8-second...)
        tov=S("tov") / (fga + 0.44 * S("fta") + S("tov")) + 0.003,
        # offensive rebound rate on player rebounds (the engine has no team rebounds)
        orb=S("oreb") / (S("oreb") + S("dreb")),
    )


def run_matchups(W, matchups, rots, nsim, seed=777):
    """matchups: list of (home, away, refs). Returns aggregate per-team stats and per-game results."""
    lo = W.lg_team["ortg"]
    agg = []
    for k, (h, a, refs) in enumerate(matchups):
        crew = crew_factors(refs, W.ref_model, W.ref_lg)
        Th = make_tin(h, rots[h], W.ratings, W.tprof, W.params, False, lo)
        Ta = make_tin(a, rots[a], W.ratings, W.tprof, W.params, False, lo)
        G = make_gin(h, a, W.tprof, W.lg_team, W.params, crew)
        out = simlib.run(Th, Ta, G, nsim, seed + 1000 * k, want_ts=True)
        dreb = out["box_sum"][:, :, 9].sum(axis=1) / nsim  # per team
        agg.append(dict(home=h, away=a, ts=out["tstats"].mean(axis=0), dreb=dreb,
                        margin=float((out["scores"][:, 0] - out["scores"][:, 1]).mean())))
    return agg


def sim_rates(agg):
    ts = np.array([x["ts"] for x in agg])  # n x 2 x NTS
    dreb = np.array([x["dreb"] for x in agg])  # n x 2
    tot = ts.sum(axis=(0, 1))
    fga, fgm, f3a, f3m = tot[TS["fga"]], tot[TS["fgm"]], tot[TS["fg3a"]], tot[TS["fg3m"]]
    oreb = tot[TS["oreb"]]
    # opponent dreb for each offence
    opp_dreb = dreb[:, ::-1].sum()
    # possessions with the same box-score estimate used for the real games
    est = ts[:, :, TS["fga"]] + 0.44 * ts[:, :, TS["fta"]] - ts[:, :, TS["oreb"]] + ts[:, :, TS["tov"]]
    return dict(
        poss=float(est.mean()),
        poss_counted=float(ts[:, :, TS["poss"]].mean()),
        ppp=float(tot[TS["pts"]] / est.sum()),
        fta=float(ts[:, :, TS["fta"]].mean()),
        pf=float(ts[:, :, TS["pf"]].mean()),
        fg2=float((fgm - f3m) / (fga - f3a)),
        fg3=float(f3m / f3a),
        rate3=float(f3a / fga),
        ft=float(tot[TS["ftm"]] / tot[TS["fta"]]),
        tov=float(tot[TS["tov"]] / (tot[TS["fga"]] + 0.44 * tot[TS["fta"]] + tot[TS["tov"]])),
        orb=float(oreb / (oreb + opp_dreb)),
        home_margin=float(np.mean([x["margin"] for x in agg])),
    )


# ---------------------------------------------------------- global
def global_calibrate(W, iters=6, nsim=6, log=print):
    tgt = league_targets(W)
    rots = {t: season_rotation(W, t) for t in W.tprof}
    matchups = [(g["home"], g["away"], g["refs"]) for g in W.games]
    P = W.params
    hist = []
    for it in range(iters):
        agg = run_matchups(W, matchups, rots, nsim, seed=1000 + it)
        s = sim_rates(agg)
        hist.append(s)
        log(f"  iter {it}: " + ", ".join(f"{k}={s[k]:.3f}/{tgt[k]:.3f}" for k in
                                         ["poss", "ppp", "fta", "pf", "fg2", "fg3", "rate3", "ft", "tov", "orb", "home_margin"]))
        P["pace_scale"] *= tgt["poss"] / s["poss"]
        P["tov_scale"] *= (tgt["tov"] / s["tov"]) ** 0.9
        P["orb_scale"] *= (tgt["orb"] / s["orb"]) ** 0.9
        P["foul_scale"] *= (tgt["fta"] / s["fta"]) ** 0.8
        P["nsf_rate"] *= (tgt["pf"] / s["pf"]) ** 1.2 * (s["fta"] / tgt["fta"]) ** 0.4
        P["three_scale"] *= (tgt["fg3"] / s["fg3"])
        P["rim_scale"] *= (tgt["fg2"] / s["fg2"])
        P["mid_scale"] *= (tgt["fg2"] / s["fg2"])
        P["ft_scale"] *= (tgt["ft"] / s["ft"])
        if it >= 2:  # once the four factors are close, close the remaining efficiency gap
            P["eff_scale"] *= (tgt["ppp"] / s["ppp"]) ** 0.5
        # home edge: aim at the long-run ~+2.2 blended with this season's observed edge
        target_hm = 0.5 * tgt["home_margin"] + 0.5 * 2.2
        P["hca"] = float(np.clip(P["hca"] + 0.004 * (target_hm - s["home_margin"]), 0.0, 0.04))
    return tgt, hist[-1]


# ------------------------------------------------------------- teams
def team_actuals(W):
    acc = {t: dict(pts=0, poss=0, opp=0, opp_poss=0, g=0) for t in W.tprof}
    for g in W.games:
        for side, other in (("h", "a"), ("a", "h")):
            t = g["home"] if side == "h" else g["away"]
            acc[t]["pts"] += g[side + "pts"]; acc[t]["poss"] += g[side + "poss"]
            acc[t]["opp"] += g[other + "pts"]; acc[t]["opp_poss"] += g[other + "poss"]
            acc[t]["g"] += 1
    return {t: dict(ortg=100 * a["pts"] / a["poss"], drtg=100 * a["opp"] / a["opp_poss"],
                    pace=(a["poss"] + a["opp_poss"]) / 2 / max(a["g"], 1)) for t, a in acc.items()}


def team_calibrate(W, passes=2, nsim=10, shrink=0.55, log=print):
    act = team_actuals(W)
    rots = {t: season_rotation(W, t) for t in W.tprof}
    matchups = [(g["home"], g["away"], g["refs"]) for g in W.games]
    P = W.params
    for ps in range(passes):
        agg = run_matchups(W, matchups, rots, nsim, seed=5000 + ps)
        acc = {t: np.zeros(4) for t in W.tprof}  # pts, poss, opp_pts, opp_poss
        est = lambda v: v[TS["fga"]] + 0.44 * v[TS["fta"]] - v[TS["oreb"]] + v[TS["tov"]]
        for x in agg:
            for side, t in ((0, x["home"]), (1, x["away"])):
                acc[t] += [x["ts"][side, TS["pts"]], est(x["ts"][side]),
                           x["ts"][1 - side, TS["pts"]], est(x["ts"][1 - side])]
        errs = []
        for t, a in acc.items():
            s_o, s_d = 100 * a[0] / a[1], 100 * a[2] / a[3]
            s_pace = (a[1] + a[3]) / 2 / (len([m for m in matchups if t in m[:2]]))
            adj = P["team_adj"].setdefault(t, {"off": 0.0, "def": 0.0, "pace": 0.0})
            do, dd = act[t]["ortg"] - s_o, act[t]["drtg"] - s_d
            adj["off"] = float(np.clip(adj["off"] + shrink * do, -8, 8))
            adj["def"] = float(np.clip(adj["def"] + shrink * dd, -8, 8))
            adj["pace"] = float(np.clip(adj.get("pace", 0.0) + shrink * (act[t]["pace"] / s_pace - 1.0), -0.05, 0.05))
            errs.append((abs(do), abs(dd)))
        e = np.array(errs).mean(axis=0)
        log(f"  team pass {ps}: mean |ORtg err|={e[0]:.2f}, |DRtg err|={e[1]:.2f}")
    return act


# ---------------------------------------------------------- backtest
def recent_rotations(W, rec, side_key, team):
    """Rotation for a past game: players who actually played; projected (not actual) minutes."""
    rot, _ = project_rotation(team, W.ratings, W.players, [], W.recent)
    by_pid = {x["pid"]: x for x in rot}
    played = {pid: (m, st) for pid, m, st in rec[side_key]}
    out = []
    for pid, (m, st) in played.items():
        if pid not in W.ratings:
            continue
        x = dict(by_pid.get(pid) or dict(pid=pid, name=W.ratings[pid]["name"], base=max(m * 0.5, 4.0),
                                         big=W.ratings[pid]["big"], guard=W.ratings[pid]["guard"], status="Active",
                                         note=""))
        x["avail"] = 1.0
        x["starter"] = int(st)
        x["actual_min"] = m
        x.setdefault("exp_min", x["base"])
        out.append(x)
    out.sort(key=lambda x: -x["base"])
    return out[:16]


def backtest(W, nsim=400, log=print):
    from predict import simulate_game
    games_by_gid = {g["gid"]: g for g in W.games}
    rows, minutes_err = [], []
    for rec in W.recent:
        g = games_by_gid.get(rec["gid"])
        if not g:
            continue
        rh = recent_rotations(W, rec, "home", g["home"])
        ra = recent_rotations(W, rec, "away", g["away"])
        if len(rh) < 7 or len(ra) < 7:
            continue
        res = simulate_game(W, g["home"], g["away"], g["date"], g["refs"], [], nsim=nsim, seed=4242,
                            override_rot={g["home"]: rh, g["away"]: ra}, with_pbp=False)
        am = g["hpts"] - g["apts"]
        rows.append(dict(gid=g["gid"], date=g["date"], home=g["home"], away=g["away"], p_raw=res["p_home_raw"],
                         pred_margin=res["margin"], pred_total=res["total"], act_margin=am,
                         act_total=g["hpts"] + g["apts"], pred_h=res["mean_home"], pred_a=res["mean_away"],
                         act_h=g["hpts"], act_a=g["apts"], pred_fta=res["team_stats"][0]["fta"] + res["team_stats"][1]["fta"],
                         act_fta=g["hfta"] + g["afta"], pred_poss=res["pace"], act_poss=(g["hposs"] + g["aposs"]) / 2))
        for side, rot in (("box_home", rh), ("box_away", ra)):
            pm = {b["pid"]: b["min"] for b in res[side]}
            for x in rot:
                minutes_err.append(abs(pm.get(x["pid"], 0.0) - x["actual_min"]))
    return rows, float(np.mean(minutes_err)) if minutes_err else None


def metrics(rows, T=1.0, bias=0.0):
    if not rows:
        return {}
    p = np.array([sigmoid(logit(r["p_raw"]) / T) for r in rows])
    y = np.array([1.0 if r["act_margin"] > 0 else 0.0 for r in rows])
    pm = np.array([r["pred_margin"] + bias for r in rows]); am = np.array([r["act_margin"] for r in rows])
    pt = np.array([r["pred_total"] for r in rows]); at = np.array([r["act_total"] for r in rows])
    eps = 1e-6
    return dict(
        n=len(rows), accuracy=float(((p > 0.5) == (y > 0.5)).mean()), brier=float(((p - y) ** 2).mean()),
        logloss=float(-(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).mean()),
        margin_mae=float(np.abs(pm - am).mean()), margin_bias=float((am - pm).mean()),
        total_mae=float(np.abs(pt - at).mean()), total_bias=float((at - pt).mean()),
        margin_rmse=float(np.sqrt(((pm - am) ** 2).mean())),
    )


def fit_temperature(rows, prior=1.0, prior_n=40):
    """Grid search the logit temperature; shrunk towards the prior with prior_n pseudo-games."""
    if len(rows) < 10:
        return prior
    best, bt = 1e9, prior
    for T in np.arange(0.6, 2.01, 0.05):
        ll = metrics(rows, T)["logloss"]
        if ll < best:
            best, bt = ll, float(T)
    n = len(rows)
    return float((n * bt + prior_n * prior) / (n + prior_n))


# ------------------------------------------------------ online update
def update_after_results(W, preds, results, log=print, date=None, store=None):
    """
    preds: list of logged predictions for the date; results: list of dicts with home, away, hpts, apts,
    optionally hfta/afta/hpf/apf/hposs/aposs/refs.
    Returns calibration record.
    """
    P = W.params
    by_key = {(p["home"], p["away"]): p for p in preds}
    rec_games = []
    k_team, k_glob = 0.07, 0.03
    margin_res, total_res, pace_res, fta_res = [], [], [], []
    for r in results:
        p = by_key.get((r["home"], r["away"]))
        if not p:
            continue
        ph, pa = p["mean_home"], p["mean_away"]
        poss = p.get("pace") or 99.0
        rh = 100.0 * (r["hpts"] - ph) / poss
        ra = 100.0 * (r["apts"] - pa) / poss
        for t in (r["home"], r["away"]):
            P["team_adj"].setdefault(t, {"off": 0.0, "def": 0.0, "pace": 0.0})
        P["team_adj"][r["home"]]["off"] = float(np.clip(P["team_adj"][r["home"]]["off"] + k_team * 0.5 * rh, -10, 10))
        P["team_adj"][r["away"]]["def"] = float(np.clip(P["team_adj"][r["away"]]["def"] + k_team * 0.5 * rh, -10, 10))
        P["team_adj"][r["away"]]["off"] = float(np.clip(P["team_adj"][r["away"]]["off"] + k_team * 0.5 * ra, -10, 10))
        P["team_adj"][r["home"]]["def"] = float(np.clip(P["team_adj"][r["home"]]["def"] + k_team * 0.5 * ra, -10, 10))
        am = r["hpts"] - r["apts"]
        margin_res.append(am - p["margin"])
        total_res.append(r["hpts"] + r["apts"] - p["total"])
        if r.get("hposs"):
            act_poss = (r["hposs"] + r["aposs"]) / 2
            pace_res.append(act_poss / poss - 1.0)
            for t in (r["home"], r["away"]):
                P["team_adj"][t]["pace"] = float(np.clip(P["team_adj"][t].get("pace", 0.0) + 0.05 * (act_poss / poss - 1.0), -0.06, 0.06))
        if r.get("hfta") is not None and r.get("refs"):
            pf = p["team_stats"][0]["fta"] + p["team_stats"][1]["fta"]
            dres = (r["hfta"] + r["afta"]) - pf
            fta_res.append(dres)
            for nm in r["refs"]:
                ra_ = P["ref_adj"].setdefault(nm, {"fta": 0.0, "home_diff": 0.0, "n": 0})
                n = ra_["n"] + W.ref_model.get(nm, {}).get("n", 0)
                ra_["fta"] = float(ra_["fta"] + dres / 3.0 / (n + 20.0))
                ra_["home_diff"] = float(ra_["home_diff"] + ((r["hfta"] - r["afta"]) - W.ref_lg["home_diff"]) / 3.0 / (n + 30.0))
                ra_["n"] += 1
        y = 1.0 if am > 0 else 0.0
        g = dict(home=r["home"], away=r["away"], p_raw=p["p_home_raw"], p=p["p_home"], y=y,
                 pred_margin=p["margin"], act_margin=am, pred_total=p["total"],
                 act_total=r["hpts"] + r["apts"], pred=f"{pa:.0f}-{ph:.0f}",
                 actual=f"{r['apts']}-{r['hpts']}", correct=int((p["p_home"] > 0.5) == (y > 0.5)),
                 model_margin=p["margin"], model_total=p["total"], date=date)
        g["paper"] = LG.paper_picks(p, r["hpts"], r["apts"])
        mk, bl, vm = p.get("market") or {}, p.get("blend") or {}, p.get("vs_market") or {}
        os_ = mk.get("open_spread", r.get("open_spread"))
        ot_ = mk.get("open_total", r.get("open_total"))
        g.update(open_spread=os_, close_spread=r.get("close_spread", mk.get("spread")), open_total=ot_,
                 close_total=r.get("close_total", mk.get("total")), blend_margin=bl.get("margin"),
                 blend_total=bl.get("total"), p_blend=bl.get("p_home"),
                 p_cover_open=vm.get("p_cover_open"), p_over_open=vm.get("p_over_open"),
                 blend_p_cover_open=bl.get("p_cover_open"), blend_p_over_open=bl.get("p_over_open"))
        if os_ is not None:
            g["cover_open"] = MK.side(am + os_)
        if ot_ is not None:
            g["over_open"] = MK.side(g["act_total"] - ot_)
        rec_games.append(g)
    if rec_games:
        n = len(rec_games)
        mt = float(np.mean(total_res))
        P["eff_scale"] = float(np.clip(P["eff_scale"] * (1.0 + k_glob * mt / 230.0), 0.85, 1.15))
        if pace_res:
            P["pace_scale"] = float(np.clip(P["pace_scale"] * (1.0 + k_glob * float(np.mean(pace_res))), 0.8, 1.2))
        mm = float(np.mean(margin_res))
        P["hca"] = float(np.clip(P["hca"] + 0.00015 * mm * min(n, 15) / 10.0, 0.0, 0.04))
        if fta_res:
            P["foul_scale"] = float(np.clip(P["foul_scale"] * (1.0 + 0.01 * float(np.mean(fta_res)) / 45.0), 0.7, 1.3))
        # temperature from the full prediction-vs-result log
        if store is None:   # live pipeline: persistent history
            hist = jload(os.path.join(STATE, "calib_games.json"), {"games": []})
            hist["games"].extend(rec_games)
            jsave(os.path.join(STATE, "calib_games.json"), hist)
        else:               # backtests: in-memory history only, never touches the live state
            hist = store
            hist.setdefault("games", []).extend(rec_games)
        allrows = [dict(p_raw=g["p_raw"], act_margin=g["act_margin"], pred_margin=g["pred_margin"],
                        pred_total=g["pred_total"], act_total=g["act_total"]) for g in hist["games"]]
        P["temperature"] = fit_temperature(allrows, prior=P.get("temperature_prior", P["temperature"]), prior_n=60)
        P["version"] = int(P.get("version", 1)) + 1
        m_day = dict(n=n, accuracy=float(np.mean([g["correct"] for g in rec_games])),
                     brier=float(np.mean([(g["p"] - g["y"]) ** 2 for g in rec_games])),
                     margin_mae=float(np.mean([abs(g["act_margin"] - g["pred_margin"]) for g in rec_games])),
                     total_mae=float(np.mean([abs(g["act_total"] - g["pred_total"]) for g in rec_games])))
        m_all = metrics(allrows, P["temperature"])
        # market benchmark on every logged game that had lines; refit the blend weights (shrunk to the prior)
        mrows = [g for g in hist["games"] if g.get("model_margin") is not None]
        m_market = MK.evaluate(mrows) if mrows else {}
        live = [g for g in mrows if g.get("open_spread") is not None or g.get("open_total") is not None]
        if live:
            P["blend_w_margin"], _ = MK.fit_blend(live, "margin", P.get("blend_w_margin_prior", 0.3), 60.0)
            P["blend_w_total"], _ = MK.fit_blend(live, "total", P.get("blend_w_total_prior", 0.3), 60.0)
        return dict(games=rec_games, day=m_day, cumulative=m_all, market=m_market, params=dict(
            version=P["version"], eff_scale=P["eff_scale"], pace_scale=P["pace_scale"], hca=P["hca"],
            foul_scale=P["foul_scale"], temperature=P["temperature"],
            blend_w_margin=P.get("blend_w_margin"), blend_w_total=P.get("blend_w_total")))
    return dict(games=[], day={}, cumulative={}, market={}, params={})


def market_backtest(rows, log=print):
    """Compare backtest predictions with historical opening/closing lines; returns (rows, metrics, weights)."""
    lines = MK.load_hist_lines()
    out = []
    for r in rows:
        ln = lines.get((r["date"], f"{r['away']}@{r['home']}"))
        if not ln:
            continue
        out.append(dict(date=r["date"], home=r["home"], away=r["away"], model_margin=r["pred_margin"],
                        model_total=r["pred_total"], act_margin=r["act_margin"], act_total=r["act_total"],
                        p_raw=r["p_raw"], **ln))
    met = MK.evaluate(out)
    wm, n = MK.fit_blend(out, "margin", 0.3, 30.0)
    wt, _ = MK.fit_blend(out, "total", 0.3, 30.0)
    for wv in (0.0, 0.2, 0.3, 0.4, 0.5, 1.0):
        bm = [abs(wv * x["model_margin"] + (1 - wv) * -x["open_spread"] - x["act_margin"]) for x in out]
        bt = [abs(wv * x["model_total"] + (1 - wv) * x["open_total"] - x["act_total"]) for x in out]
        met[f"blend{int(wv * 100)}_margin_mae"] = round(float(np.mean(bm)), 2)
        met[f"blend{int(wv * 100)}_total_mae"] = round(float(np.mean(bt)), 2)
    log(f"  market backtest n={len(out)}: " + ", ".join(f"{k}={v}" for k, v in met.items()))
    return out, met, (wm, wt, n)
