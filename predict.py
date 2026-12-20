"""Monte-Carlo game prediction, representative play-by-play and result packaging."""
import math

import numpy as np

from engine import simlib
from model import TEAM_CN

ZONE_CN = ["篮下", "中投", "底角三分", "三分"]
BOXK = simlib.BOX_KEYS


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def clock_str(sec):
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec - 60 * m
    return f"{m:02d}:{int(s):02d}"


def period_cn(p):
    return f"第{p}节" if p <= 4 else f"加时{p - 4}"


def render_pbp(events, meta):
    """Turn engine events into Chinese play-by-play lines."""
    names = [[x["name"] for x in meta["rot_home"]], [x["name"] for x in meta["rot_away"]]]
    tn = [TEAM_CN[meta["home"]], TEAM_CN[meta["away"]]]
    lines = []
    for e in events:
        t, pl, aux, z = e["team"], e["player"], e["aux"], e["zone"]
        nm = names[t][pl] if t in (0, 1) and 0 <= pl < len(names[t]) else ""
        other = 1 - t if t in (0, 1) else 0
        ty = e["type"]
        txt = None
        if ty == 10:
            txt = f"{period_cn(e['period'])}开始（{tn[t]}球权）"
        elif ty == 11:
            txt = f"{period_cn(e['period'])}结束"
        elif ty == 1:
            if aux == -2:
                txt = f"{tn[t]} {nm} 超远压哨三分命中！"
            else:
                a = f"（{names[t][aux]}助攻）" if aux >= 0 else ""
                txt = f"{tn[t]} {nm} {ZONE_CN[z]}命中{a}"
        elif ty == 2:
            if aux == -2:
                txt = f"{tn[t]} {nm} 压哨超远出手不中"
            else:
                b = f"，被{names[other][aux]}封盖" if aux >= 0 else ""
                txt = f"{tn[t]} {nm} {ZONE_CN[z]}出手不中{b}"
        elif ty == 3:
            txt = f"{tn[t]} {nm} 罚球 {aux}/{z} 命中"
        elif ty == 4:
            txt = f"{tn[t]} {nm} 罚球 {aux}/{z} 不中"
        elif ty == 5:
            txt = f"{tn[t]} {nm} 抢到前场篮板"
        elif ty == 6:
            txt = f"{tn[t]} {nm} 后场篮板"
        elif ty == 7:
            s = f"，{names[other][aux]}抢断" if aux >= 0 else ""
            txt = f"{tn[t]} {nm} 失误{s}"
        elif ty == 8:
            txt = f"{tn[t]} {nm} 犯规（{names[other][aux]}）"
        elif ty == 13:
            txt = f"{tn[t]} {nm} 投篮犯规（{names[other][aux]}）"
        elif ty == 12:
            txt = f"{tn[t]} {nm} 战术犯规（{names[other][aux]}）"
        elif ty == 9:
            txt = f"{tn[t]} 换人：{nm} 替换 {names[t][aux]}"
        if txt:
            lines.append(dict(p=e["period"], c=clock_str(e["clock"]), s=f"{e['hs']}-{e['as_']}", t=txt,
                              k=ty, tm=t))
    return lines


def summarize_box(box_sum, box_sq, nsim, rot, side):
    out = []
    for i, x in enumerate(rot):
        b = box_sum[side, i] / nsim
        sq = box_sq[side, i] / nsim
        sd_pts = math.sqrt(max(0.0, sq[1] - b[1] ** 2))
        out.append(dict(pid=x["pid"], name=x["name"], starter=x.get("starter", 0), avail=round(x["avail"], 2),
                        status=x.get("status", "Active"),
                        min=round(b[0] / 60.0, 1), pts=round(b[1], 1), pts_sd=round(sd_pts, 1),
                        reb=round(b[8] + b[9], 1), ast=round(b[10], 1), stl=round(b[11], 1), blk=round(b[12], 1),
                        tov=round(b[13], 1), fg=f"{b[2]:.1f}/{b[3]:.1f}", fg3=f"{b[4]:.1f}/{b[5]:.1f}",
                        ft=f"{b[6]:.1f}/{b[7]:.1f}", pf=round(b[14], 1), pm=round(b[15], 1)))
    out.sort(key=lambda r: (-r["starter"], -r["min"]))
    return out


def rep_box(box_sum, rot, side):
    out = []
    for i, x in enumerate(rot):
        b = box_sum[side, i]
        if b[0] < 1:
            continue
        out.append(dict(name=x["name"], starter=x.get("starter", 0), min=int(round(b[0] / 60)), pts=int(b[1]),
                        reb=int(b[8] + b[9]), ast=int(b[10]), stl=int(b[11]), blk=int(b[12]), tov=int(b[13]),
                        fg=f"{int(b[2])}-{int(b[3])}", fg3=f"{int(b[4])}-{int(b[5])}", ft=f"{int(b[6])}-{int(b[7])}",
                        pf=int(b[14]), pm=int(b[15])))
    out.sort(key=lambda r: -r["min"])
    return out


def _summary(out, nsim, temperature=1.0, mb=0.0):
    sc = out["scores"].astype(float)
    h, a = sc[:, 0], sc[:, 1]
    margin, total = h - a, h + a
    p_raw = float((margin > 0).mean())
    d = dict(
        mean_home=round(float(h.mean()), 1), mean_away=round(float(a.mean()), 1),
        sd_margin=round(float(margin.std()), 1), sd_total=round(float(total.std()), 1),
        margin=round(float(margin.mean()) + mb, 1), total=round(float(total.mean()), 1),
        p_home_raw=round(p_raw, 4), p_home=round(sigmoid(logit(p_raw) / temperature), 4),
        margin_pct={str(q): float(np.percentile(margin, q)) for q in (5, 10, 25, 50, 75, 90, 95)},
        total_pct={str(q): float(np.percentile(total, q)) for q in (5, 10, 25, 50, 75, 90, 95)},
        p_ot=round(float((out["ot"] > 0).mean()), 3),
        quarters=[[round(float(x), 1) for x in out["quarters"][:, t, :].mean(axis=0)] for t in (0, 1)],
        margin_hist=np.histogram(np.clip(margin, -40, 40), bins=np.arange(-40, 41, 4))[0].tolist(),
    )
    return d, h, a, margin, total


def _rep(Th, Ta, G, meta, h, a, margin, p_raw, seed):
    """Representative game: closest to the mean score with the favoured side winning."""
    target = np.array([h.mean(), a.mean()])
    d = (h - target[0]) ** 2 + (a - target[1]) ** 2
    ok = (margin > 0) if p_raw >= 0.5 else (margin < 0)
    d = np.where(ok, d, d + 1e6)
    idx = int(np.argmin(d))
    one = simlib.run(Th, Ta, G, 1, seed + idx, log=True, maxev=2000)
    return dict(seed=seed + idx, home=int(one["scores"][0, 0]), away=int(one["scores"][0, 1]),
                quarters=[one["quarters"][0, 0].tolist(), one["quarters"][0, 1].tolist()], ot=int(one["ot"][0]),
                box_home=rep_box(one["box_sum"], meta["rot_home"], 0),
                box_away=rep_box(one["box_sum"], meta["rot_away"], 1),
                pbp=render_pbp(one["events"], meta))


def simulate_game(world, home, away, date_iso, refs, injuries, nsim=2000, seed=12345, override_rot=None,
                  with_pbp=True, odds=None):
    import market
    Th, Ta, G, meta = world.setup(home, away, date_iso, refs, injuries, override_rot=override_rot)
    params = world.params
    mv = market.view(odds) if odds else None
    # 1) pure model
    out = simlib.run(Th, Ta, G, nsim, seed, want_ts=True)
    summ, h, a, margin, total = _summary(out, nsim, params.get("temperature", 1.0), params.get("margin_bias", 0.0))
    ts = out["tstats"].mean(axis=0)
    res = dict(home=home, away=away, date=date_iso, nsim=nsim, seed=seed,
               home_cn=TEAM_CN[home], away_cn=TEAM_CN[away], **summ,
               team_stats=[{k: round(float(ts[t, j]), 1) for j, k in enumerate(simlib.TS_KEYS)} for t in (0, 1)],
               pace=round(float(ts[:, 0].mean()), 1),
               box_home=summarize_box(out["box_sum"], out["box_sq"], nsim, meta["rot_home"], 0),
               box_away=summarize_box(out["box_sum"], out["box_sq"], nsim, meta["rot_away"], 1),
               refs=meta["refs"], crew=meta["crew"], b2b_home=meta["b2b_home"], b2b_away=meta["b2b_away"],
               out_home=[dict(name=x["name"], status=x["status"], note=x["note"]) for x in meta["out_home"]],
               out_away=[dict(name=x["name"], status=x["status"], note=x["note"]) for x in meta["out_away"]],
               starters_home=[x["name"] for x in meta["rot_home"] if x.get("starter")],
               starters_away=[x["name"] for x in meta["rot_away"] if x.get("starter")])
    if mv:
        res["market"] = mv
        res["vs_market"] = market.line_probs(margin, total, mv)
        # 2) simulation anchored on a blend of the model and the opening line
        w_m, w_t = params.get("blend_w_margin", 0.3), params.get("blend_w_total", 0.3)
        tm, tt = market.blend_targets(res["margin"], res["total"], mv, w_m, w_t)
        fh, fa = market.anchor(Th, Ta, G, tm, tt, seed)
        ob = simlib.run(Th, Ta, G, nsim, seed + 50000, want_ts=False)
        bsum, bh, ba, bmargin, btotal = _summary(ob, nsim, 1.0, 0.0)
        res["blend"] = dict(w_margin=round(w_m, 3), w_total=round(w_t, 3), target_margin=round(tm, 1),
                            target_total=round(tt, 1), off_factor_home=round(fh, 4), off_factor_away=round(fa, 4),
                            **bsum, **market.line_probs(bmargin, btotal, mv),
                            box_home=summarize_box(ob["box_sum"], ob["box_sq"], nsim, meta["rot_home"], 0),
                            box_away=summarize_box(ob["box_sum"], ob["box_sq"], nsim, meta["rot_away"], 1))
        if with_pbp:
            res["rep"] = _rep(Th, Ta, G, meta, bh, ba, bmargin, bsum["p_home_raw"], seed + 50000)
            res["rep"]["source"] = "blend"
    elif with_pbp:
        res["rep"] = _rep(Th, Ta, G, meta, h, a, margin, res["p_home_raw"], seed)
        res["rep"]["source"] = "model"
    res["rotation_home"] = [dict(name=x["name"], exp_min=round(x["exp_min"], 1), avail=x["avail"],
                                 starter=x.get("starter", 0), status=x["status"]) for x in meta["rot_home"]]
    res["rotation_away"] = [dict(name=x["name"], exp_min=round(x["exp_min"], 1), avail=x["avail"],
                                 starter=x.get("starter", 0), status=x["status"]) for x in meta["rot_away"]]
    return res
