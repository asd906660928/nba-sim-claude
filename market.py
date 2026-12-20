"""
Betting-market lines (spread / total / moneyline, opening and current) as a benchmark and anchor.

* view()           - normalise one game's lines (home perspective) + de-vigged market win probability
* line_probs()     - P(home covers) and P(over) from a simulated margin / total distribution
* anchor()         - find team efficiency multipliers so the simulation's mean margin and total hit a target
* evaluate()       - model vs opening line vs closing line vs blend: errors and side-of-line hit rates
* fit_blend()      - learn how much weight the model deserves against the opening line (shrunk to a prior)

Lines are used only to evaluate and anchor the model.
"""
import csv
import os

import numpy as np

from engine import simlib

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")


def american_prob(ml):
    if ml is None:
        return None
    ml = float(ml)
    return -ml / (-ml + 100.0) if ml < 0 else 100.0 / (ml + 100.0)


def devig(ph, pa):
    if ph is None or pa is None:
        return None
    s = ph + pa
    return ph / s if s > 0 else None


def fnum(x):
    try:
        return None if x is None or x == "" else float(x)
    except (TypeError, ValueError):
        return None


def view(o):
    """o: raw odds dict for one game (home handicap convention: -5.5 = home favoured by 5.5)."""
    if not o:
        return None
    sp_o, sp = fnum(o.get("open_spread")), fnum(o.get("spread"))
    to, t = fnum(o.get("open_total")), fnum(o.get("total"))
    if sp_o is None:
        sp_o = sp
    if sp is None:
        sp = sp_o
    if to is None:
        to = t
    if t is None:
        t = to
    if sp_o is None and to is None:
        return None
    v = dict(book=o.get("book", ""), open_spread=sp_o, spread=sp, open_total=to, total=t,
             mkt_margin_open=None if sp_o is None else -sp_o, mkt_margin=None if sp is None else -sp,
             p_home_open=devig(american_prob(fnum(o.get("ml_home_open"))), american_prob(fnum(o.get("ml_away_open")))),
             p_home=devig(american_prob(fnum(o.get("ml_home"))), american_prob(fnum(o.get("ml_away")))))
    for k in ("spread_odds_home", "spread_odds_away", "over_odds", "under_odds"):
        if fnum(o.get(k)) is not None:
            v[k] = fnum(o.get(k))
    n = o.get("nba")
    if n:
        dh, da = fnum(n.get("dec_home")), fnum(n.get("dec_away"))
        dho, dao = fnum(n.get("dec_home_open")), fnum(n.get("dec_away_open"))
        v["nba"] = dict(book=n.get("book", ""), open_spread=fnum(n.get("open_spread")), spread=fnum(n.get("spread")),
                        p_home_open=devig(1 / dho, 1 / dao) if dho and dao else None,
                        p_home=devig(1 / dh, 1 / da) if dh and da else None)
    for k in ("p_home_open", "p_home"):
        if v[k] is not None:
            v[k] = round(v[k], 4)
    return v


def line_probs(margin, total, mv):
    """margin = home - away (array), total (array)."""
    out = {}
    if mv is None:
        return out
    for tag, s, t in (("open", mv.get("open_spread"), mv.get("open_total")), ("cur", mv.get("spread"), mv.get("total"))):
        if s is not None:
            x = margin + s
            push = float((x == 0).mean())
            out[f"p_cover_{tag}"] = round(float((x > 0).mean()) / max(1e-9, 1 - push), 4)
        if t is not None:
            push = float((total == t).mean())
            out[f"p_over_{tag}"] = round(float((total > t).mean()) / max(1e-9, 1 - push), 4)
    return out


def blend_targets(model_margin, model_total, mv, w_m, w_t):
    mm = mv.get("mkt_margin_open") if mv.get("mkt_margin_open") is not None else mv.get("mkt_margin")
    mt = mv.get("open_total") if mv.get("open_total") is not None else mv.get("total")
    tm = model_margin if mm is None else w_m * model_margin + (1 - w_m) * mm
    tt = model_total if mt is None else w_t * model_total + (1 - w_t) * mt
    return tm, tt


def anchor(Th, Ta, G, target_margin, target_total, seed, iters=4, n=900):
    """Scale each side's offensive make-probability multiplier until the mean score hits the target."""
    base_h, base_a = Th.off_mult, Ta.off_mult
    fh = fa = 1.0
    for it in range(iters):
        Th.off_mult, Ta.off_mult = base_h * fh, base_a * fa
        o = simlib.run(Th, Ta, G, n, seed + 7000 + it, want_box=False)
        h, a = o["scores"][:, 0].mean(), o["scores"][:, 1].mean()
        th, ta = (target_total + target_margin) / 2.0, (target_total - target_margin) / 2.0
        fh *= (th / h) ** 1.2
        fa *= (ta / a) ** 1.2
        fh, fa = float(np.clip(fh, 0.75, 1.3)), float(np.clip(fa, 0.75, 1.3))
    Th.off_mult, Ta.off_mult = base_h * fh, base_a * fa
    return fh, fa


# ------------------------------------------------------------------ evaluation
def side(x, eps=1e-9):
    return 0 if abs(x) < eps else (1 if x > 0 else -1)


def evaluate(rows):
    """rows need act_margin, act_total, model_margin, model_total and any of open_spread, close_spread,
    open_total, close_total, blend_margin, blend_total."""
    res = {}
    def mae(pred_key, act_key, transform=lambda r, v: v):
        xs = [abs(transform(r, r[pred_key]) - r[act_key]) for r in rows if r.get(pred_key) is not None]
        return (round(float(np.mean(xs)), 2), len(xs)) if xs else (None, 0)
    res["margin_mae_model"], res["n_margin"] = mae("model_margin", "act_margin")
    res["margin_mae_open"], _ = mae("open_spread", "act_margin", lambda r, v: -v)
    res["margin_mae_close"], res["n_close"] = mae("close_spread", "act_margin", lambda r, v: -v)
    res["margin_mae_blend"], _ = mae("blend_margin", "act_margin")
    res["total_mae_model"], res["n_total"] = mae("model_total", "act_total")
    res["total_mae_open"], _ = mae("open_total", "act_total")
    res["total_mae_close"], _ = mae("close_total", "act_total")
    res["total_mae_blend"], _ = mae("blend_total", "act_total")
    # side of the opening line: does the actual result land where the model leaned?
    hit = tot = big_hit = big_tot = 0
    for r in rows:
        if r.get("open_spread") is None:
            continue
        lean = side(r["model_margin"] + r["open_spread"])
        act = side(r["act_margin"] + r["open_spread"])
        if lean == 0 or act == 0:
            continue
        tot += 1; hit += int(lean == act)
        if abs(r["model_margin"] + r["open_spread"]) >= 3:
            big_tot += 1; big_hit += int(lean == act)
    res["spread_side_hit"] = round(hit / tot, 3) if tot else None
    res["spread_side_n"] = tot
    res["spread_side_hit_3plus"] = round(big_hit / big_tot, 3) if big_tot else None
    res["spread_side_n_3plus"] = big_tot
    hit = tot = 0
    for r in rows:
        if r.get("open_total") is None:
            continue
        lean = side(r["model_total"] - r["open_total"])
        act = side(r["act_total"] - r["open_total"])
        if lean == 0 or act == 0:
            continue
        tot += 1; hit += int(lean == act)
    res["total_side_hit"] = round(hit / tot, 3) if tot else None
    res["total_side_n"] = tot
    # winners: model vs market favourite at the open
    mw = [int(side(r["model_margin"]) == side(r["act_margin"])) for r in rows if r.get("act_margin")]
    kw = [int(side(-r["open_spread"]) == side(r["act_margin"])) for r in rows
          if r.get("open_spread") not in (None, 0) and r.get("act_margin")]
    res["winner_model"] = round(float(np.mean(mw)), 3) if mw else None
    res["winner_open_fav"] = round(float(np.mean(kw)), 3) if kw else None
    return res


def fit_blend(rows, kind="margin", w0=0.3, k=60.0):
    """Least-squares weight of the model vs the opening line, shrunk towards w0 with k pseudo-games."""
    num = den = 0.0; n = 0
    for r in rows:
        if kind == "margin":
            if r.get("open_spread") is None:
                continue
            mkt, mod, act = -r["open_spread"], r["model_margin"], r["act_margin"]
        else:
            if r.get("open_total") is None:
                continue
            mkt, mod, act = r["open_total"], r["model_total"], r["act_total"]
        d = mod - mkt
        num += (act - mkt) * d; den += d * d; n += 1
    if n == 0 or den <= 0:
        return w0, 0
    # a weight outside [0, 1] has no meaning (negative = bet against the model); with a few dozen games the raw
    # slope is very noisy, so bound it before shrinking towards the prior
    w_hat = float(np.clip(num / den, 0.0, 1.0))
    w = (n * w_hat + k * w0) / (n + k)
    return float(np.clip(w, 0.05, 0.8)), n


def load_hist_lines():
    out = {}
    path = os.path.join(RAW, "lines_hist.csv")
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="|"):
            d = r["date"]; date = f"{d[:4]}-{d[4:6]}-{d[6:]}"
            out[(date, r["game"])] = dict(open_spread=fnum(r["open_spread_home"]), close_spread=fnum(r["close_spread_home"]),
                                         open_total=fnum(r["open_total"]), close_total=fnum(r["close_total"]))
    return out


# ------------------------------------------------------------------ line movement
def _sg(x, eps=1e-9):
    return 0 if x is None or abs(x) < eps else (1 if x > 0 else -1)


def history_rows(bt_market_rows, calib_games):
    """Games with opening + closing lines and a final score, deduplicated by (date, game)."""
    out = {}
    for r in list(bt_market_rows or []) + list(calib_games or []):
        if r.get("open_spread") is None or r.get("close_spread") is None or r.get("act_margin") is None:
            continue
        out[(r.get("date"), r["away"], r["home"])] = r
    return list(out.values())


def move_base_rates(rows, thr=1.0):
    """How often the result lands on the side the line moved to (opening -> closing), against the opening
    line and against the closing line; and how the model's side did when the move went with / against it."""
    def rate(k, n):
        from ledger import wilson
        lo, hi = wilson(k, n)
        return dict(k=k, n=n, rate=round(k / n, 3) if n else None, ci_lo=lo, ci_hi=hi)
    sp_open, sp_close, with_m, against_m = [0, 0], [0, 0], [0, 0], [0, 0]
    to_open, to_close = [0, 0], [0, 0]
    for r in rows:
        mv = r["close_spread"] - r["open_spread"]          # <0: moved toward home
        if abs(mv) >= thr:
            d = -_sg(mv)                                      # +1 home, -1 away
            a = _sg(r["act_margin"] + r["open_spread"])
            if a:
                sp_open[1] += 1; sp_open[0] += int(a == d)
            c = _sg(r["act_margin"] + r["close_spread"])
            if c:
                sp_close[1] += 1; sp_close[0] += int(c == d)
            lean = _sg(r.get("model_margin", 0) + r["open_spread"])
            if lean and a:
                tgt = with_m if lean == d else against_m
                tgt[1] += 1; tgt[0] += int(a == lean)
        if r.get("open_total") is not None and r.get("close_total") is not None and r.get("act_total") is not None:
            tm = r["close_total"] - r["open_total"]
            if abs(tm) >= thr:
                d = _sg(tm)
                a = _sg(r["act_total"] - r["open_total"])
                if a:
                    to_open[1] += 1; to_open[0] += int(a == d)
                c = _sg(r["act_total"] - r["close_total"])
                if c:
                    to_close[1] += 1; to_close[0] += int(c == d)
    return dict(threshold=thr, n_games=len(rows), spread_follow_open=rate(*sp_open), spread_follow_close=rate(*sp_close),
                model_when_move_with=rate(*with_m), model_when_move_against=rate(*against_m),
                total_follow_open=rate(*to_open), total_follow_close=rate(*to_close))


def movement(mv, model_margin, model_total, home_cn="主队", away_cn="客队", prev=None):
    """Describe how the lines moved from the open and how that sits against the model."""
    if not mv:
        return None
    sp_o, sp, to, t = mv.get("open_spread"), mv.get("spread"), mv.get("open_total"), mv.get("total")
    out = dict(spread_move=None if sp is None or sp_o is None else round(sp - sp_o, 1),
               total_move=None if t is None or to is None else round(t - to, 1),
               p_home_open=mv.get("p_home_open"), p_home=mv.get("p_home"))
    n = mv.get("nba") or {}
    out["nba_move"] = None if n.get("spread") is None or n.get("open_spread") is None else round(n["spread"] - n["open_spread"], 1)
    s1, s2 = _sg(out["spread_move"] or 0, 0.25), _sg(out["nba_move"] or 0, 0.25)
    out["books_agree"] = None if out["nba_move"] is None else ("same" if s1 == s2 else ("partial" if 0 in (s1, s2) else "opposite"))
    lean = None if sp_o is None else model_margin + sp_o          # >0: model likes home vs the opening line
    out["model_edge_open"] = None if lean is None else round(lean, 1)
    tlean = None if to is None else model_total - to
    out["model_total_edge_open"] = None if tlean is None else round(tlean, 1)
    rel = None
    if out["spread_move"] is not None and abs(out["spread_move"]) >= 0.5 and lean is not None and abs(lean) >= 0.5:
        rel = "with_model" if -_sg(out["spread_move"]) == _sg(lean) else "against_model"
    out["spread_vs_model"] = rel
    trel = None
    if out["total_move"] is not None and abs(out["total_move"]) >= 0.5 and tlean is not None and abs(tlean) >= 0.5:
        trel = "with_model" if _sg(out["total_move"]) == _sg(tlean) else "against_model"
    out["total_vs_model"] = trel
    if prev:
        if prev.get("spread") is not None and sp is not None:
            out["market_shift_since_prev"] = round(prev["spread"] - sp, 1) + 0.0      # + = toward home
        if prev.get("model_margin") is not None:
            out["model_shift_since_prev"] = round(model_margin - prev["model_margin"], 1)
        out["prev_utc"] = prev.get("created_utc")
    # plain-language notes
    hc = lambda x: "—" if x is None else ("主" + ("+" if x > 0 else "") + f"{x:g}")
    notes = []
    if out["spread_move"] is not None:
        m = out["spread_move"]
        who = home_cn if m < 0 else away_cn
        notes.append(f"让分 {hc(sp_o)} → {hc(sp)}" + ("，基本没动" if abs(m) < 0.5 else f"，向{who}移动 {abs(m):g} 分"))
    if out["books_agree"] == "opposite":
        notes.append("NBA 官方赔率源的让分朝相反方向走，两家不一致，信号偏弱")
    elif out["books_agree"] == "same" and out["spread_move"] and abs(out["spread_move"]) >= 0.5:
        notes.append("NBA 官方赔率源同方向移动，两家一致")
    if out["total_move"] is not None:
        m = out["total_move"]
        notes.append(f"总分 {to:g} → {t:g}" + ("，基本没动" if abs(m) < 0.5 else f"，{'升' if m > 0 else '降'} {abs(m):g} 分"))
    if out["p_home_open"] is not None and out["p_home"] is not None:
        notes.append(f"独赢去水后主胜率 {out['p_home_open'] * 100:.1f}% → {out['p_home'] * 100:.1f}%")
    if lean is not None:
        if abs(lean) < 0.5:
            notes.append("模型和初盘的分差判断基本一致")
        else:
            notes.append(f"模型相对初盘更看好{home_cn if lean > 0 else away_cn} {abs(lean):.1f} 分")
    if rel == "with_model":
        notes.append("让分走向和模型一致：市场后来的资金和信息与模型同向")
    elif rel == "against_model":
        notes.append("让分朝模型的反方向走：市场可能掌握模型没有的信息（伤病、轮换、休息），模型这边的判断要打折扣")
    if trel == "with_model":
        notes.append("总分走向和模型一致")
    elif trel == "against_model":
        notes.append("总分朝模型的反方向走")
    if out.get("model_shift_since_prev") is not None and abs(out["model_shift_since_prev"]) >= 0.5:
        notes.append(f"与上次模拟相比，模型分差变化 {out['model_shift_since_prev']:+.1f}（伤病名单更新）")
    out["notes"] = notes
    return out
