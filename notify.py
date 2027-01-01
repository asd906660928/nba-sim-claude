"""Telegram push for the unattended runs (`run.py auto`), and `run.py notify` to send one by hand.

Two messages a day, each sent once (data/state/notify_state.json remembers what went out):

  review  after yesterday's results are applied (post-game step): every game's score, whether the favourite
          covered (击穿) the closing spread, over / under, the model's pre-game probabilities and the paper ledger
  sim     in the first run within SIM_LEAD_MIN of the day's first tip-off, right after that run refreshed those games:
          every game's model score; for the spread and the total, the line's own probability (odds with the margin
          removed) next to the model's at that same line (pure model / blend), how far apart they are, how past calls
          that far from the line came in (back-test and live), and a verdict: the line is called off only when both
          records clearly favour the model; plus the injury report for rotation players (from the slate that run
          just fetched)

Needs the repository secrets TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID (passed to the workflow as environment
variables). Without them nothing is due and nothing is sent. A failed send is retried by the next run.
"""
import datetime as dt
import json
import os
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(ROOT, "data", "state")
INPUTS = os.path.join(ROOT, "data", "inputs")
ET = ZoneInfo("America/New_York")
SIM_LEAD_MIN = 100          # same as auto.REFRESH_WINDOW_MIN: the run that refreshes the first games also sends
STALE_MIN = 180             # a simulation older than this before tip-off is marked 未刷新
# market vs model: past games are grouped by how far the model's probability was from the line's
AGREE_PP = 0.04             # closer than this, the model agrees with the line
DEV_BUCKETS = [(0.0, 0.04), (0.04, 0.08), (0.08, 0.12), (0.12, 0.20), (0.20, 1.01)]
MAX_LEN = 3900              # Telegram allows 4096 characters per message
FOOTER = "盘口数据只用于模型评估，不构成投注建议。"
# injury lines in the simulation push: rotation players only (season minutes per game), most minutes first
STATUS_CN = {"Out": "缺阵", "Doubtful": "大概率缺阵", "Questionable": "出战成疑", "Day-To-Day": "每日观察",
             "Probable": "大概率出战"}
INJ_MIN_MPG = 12
INJ_MAX_PER_TEAM = 5


def _jload(p, d):
    if not os.path.exists(p):
        return d
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _jsave(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def configured():
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"))


# ------------------------------------------------------------------ formatting helpers
def _pc(p):
    return "—" if p is None else f"{p * 100:.0f}%"


def _line(x):
    return "—" if x is None else ("0" if x == 0 else f"{x:+g}")


def _tip_et(tip_utc):
    if not tip_utc:
        return None
    return dt.datetime.fromisoformat(tip_utc.replace("Z", "+00:00")).astimezone(ET)


def _fav(spread, away, home):
    """(favourite, handicap as a positive number) for a home-based spread; None when it is a pick'em."""
    if spread is None or spread == 0:
        return None, 0.0
    return (home, -spread) if spread < 0 else (away, spread)


def _fav_cover_p(p_home_cover, spread):
    if p_home_cover is None or spread is None or spread == 0:
        return p_home_cover
    return p_home_cover if spread < 0 else 1 - p_home_cover


# ------------------------------------------------------------------ review (yesterday)
def review_text(date_iso):
    plog = _jload(os.path.join(STATE, "prediction_log.json"), {"dates": {}})["dates"].get(date_iso, {})
    clog = _jload(os.path.join(STATE, "calibration_log.json"), {"days": []})["days"]
    day = next((d for d in clog if d.get("date") == date_iso), None)
    if not day or not day.get("games"):
        return None
    games = day["games"]
    n = len(games)
    won = sum(int(g.get("correct") or 0) for g in games)
    covers, fav_n, overs, cover_calls, cover_hits, total_calls, total_hits = 0, 0, 0, 0, 0, 0, 0
    body, worst = [], None
    for g in games:
        away, home, key = g["away"], g["home"], f"{g['away']}@{g['home']}"
        p = plog.get(key, {})
        mk, vm = p.get("market") or {}, p.get("vs_market") or {}
        am, at = g["act_margin"], g["act_total"]
        # favourite and spread result on the closing line (fallback: the line the model saw)
        cs = g.get("close_spread") if g.get("close_spread") is not None else mk.get("spread")
        fav, need = _fav(cs, away, home)
        if fav:
            fav_n += 1
            fm = am if fav == home else -am
            res = "击穿" if fm > need else ("走盘" if fm == need else "未击穿")
            covers += res == "击穿"
            spread_txt = f"热门 {fav} -{need:g}：{res}"
        elif cs is not None:
            spread_txt = f"平手盘：{'主' if am > 0 else '客'}队赢盘"
        else:
            spread_txt = "让分：无盘口"
        # the model's probability, on the line it was computed for
        ms = mk.get("spread")
        pc = _fav_cover_p(vm.get("p_cover_cur"), ms)
        if pc is not None:
            note = "" if ms == cs else f"，赛前线 {_line(ms)}"
            spread_txt += f"（模型击穿 {_pc(pc)}{note}）"
            if ms is not None and am + ms != 0:
                cover_calls += 1
                cover_hits += (vm["p_cover_cur"] > 0.5) == (am + ms > 0)
        ct = g.get("close_total") if g.get("close_total") is not None else mk.get("total")
        if ct is not None:
            ou = "大" if at > ct else ("小" if at < ct else "走盘")
            overs += ou == "大"
            total_txt = f"总分 {at} vs {ct:g}：{ou}"
        else:
            total_txt = f"总分 {at}"
        po, mt = vm.get("p_over_cur"), mk.get("total")
        if po is not None:
            total_txt += f"（模型大分 {_pc(po)}{'' if mt == ct else f'，赛前线 {mt:g}'}）"
            if mt is not None and at != mt:
                total_calls += 1
                total_hits += (po > 0.5) == (at > mt)
        err = abs(g["pred_margin"] - am)
        if worst is None or err > worst[0]:
            worst = (err, key, g["pred_margin"], am)
        body += [f"{key} {g['actual']}（模型 {g['pred']}）{'✓' if g.get('correct') else '✗'}",
                 f"  {spread_txt}", f"  {total_txt}"]
    md = dt.date.fromisoformat(date_iso).strftime("%m-%d")
    head = [f"🏀 {md} 复盘", f"胜负 {won}/{n}｜热门击穿 {covers}/{fav_n}｜大分 {overs}/{n}｜"
                             f"模型击穿判断 {cover_hits}/{cover_calls}｜大小判断 {total_hits}/{total_calls}", ""]
    tail = [""]
    try:
        import ledger as LG
        all_games = [g for d in clog if d.get("date", "") <= date_iso for g in d.get("games", [])]
        today, cum = LG.paper_summary(games), LG.paper_summary(all_games)

        def rec(s):
            return f"{s['w']}-{s['l']}" + (f"-{s['p']}" if s["p"] else "") + f" {s['net']:+.2f}$"
        tail.append(f"模拟账本 当天：让分 {rec(today['spread'])}｜大小 {rec(today['total'])}")
        tail.append(f"累计：让分 {rec(cum['spread'])}｜大小 {rec(cum['total'])}")
    except Exception:  # noqa: BLE001  (the ledger line is a nice-to-have)
        pass
    if worst:
        tail.append(f"分差误差最大：{worst[1]}（模型 {worst[2]:+.1f}，实际 {worst[3]:+d}，主队视角）")
    cum = day.get("cumulative") or {}
    if cum.get("n"):
        tail.append(f"累计 {cum['n']} 场：猜中 {cum['accuracy'] * 100:.1f}%，分差误差 {cum['margin_mae']:.1f}，"
                    f"总分误差 {cum['total_mae']:.1f}")
    tail.append(FOOTER)
    return "\n".join(head + body + tail)


# ------------------------------------------------------------------ injuries
def _player_mpg():
    """{normalised name: [(team, season minutes per game)]}, from the model's player table (raw snapshot +
    box-score updates + roster moves); players without a game this season are absent."""
    import model as M
    out = {}
    for p in M.load_players().values():
        gp = float(p.get("gp") or 0)
        if gp > 0:
            out.setdefault(M.norm_name(p.get("name") or ""), []).append((p.get("team"), float(p.get("min") or 0) / gp))
    return out


def injuries_by_team(date_iso):
    """{team: [(player, status_cn, mpg)]} from the day's slate (refreshed before tip-off), rotation players only.
    Long-term absentees who have not played this season are not listed: the model already plays without them.
    None when there is no injury report or no player table, so the message says nothing rather than "no injuries"."""
    slate = _jload(os.path.join(INPUTS, f"slate_{date_iso.replace('-', '')}.json"), {})
    if "injuries" not in slate:
        return None
    rows = [i for i in slate["injuries"] or [] if i.get("status") in STATUS_CN and i.get("player")]
    try:
        import model as M
        mpg = _player_mpg() if rows else {}
    except Exception:  # noqa: BLE001  (no player table: leave the injury lines out rather than fail the push)
        return None
    out = {}
    for i in rows:
        team = M.norm_team(i.get("team") or "")
        cands = mpg.get(M.norm_name(i["player"])) or []
        same = [m for t, m in cands if t == team]
        m = max(same or [m for _, m in cands] or [0.0])
        if m >= INJ_MIN_MPG:
            out.setdefault(team, []).append((i["player"], STATUS_CN[i["status"]], m))
    return {t: sorted(v, key=lambda r: -r[2]) for t, v in out.items()}


def _injury_line(inj, away, home):
    if inj is None:
        return []
    parts = []
    for team in (away, home):
        rows = inj.get(team) or []
        if rows:
            shown = "、".join(f"{n} {s}（{m:.0f}分钟）" for n, s, m in rows[:INJ_MAX_PER_TEAM])
            more = f" 等{len(rows)}人" if len(rows) > INJ_MAX_PER_TEAM else ""
            parts.append(f"{team} {shown}{more}")
    return ["  伤停：" + ("；".join(parts) if parts else "两队无主要伤停")]


# ------------------------------------------------------------------ market vs model
def _devig(odds_a, odds_b):
    """P(side a) from two American odds with the bookmaker's margin removed; None without odds."""
    if odds_a is None or odds_b is None:
        return None
    imp = [100 / (o + 100) if o > 0 else -o / (-o + 100) for o in (odds_a, odds_b)]
    return imp[0] / (imp[0] + imp[1])


def _wilson_lo(k, n, z=1.96):
    if n == 0:
        return 0.0
    p = k / n
    return (p + z * z / (2 * n) - z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5) / (1 + z * z / n)


def market_history():
    """Past model calls at the opening line, as (model probability, 1 if that outcome happened else 0):
    {"spread"|"total": {"回测": [...], "实盘": [...]}}. 回测 = leak-free back-test (data/state/backtest_pit.json),
    实盘 = the live record since the model went live (calibration_log). Pushes are left out. The lines were about
    -110 both ways, so the market's probability then was about 50%."""
    pit = _jload(os.path.join(STATE, "backtest_pit.json"), {}).get("rows") or []
    live = [g for d in _jload(os.path.join(STATE, "calibration_log.json"), {"days": []})["days"] for g in d["games"]]
    out = {}
    for market, pk, rk in (("spread", "p_cover_open", "cover_open"), ("total", "p_over_open", "over_open")):
        out[market] = {src: [(g[pk], 1 if g[rk] == 1 else 0) for g in rows
                             if g.get(pk) is not None and g.get(rk) in (1, -1)]
                       for src, rows in (("回测", pit), ("实盘", live))}
    return out


def _judge(p_model, p_market, hist, what, over_s, under_s):
    """(deviation line, verdict) for one market. `what` is 赢盘 / 兑现; over_s / under_s say which way the line errs.
    The line is called off only when, in both the back-test and the live record, past games with a deviation this
    large saw the model's side come in clearly more than half the time (95% lower bound above 50%)."""
    if p_model is None:
        return None, "模型没有这一项"
    mkt = 0.5 if p_market is None else p_market
    d = round((p_model - mkt) * 100)          # grouped by the deviation as shown, in whole percentage points
    dev_s = f"偏离 {d:+d}pp" if d else "偏离 0pp"
    if abs(d) / 100 < AGREE_PP:
        return None, f"模型与盘口基本一致（{dev_s}）"
    lo, hi = next(b for b in DEV_BUCKETS if b[0] <= abs(d) / 100 < b[1])
    rec, evidence = [], True
    for src in ("回测", "实盘"):
        sel = [(p, y) for p, y in hist.get(src, []) if lo <= abs(p - 0.5) < hi]
        k, n = sum((p > 0.5) == (y == 1) for p, y in sel), len(sel)
        if n:
            rec.append(f"{k / n * 100:.0f}%（{src} {n} 场）")
        evidence = evidence and n > 0 and _wilson_lo(k, n) > 0.5
    line = f"{dev_s}，历史上同等偏离时模型那边{what} " + "、".join(rec) if rec else f"{dev_s}，还没有同等偏离的历史记录"
    return line, ((under_s if d > 0 else over_s) if evidence else "没有证据表明盘口偏了")


# ------------------------------------------------------------------ simulation (today)
def sim_text(date_iso, now_utc=None):
    now_utc = now_utc or dt.datetime.now(dt.timezone.utc)
    games = _jload(os.path.join(STATE, "prediction_log.json"), {"dates": {}})["dates"].get(date_iso) or {}
    if not games:
        return None
    rows = sorted(((_tip_et(p.get("tip_utc")), key, p) for key, p in games.items()),
                  key=lambda r: (r[0] is None, r[0] or now_utc, r[1]))
    latest = max((p.get("created_utc") or "" for _, _, p in rows), default="")
    upd = dt.datetime.fromisoformat(latest).astimezone(ET).strftime("%H:%M") if latest else "—"
    md = dt.date.fromisoformat(date_iso).strftime("%m-%d")
    out, started = [f"🏀 {md} 模拟（{len(rows)} 场，数据更新于美东 {upd}）", ""], []
    inj = injuries_by_team(date_iso)
    hist = market_history()
    for tip, key, p in rows:
        away, home = key.split("@")
        mk, vm, bl = p.get("market") or {}, p.get("vs_market") or {}, p.get("blend") or {}
        tip_s = tip.strftime("%H:%M") if tip else "--:--"
        is_started = bool(p.get("locked") or (tip and tip <= now_utc))
        created = p.get("created_utc")
        stale = bool(not is_started and created and tip and
                     (tip - dt.datetime.fromisoformat(created)).total_seconds() / 60 > STALE_MIN)
        title = f"{tip_s} {key}" + ("（未刷新）" if stale else "")
        if is_started:
            started.append(f"{tip_s} {key} 已开赛（模型 {p['mean_away']:.0f}-{p['mean_home']:.0f}）")
            continue
        sp, osp = mk.get("spread"), mk.get("open_spread")
        p_home_mkt = _devig(mk.get("spread_odds_home"), mk.get("spread_odds_away"))
        odds_s = "赔率去水" if p_home_mkt is not None else "无赔率，按 50%"
        fav, need = _fav(sp, away, home)
        pm, pb = _fav_cover_p(vm.get("p_cover_cur"), sp), _fav_cover_p(bl.get("p_cover_cur"), sp)
        pk = _fav_cover_p(p_home_mkt, sp)
        if sp is None:
            spread_lines = ["让分：暂无盘口"]
        else:
            if fav:
                ofav, oneed = _fav(osp, away, home)
                open_s = f"{ofav} -{oneed:g}" if ofav else ("平手" if osp is not None else "—")
                head, side, at = f"热门 {fav} -{need:g}（初盘 {open_s}）", "击穿", f"-{need:g}"
                off = (f"盘口可能高估 {fav} 击穿", f"盘口可能低估 {fav} 击穿")
            else:
                head, side, at = f"平手盘（主队 {home}）", "主队赢盘", "平手盘"
                off = (f"盘口可能高估 {home} 赢盘", f"盘口可能低估 {home} 赢盘")
            dev_l, verdict = _judge(pm, pk, hist["spread"], "赢盘", *off)
            spread_lines = [head, f"{side}：盘口 {_pc(pk if pk is not None else 0.5)}（{odds_s}）｜"
                                  f"模型按 {at} 算 {_pc(pm)} / 融合 {_pc(pb)}"] + \
                           ([dev_l] if dev_l else []) + [f"判断：{verdict}"]
        tt, ot = mk.get("total"), mk.get("open_total")
        po, pbo = vm.get("p_over_cur"), bl.get("p_over_cur")
        if tt is None:
            total_lines = ["总分：暂无盘口"]
        else:
            p_over_mkt = _devig(mk.get("over_odds"), mk.get("under_odds"))
            dev_l, verdict = _judge(po, p_over_mkt, hist["total"], "兑现", "盘口可能高估大分", "盘口可能低估大分")
            open_t = f"（初盘 {ot:g}）" if ot is not None else ""
            total_lines = [f"总分 {tt:g}{open_t}｜大分：盘口 {_pc(p_over_mkt if p_over_mkt is not None else 0.5)}｜"
                           f"模型 {_pc(po)} / 融合 {_pc(pbo)}",
                           f"大小判断：{verdict}" + (f"｜{dev_l}" if dev_l else "")]
        mv = (p.get("movement") or {}).get("spread_vs_model")
        mv_s = {"with_model": "盘口走势与模型同向", "against_model": "盘口走势与模型反向"}.get(mv, "")
        out += [title, f"  模型 {p['mean_away']:.0f}-{p['mean_home']:.0f}（主胜 {_pc(p.get('p_home'))}）"] + \
               [f"  {x}" for x in spread_lines + total_lines] + ([f"  {mv_s}"] if mv_s else []) + \
               _injury_line(inj, away, home)
    if started:
        out += ([""] if len(out) > 2 else []) + started
    out += ["", "盘口概率由赔率去掉抽水得出；模型按盘口当前的让分和总分模拟。历史来自零泄漏回测（每天只用当天以前的数据）"
                "和实盘记录；同等偏离在回测和实盘里模型那边都明显超过一半时，才判断盘口可能偏了。"] + \
           ([f"伤停只列本季场均 {INJ_MIN_MPG} 分钟以上的球员，括号里是场均上场时间；本季还没出场的长期伤病不列。"]
                   if inj is not None else []) + [FOOTER]
    return "\n".join(out)


# ------------------------------------------------------------------ sending
def _chunks(text, limit=MAX_LEN):
    parts, cur = [], ""
    for ln in text.split("\n"):
        if cur and len(cur) + 1 + len(ln) > limit:
            parts.append(cur)
            cur = ln
        else:
            cur = f"{cur}\n{ln}" if cur else ln
    if cur:
        parts.append(cur)
    return parts


def telegram_send(text):
    """Sends text (split if long) to TELEGRAM_CHAT_ID. Raises on failure; never puts the token in a message."""
    token, chat = os.environ["TELEGRAM_BOT_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
    for part in _chunks(text):
        body = json.dumps(dict(chat_id=chat, text=part, disable_web_page_preview=True)).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                ok = json.loads(r.read().decode()).get("ok")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:200]
            raise RuntimeError(f"telegram HTTP {e.code}: {detail}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"telegram unreachable: {e.reason}") from None
        if not ok:
            raise RuntimeError("telegram answered ok=false")


# ------------------------------------------------------------------ what is due
def _yesterday(now_utc):
    return (now_utc.astimezone(ET).date() - dt.timedelta(days=1)).isoformat()


def due(now_utc=None, upcoming_tips=None):
    """What a run at now_utc should send. upcoming_tips: today's not-started tip-offs (UTC datetimes); read from
    the prediction log when omitted. Returns a list like ['review 2026-12-28', 'sim 2026-12-29']."""
    if not configured():
        return []
    now_utc = now_utc or dt.datetime.now(dt.timezone.utc)
    st = _jload(os.path.join(STATE, "notify_state.json"), {"review": {}, "sim": {}})
    out = []
    y = _yesterday(now_utc)
    applied = set(_jload(os.path.join(STATE, "meta.json"), {}).get("results_applied", []))
    if y in applied and y not in st["review"]:
        out.append(f"review {y}")
    t = now_utc.astimezone(ET).date().isoformat()
    if t not in st["sim"]:
        if upcoming_tips is None:
            games = _jload(os.path.join(STATE, "prediction_log.json"), {"dates": {}})["dates"].get(t) or {}
            upcoming_tips = [tp for tp in (_tip_et(g.get("tip_utc")) for g in games.values()) if tp and tp > now_utc]
        if upcoming_tips and (min(upcoming_tips) - now_utc).total_seconds() / 60 <= SIM_LEAD_MIN:
            out.append(f"sim {t}")
    return out


def send_due(now_utc=None, log=print, send=None):
    """Sends whatever is due (re-checked against the state written by this run) and records it. Returns notes."""
    send = send or telegram_send
    now_utc = now_utc or dt.datetime.now(dt.timezone.utc)
    path = os.path.join(STATE, "notify_state.json")
    st = _jload(path, {"review": {}, "sim": {}})
    notes = []
    for item in due(now_utc):
        kind, d = item.split()
        text = review_text(d) if kind == "review" else sim_text(d, now_utc)
        if not text:
            log(f"notify {item}: nothing to send yet")
            continue
        try:
            send(text)
        except Exception as e:  # noqa: BLE001  (retried by the next run)
            log(f"notify {item} failed: {e}")
            continue
        st[kind][d] = now_utc.isoformat(timespec="seconds")
        notes.append(f"telegram {item}")
    if notes:
        keep = (now_utc.astimezone(ET).date() - dt.timedelta(days=10)).isoformat()
        st = {k: {d: v for d, v in st[k].items() if d >= keep} for k in ("review", "sim")}
        _jsave(path, st)
    return notes


def cmd_notify(args):
    """run.py notify --kind test|review|sim [--date YYYY-MM-DD]: send now, whatever the state says (not recorded)."""
    if not configured():
        raise SystemExit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are not set")
    now = dt.datetime.now(dt.timezone.utc)
    if args.kind == "test":
        text = f"🏀 nba-sim-claude 推送已连通（{now.astimezone(ET):%m-%d %H:%M} 美东）"
    elif args.kind == "review":
        d = args.date or _yesterday(now)
        text = review_text(d) or f"{d} 还没有复盘数据（赛后校准尚未完成或当天没有比赛）"
    else:
        d = args.date or now.astimezone(ET).date().isoformat()
        text = sim_text(d, now) or f"{d} 还没有模拟数据"
    telegram_send(text)
    print(f"sent {args.kind} ({len(text)} chars)")
