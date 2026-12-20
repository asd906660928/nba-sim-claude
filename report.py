"""Chinese daily report (reports/YYYY-MM-DD.md), rewritten after every automated step."""
import datetime as dt
import os
from zoneinfo import ZoneInfo

from model import ROOT, STATE, TEAM_CN, jload

OUT = os.path.join(ROOT, "out")
ET = ZoneInfo("America/New_York")
SITE = os.path.join(ROOT, "site", "data")


def _pc(x):
    return "—" if x is None else f"{x * 100:.1f}%"


def _hc(x):
    return "—" if x is None else (f"+{x:g}" if x > 0 else f"{x:g}")


def write_daily(date_iso, did=None, log=print):
    ymd = date_iso.replace("-", "")
    L = [f"# NBA 模拟日报 {date_iso}", ""]
    now_et = dt.datetime.now(dt.timezone.utc).astimezone(ET)
    L.append(f"更新时间：{now_et:%m-%d %H:%M}（美东）" + (f"；本次运行：{'；'.join(did)}" if did else ""))
    L.append("")
    # yesterday's calibration
    clog = jload(os.path.join(STATE, "calibration_log.json"), {"days": []})
    if clog["days"]:
        d = clog["days"][-1]
        L += [f"## 赛果对比（{d['date']}）", "", "| 比赛（客@主） | 预测比分 | 实际比分 | 胜负 |", "|---|---|---|---|"]
        for g in d["games"]:
            L.append(f"| {g['away']}@{g['home']} | {g['pred']} | {g['actual']} | {'✓' if g['correct'] else '✗'} |")
        day, cum, pr = d.get("day", {}), d.get("cumulative", {}), d.get("params", {})
        L += ["", f"当天猜中 {_pc(day.get('accuracy'))}，Brier {day.get('brier', 0):.3f}；累计 {cum.get('n', 0)} 场猜中 "
                  f"{_pc(cum.get('accuracy'))}，分差误差 {cum.get('margin_mae', 0):.1f}，总分误差 {cum.get('total_mae', 0):.1f}；"
                  f"模型版本 v{pr.get('version', '—')}。", ""]
        mk = d.get("market") or {}
        if mk:
            L.append(f"对比盘口（{mk.get('n_margin', 0)} 场）：分差误差 模型 {mk.get('margin_mae_model')} / 初盘 "
                     f"{mk.get('margin_mae_open')} / 收盘 {mk.get('margin_mae_close')}；总分误差 模型 {mk.get('total_mae_model')} / "
                     f"初盘 {mk.get('total_mae_open')} / 收盘 {mk.get('total_mae_close')}。")
            L.append("")
    # today's predictions
    pr = jload(os.path.join(OUT, f"predictions_{ymd}.json")) or jload(os.path.join(SITE, f"pred_{ymd}.json"))
    if pr and pr.get("games"):
        L += [f"## 今日预测（{date_iso}）", "",
              "| 比赛（客@主） | 开赛（美东） | 模型比分 | 主胜率 | 分差 / 总分 | 初盘 → 当前（让分 / 总分） | 融合比分 |",
              "|---|---|---|---|---|---|---|"]
        for g in pr["games"]:
            tip = g.get("tip_utc")
            tip_et = (dt.datetime.fromisoformat(tip.replace("Z", "+00:00")).astimezone(ET).strftime("%H:%M")
                      if tip else "—")
            m, b = g.get("market") or {}, g.get("blend") or {}
            line = (f"主{_hc(m.get('open_spread'))}→{_hc(m.get('spread'))} / {m.get('open_total', '—')}→{m.get('total', '—')}"
                    if m else "—")
            bl = f"{b['mean_away']:.0f}-{b['mean_home']:.0f}（主胜 {_pc(b.get('p_home'))}）" if b else "—"
            L.append(f"| {g['away']}@{g['home']} | {tip_et} | {g['mean_away']:.1f}-{g['mean_home']:.1f} | {_pc(g['p_home'])} | "
                     f"{g['margin']:+.1f} / {g['total']:.1f} | {line} | {bl} |")
        L.append("")
        mv = [g for g in pr["games"] if (g.get("movement") or {}).get("notes")]
        if mv:
            L += ["## 盘口走势", ""]
            for g in mv:
                L.append(f"- **{g['away']}@{g['home']}**：" + "；".join(g["movement"]["notes"]))
            br = pr.get("move_base_rates") or {}
            so, ag = br.get("spread_follow_open") or {}, br.get("model_when_move_against") or {}
            if so.get("n"):
                L.append(f"- 历史参考：让分移动 ≥1 分时，结果落在移动方向的比例 {_pc(so.get('rate'))}（{so['k']}/{so['n']}）；"
                         f"走势与模型反向时，模型那边命中 {_pc(ag.get('rate'))}（{ag.get('k', 0)}/{ag.get('n', 0)}）。样本还小。")
            L.append("")
        inj = []
        for g in pr["games"]:
            for side in ("out_away", "out_home"):
                for x in g.get(side) or []:
                    inj.append(f"{x['name']}（{x['status']}）")
        if inj:
            L += ["伤停：" + "、".join(inj[:40]), ""]
    # ledgers
    led = jload(os.path.join(SITE, "ledger.json"), {})
    if led:
        A = (led.get("bets_summary") or {}).get("all") or {}
        P = led.get("paper") or {}
        L += ["## 账本", ""]
        if A.get("n") or A.get("pending"):
            L.append(f"- 你的投注：已结算 {A.get('w', 0)}-{A.get('l', 0)}-{A.get('p', 0)}，累计净盈亏 {A.get('net', 0):+.2f} 美元，"
                     f"待结算 {A.get('pending', 0)} 笔")
        for k, nm in (("spread", "让分"), ("total", "大小分")):
            x = P.get(k) or {}
            if x.get("n"):
                L.append(f"- 模型模拟账本 {nm}：{x['w']}-{x['l']}-{x['p']}，虚拟净盈亏 {x['net']:+.2f} 美元")
        L.append("")
    L += ["盘口数据只用于模型评估与对照，不构成投注建议。", ""]
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    path = os.path.join(ROOT, "reports", f"{date_iso}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    with open(os.path.join(ROOT, "reports", "latest.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    log(f"report -> {path}")
    return path
