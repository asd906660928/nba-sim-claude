# nba-sim-claude · NBA 比赛模拟模型

逐回合（possession-level）蒙特卡洛比赛模拟器：球员能力值、球队战术、教练轮换习惯、裁判尺度、伤病与近期状态全部进入模型；每天赛前模拟并记录，赛后用真实赛果校准、迭代。

这是一个**独立项目**：只读写本仓库，不依赖也不修改任何其他仓库（例如 `nba-sim-model`）。

## 自动运行（GitHub Actions）

| 工作流 | 触发 | 做什么 |
|---|---|---|
| `auto` | 每 30 分钟（:07 / :37）+ 清晨 3 次 | `run.py auto` 按美东时间和每场开赛时间判断：赛后校准、09:30 后的主预测、开赛前 100 分钟内的临场刷新、Telegram 推送 |
| `backtest` | 手动 + 每周一 | 零泄漏滚动回测（`pit.py`），首次会下载整季技术统计和逐回合数据 |
| `tests` | 每次推送 | 单元测试 + 引擎统计检验 |
| `notify` | 手动 | 立刻发一条 Telegram：连通测试 / 复盘 / 当天模拟（不记录、不提交） |

**为什么每 30 分钟跑一次、刷新窗口是 100 分钟**：GitHub 的定时任务在高峰期经常晚 5–30 分钟、偶尔一小时以上才开始，整点最拥挤，所以用 :07 / :37。每场比赛在开赛前 100 分钟进入刷新窗口，正常会在开赛前 60–90 分钟和 20–40 分钟各刷新一次；即使某次运行晚了一小时，也仍在开赛前。开赛后预测立即锁定，再晚的运行也不会改动已开赛的比赛。

- 模型状态、输入、日报提交到默认分支（`data/`、`reports/`）。
- 看板数据（体积大）只放在 `dashboard` 分支，每次强制覆盖为一个提交，不会让仓库历史膨胀。
- 本仓库是公开的（公开仓库的 Actions 不计分钟数）。**个人投注记录不放在这里**：它只保存在私有的 Claude 看板里，由那边的同步任务用本仓库的赛果结算（`run.py private-ledger`）。仓库里的账本只有模型的模拟账本。

日报：`reports/YYYY-MM-DD.md`（`reports/latest.md` 是最新一份）。

## Telegram 推送

`auto` 每天发两条消息到你的 Telegram 机器人（`notify.py`，发过的记在 `data/state/notify_state.json`，每条只发一次，失败的下一次运行重试）：

- **复盘**：前一天的赛后校准完成后（通常美东清晨）。每场比分、热门是否击穿收盘让分、大小分、模型赛前的击穿概率与大分概率、模拟账本。
- **当天模拟**：当天第一场开赛前 100 分钟内的第一次运行，在刷新完那几场之后发（通常开赛前 1–1.5 小时）。每场模型比分、主胜率；让分和总分各给出盘口概率（赔率去掉抽水）和模型按同一条线算的概率（纯模型 / 融合）、两者相差多少，以及历史上同等偏离时模型那边的命中率（零泄漏回测和实盘分开列）。只有回测和实盘里模型那边都明显超过一半（95% 区间下限高于 50%）时，才判断「盘口可能高估 / 低估」，否则写「没有证据表明盘口偏了」。另有盘口走势和两队伤停（这次运行刚抓的伤病名单，只列本季场均 12 分钟以上的球员，附状态和场均时间）；当时还没做开赛前刷新的晚场标「未刷新」。

设置：
1. 在 Telegram 找 @BotFather 用 `/newbot` 建机器人，拿到 token；给机器人发一条消息，再打开 `https://api.telegram.org/bot<token>/getUpdates`，里面 `"chat":{"id":...}` 就是 chat id（群组的 id 是负数）。
2. 仓库 Settings → Secrets and variables → Actions → New repository secret，添加 `TELEGRAM_BOT_TOKEN` 和 `TELEGRAM_CHAT_ID`。
3. Actions → `notify` → Run workflow（kind 选 test）发一条连通测试。

没有这两个 secret 时不推送，其余流程照常。

## 目录

| 路径 | 作用 |
|---|---|
| `engine/sim.c` | C 语言逐回合引擎（换人、体能、犯规麻烦、战术犯规、加时、垃圾时间、关键时刻阵容、比分效应） |
| `engine/simlib.py` | ctypes 接口，首次运行自动编译 `libsim.so`（需要 gcc） |
| `model.py` | 球员能力值（收缩估计）、球队战术画像、教练倾向、裁判岭回归、轮换与首发预测、比赛输入组装 |
| `predict.py` | 每场 4000 次模拟、汇总、挑选代表性一场并生成中文实况 |
| `calibrate.py` | 联盟级校准、球队残差校准、回测、温度拟合、每日在线更新、盘口回测 |
| `market.py` | 盘口：初盘 / 当前盘规范化、独赢去水胜率、赢盘与大分概率、以初盘为锚的融合模拟、模型 vs 盘口评估、融合权重估计 |
| `ledger.py` | 账本：用户实际投注（固定 5 / 10 美元）与模型模拟账本（每场虚拟 5 美元），赛后自动结算 |
| `run.py` | 命令行入口 |
| `auto.py` | 无人值守调度：根据美东时间和开赛时间决定赛后 / 主预测 / 临场刷新 |
| `notify.py` | Telegram 推送：复盘与当天模拟的文字、何时该发、发送 |
| `report.py` | 中文日报 |
| `pit.py` | 零泄漏滚动回测：按日期只用此前的比赛重建全部数据（技术统计 + 逐回合投篮区域） |
| `tests/` | 单元测试（`python -m unittest discover -s tests`） |
| `.github/workflows/` | 自动运行、登记投注、回测、测试 |
| `fetch_data.py` | 有网络时直接从 cdn.nba.com / official.nba.com / ESPN 生成每日输入 |
| `collect.js` | 无法直连时，在 nba.com 页面里运行，生成同样的输入（JSON） |
| `data/raw/` | 赛季基础数据快照（球员、球队、裁判、比赛、近期出场）；`lines_hist.csv` 历史初盘 / 收盘（每天赛后自动追加） |
| `data/state/` | 模型状态：参数、预测日志、校准记录、球员增量、交易记录 |
| `data/inputs/` | 每日输入：`slate_YYYYMMDD.json`（赛程 / 裁判 / 伤病）、`results_YYYYMMDD.json`（赛果 + 技术统计） |
| `site/` | 看板页面与导出的数据 |

## 每日流程

```bash
# 1. 生成输入（任选其一）
python run.py fetch --date 2026-12-18                 # 有网络
python run.py split --file collected.json \
   --refs '{"POR@IND":["裁判1","裁判2","裁判3"]}'      # collect.js 的输出 + 裁判安排
# 2. 赛后校准（前一天）
python run.py results --date 2026-12-17
# 3. 赛前预测（当天，已开赛的比赛自动跳过）
python run.py predict --date 2026-12-18 --nsim 4000
# 4. 导出看板数据
python run.py export
```

无人值守：`python run.py auto`（`--plan` 只显示这次该做什么）。预测在开赛时锁定（`prediction_log.json` 里的 `locked`），之后任何运行都不会覆盖。

零泄漏回测：`python run.py pit-sync`（下载 / 增量更新整季数据和历史盘口）→ `python run.py pit-backtest [--start --end]`，结果在 `reports/backtest_pit.md` 和看板“校准与回测”页。

首次使用或刷新整季基础数据后：`python run.py init`（联盟校准 + 球队校准 + 回测 + 温度 + 盘口回测）。注意 `init` 的回测是样本内的，判断模型好坏请看零泄漏回测。
单独重跑盘口回测：`python run.py market-backtest`。

## 盘口对照（只用于模型评估，不构成投注建议）

- 当天：DraftKings 初盘 / 当前盘的让分、总分、独赢（ESPN scoreboard），NBA 官方赔率源 `cdn.nba.com/static/json/liveData/odds/odds_todaysGames.json` 的让分与独赢。
- 前一天：ESPN `summary?event=` 的 `pickcenter` 给出初盘和收盘，赛后写进 `results_*.json` 的 `odds` 并追加到 `lines_hist.csv`。
- 每场两套模拟：纯模型；融合模拟（目标 = 权重 × 模型 + (1 − 权重) × 初盘，调两队命中率系数让平均分差和总分落在目标上）。
- 赛后比较纯模型 / 初盘 / 收盘 / 融合的误差，用全部赛前记录重估融合权重（向先验 0.35 收缩，范围 0.05–0.8）。
- 盘口走势（`market.movement`）：初盘 → 当前盘的让分、总分、独赢隐含胜率变化，两家是否同向，走势与模型同向还是反向，与上一次模拟相比模型的变化；`move_base_rates` 用历史初盘 / 收盘 / 赛果统计走势事后兑现的比例（附 95% 区间）。

## 账本

```bash
# 记录一笔实际投注（让分 / 大小分 / 独赢；赔率可写美式 -110 或小数 1.91；不写赔率按 -110）
python run.py bet add --date 2026-12-18 --game OKC@CHA --market spread --pick OKC --line -4.5 --odds -104 --stake 5
python run.py bet add --date 2026-12-18 --game CLE@DET --market total --pick over --line 222.5 --stake 10
python run.py bet add --date 2026-12-18 --game GSW@TOR --market ml --pick TOR --odds 1.87 --stake 5
python run.py bet list          # 查看；赛后 results 命令会自动结算
python run.py bet remove --id 3 # 记错时删除
```
- 让分的 `--line` 写所选球队那一边的盘口（OKC -4.5 / CHA +4.5）。金额只接受 5 或 10。
- 模型模拟账本：每场取预测当时的 DraftKings 让分和总分，按模型站的一边记虚拟 5 美元，用当时的赔率结算（未知时按 -110）。从 2026-12-18 开始。

## 输入格式

`slate_YYYYMMDD.json`
```json
{"date":"2026-12-18","games":[{"gid":"0022600384","home":"BOS","away":"NYK","tip_utc":"2026-12-19T00:30:00Z","refs":["A","B","C"]}],
 "injuries":[{"team":"BOS","player":"Jayson Tatum","status":"Questionable","note":"ankle"}],
 "roster_moves":[{"pid":203932,"player":"Aaron Gordon","to":"LAC","date":"2026-12-16"}],
 "odds":{"NYK@BOS":{"book":"DraftKings","open_spread":-3.5,"spread":-4.5,"open_total":224.5,"total":223.5,
   "ml_home_open":-160,"ml_home":-185,"ml_away_open":135,"ml_away":154,
   "nba":{"book":"Caliente","open_spread":-3.5,"spread":-4.5,"dec_home_open":1.62,"dec_home":1.55,"dec_away_open":2.35,"dec_away":2.5}}}}
```
状态与出场概率：Out 0、Doubtful 15%、Questionable 50%、Day-To-Day 65%、Probable 88%、Available 100%。

`results_YYYYMMDD.json`：每场 `home, away, hpts, apts`，可选 `hposs, aposs, hfta, afta, hpf, apf, refs, players`；`players` 每行可以是对象，也可以是紧凑数组
`[pid, name, team, min, pts, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb, ast, stl, blk, tov, pf, starter]`。
可选 `odds`：`{"AWAY@HOME":{"open_spread","close_spread","open_total","close_total","ml_home_open","ml_home_close","ml_away_open","ml_away_close"}}`（让分以主队为准，负数 = 主队让分）。
