// Run inside a page on https://www.nba.com (any page) with a JavaScript console / javascript tool.
// Set DATE (today, ET) first. Returns {slate, results} JSON text ready to save as
// data/inputs/slate_YYYYMMDD.json and data/inputs/results_YYYYMMDD(yesterday).json.
// Referee crews are not reachable from nba.com by script: fill slate.games[].refs from
// https://official.nba.com/referee-assignments/ (posted ~9am ET), or leave them empty.
// Betting lines (model evaluation only): ESPN/DraftKings opening + current spread, total and moneyline for today,
// opening + closing lines for yesterday (ESPN summary 'pickcenter'), and the NBA odds feed (cdn.nba.com) for today.
const DATE = '2026-12-18';  // <- set to today's date (US Eastern)
const mdY = d => { const [y, m, dd] = d.split('-'); return `${m}/${dd}/${y}`; };
const prevDay = d => { const t = new Date(d + 'T12:00:00Z'); t.setUTCDate(t.getUTCDate() - 1); return t.toISOString().slice(0, 10); };
const Y = prevDay(DATE);
const sched = await (await fetch('https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json')).json();
const day = d => (sched.leagueSchedule.gameDates.find(x => x.gameDate.startsWith(mdY(d))) || { games: [] }).games;
const mins = s => { const m = /PT(\d+)M([\d.]+)S/.exec(s || ''); return m ? Math.round((+m[1] + m[2] / 60) * 10) / 10 : 0; };
const results = { date: Y, games: [] };
await Promise.all(day(Y).filter(g => g.gameStatus === 3).map(async g => {
  const b = (await (await fetch(`https://cdn.nba.com/static/json/liveData/boxscore/boxscore_${g.gameId}.json`)).json()).game;
  const T = t => t.statistics, poss = t => Math.round(T(t).fieldGoalsAttempted + 0.44 * T(t).freeThrowsAttempted - T(t).reboundsOffensive + T(t).turnoversTotal);
  const pl = [];
  for (const t of [b.homeTeam, b.awayTeam]) for (const p of t.players) {
    if (p.played !== '1') continue; const s = p.statistics;
    // compact row: pid,name,team,min,pts,fgm,fga,fg3m,fg3a,ftm,fta,oreb,dreb,ast,stl,blk,tov,pf,starter
    pl.push([p.personId, p.name, t.teamTricode, mins(s.minutes), s.points, s.fieldGoalsMade, s.fieldGoalsAttempted, s.threePointersMade, s.threePointersAttempted, s.freeThrowsMade, s.freeThrowsAttempted, s.reboundsOffensive, s.reboundsDefensive, s.assists, s.steals, s.blocks, s.turnovers, s.foulsPersonal, p.starter === '1' ? 1 : 0]);
  }
  results.games.push({ gid: g.gameId, home: b.homeTeam.teamTricode, away: b.awayTeam.teamTricode, hpts: b.homeTeam.score, apts: b.awayTeam.score, hposs: poss(b.homeTeam), aposs: poss(b.awayTeam), hfta: T(b.homeTeam).freeThrowsAttempted, afta: T(b.awayTeam).freeThrowsAttempted, hpf: T(b.homeTeam).foulsPersonal, apf: T(b.awayTeam).foulsPersonal, refs: (b.officials || []).map(o => o.name), players: pl });
}));
let injuries = [];
try {
  const j = await (await fetch('https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries')).json();
  const teams = new Set(day(DATE).flatMap(g => [g.homeTeam.teamTricode, g.awayTeam.teamTricode]));
  const fix = { GS: 'GSW', NY: 'NYK', NO: 'NOP', SA: 'SAS', UTAH: 'UTA', WSH: 'WAS', PHO: 'PHX', BRK: 'BKN' };
  for (const t of j.injuries || []) for (const i of t.injuries || []) {
    let ab = i.athlete?.team?.abbreviation || ''; ab = fix[ab] || ab;
    if (!teams.has(ab)) continue;
    const note = (i.shortComment || '').slice(0, 110); let st = i.status || '';
    for (const w of ['questionable', 'doubtful', 'probable', 'available', 'ruled out']) if (note.toLowerCase().includes(w)) { st = w === 'ruled out' ? 'Out' : w[0].toUpperCase() + w.slice(1); break; }
    injuries.push({ team: ab, player: i.athlete?.displayName, status: st, note });
  }
} catch (e) { injuries = [{ error: String(e) }]; }
const FIX = { GS: 'GSW', NY: 'NYK', NO: 'NOP', SA: 'SAS', UTAH: 'UTA', WSH: 'WAS', PHO: 'PHX', BRK: 'BKN' };
const num = s => { if (s == null) return null; if (/^even$/i.test(String(s))) return 100; const v = parseFloat(String(s).replace(/^[ou]/i, '')); return isNaN(v) ? null : v; };
const dk = o => (o && o.pointSpread) ? { book: o.provider?.name || 'DraftKings', open_spread: num(o.pointSpread.home?.open?.line), spread: num(o.pointSpread.home?.close?.line), open_total: num(o.total?.over?.open?.line), total: num(o.total?.over?.close?.line), ml_home_open: num(o.moneyline?.home?.open?.odds), ml_home: num(o.moneyline?.home?.close?.odds), ml_away_open: num(o.moneyline?.away?.open?.odds), ml_away: num(o.moneyline?.away?.close?.odds), spread_odds_home: num(o.pointSpread.home?.close?.odds), spread_odds_away: num(o.pointSpread.away?.close?.odds), over_odds: num(o.total?.over?.close?.odds), under_odds: num(o.total?.under?.close?.odds) } : null;
const espnDay = async d => { try { return (await (await fetch(`https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates=${d.replace(/-/g, '')}`)).json()).events || []; } catch (e) { return []; } };
const evKey = ev => { const c = ev.competitions[0].competitors, ab = t => FIX[t.team.abbreviation] || t.team.abbreviation; return `${ab(c.find(x => x.homeAway === 'away'))}@${ab(c.find(x => x.homeAway === 'home'))}`; };
const odds = {};
for (const ev of await espnDay(DATE)) { const o = dk((ev.competitions[0].odds || [])[0]); if (o) odds[evKey(ev)] = o; }
try {
  const nb = await (await fetch('https://cdn.nba.com/static/json/liveData/odds/odds_todaysGames.json')).json();
  for (const g of day(DATE)) {
    const x = (nb.games || []).find(z => z.gameId === g.gameId); if (!x) continue;
    const k = `${g.awayTeam.teamTricode}@${g.homeTeam.teamTricode}`, mk = n => (x.markets || []).find(m => m.name === n)?.books?.[0];
    const w = mk('2way'), sp = mk('spread'), oc = (b, t) => (b?.outcomes || []).find(q => q.type === t) || {};
    const n = { book: (sp || w)?.name || '', open_spread: num(oc(sp, 'home').opening_spread), spread: num(oc(sp, 'home').spread), dec_home_open: num(oc(w, 'home').opening_odds), dec_home: num(oc(w, 'home').odds), dec_away_open: num(oc(w, 'away').opening_odds), dec_away: num(oc(w, 'away').odds) };
    (odds[k] = odds[k] || { book: '' }).nba = n;
  }
} catch (e) { console.warn('nba odds feed', e); }
results.odds = {};
await Promise.all((await espnDay(Y)).map(async ev => {
  try {
    const pc = (await (await fetch(`https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event=${ev.id}`)).json()).pickcenter || [];
    const o = dk(pc.find(p => p.pointSpread) || pc[0]); if (!o) return;
    results.odds[evKey(ev)] = { book: o.book, open_spread: o.open_spread, close_spread: o.spread, open_total: o.open_total, close_total: o.total, ml_home_open: o.ml_home_open, ml_home_close: o.ml_home, ml_away_open: o.ml_away_open, ml_away_close: o.ml_away };
  } catch (e) { }
}));
const slate = { date: DATE, source: 'cdn.nba.com schedule; ESPN injuries + DraftKings lines; NBA odds feed (collect.js)', games: day(DATE).map(g => ({ gid: g.gameId, home: g.homeTeam.teamTricode, away: g.awayTeam.teamTricode, tip_utc: g.gameDateTimeUTC, refs: [] })), injuries, roster_moves: [], odds };
window.__collect = JSON.stringify({ slate, results });
window.__collect;
