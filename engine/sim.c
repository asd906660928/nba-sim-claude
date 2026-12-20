/*
 * NBA possession-level game simulator (C core).
 * Compiled to a shared library and driven from Python via ctypes (engine/simlib.py).
 *
 * Team 0 = home, team 1 = away.
 * Shot zones: 0 = restricted area (rim), 1 = short/mid two (paint non-RA + mid-range),
 *             2 = corner three, 3 = above-the-break three.
 */
#include <math.h>
#include <string.h>
#include <stdint.h>

#define MAXP 16
#define NZ 4
#define NBOX 16
#define NTS 12
#define NQ 5

enum { B_SEC = 0, B_PTS, B_FGM, B_FGA, B_3PM, B_3PA, B_FTM, B_FTA, B_OREB, B_DREB, B_AST, B_STL, B_BLK, B_TOV, B_PF, B_PM };
enum { T_POSS = 0, T_FGA, T_FGM, T_3PA, T_3PM, T_FTA, T_FTM, T_OREB, T_TOV, T_PF, T_PTS, T_TRANS };
enum { EV_MADE = 1, EV_MISS, EV_FTM, EV_FTX, EV_OREB, EV_DREB, EV_TOV, EV_FOUL, EV_SUB, EV_PSTART, EV_PEND, EV_IFOUL, EV_SFOUL };
enum { PV_START = 0, PV_MADE, PV_DREB, PV_STEAL, PV_DEADTO, PV_FT };

typedef struct {
    double avail;       /* probability the player is available */
    double base_min;    /* expected minutes if available (unnormalised) */
    int starter;        /* projected starter */
    int big;            /* C / F-C / C-F */
    int guard;          /* G / G-F */
    int pad_;
    double usg;         /* usage weight */
    double tov;         /* turnover prob per usage event */
    double diet[NZ];    /* shot zone shares */
    double pct[NZ];     /* FG% by zone (already shrunk / form-adjusted) */
    double ft;          /* FT% */
    double draw;        /* shooting-foul draw multiplier */
    double ast;         /* assist pct */
    double orb;         /* offensive rebound pct */
    double drb;         /* defensive rebound pct */
    double stl;         /* steal factor (1 = league average) */
    double blk;         /* block factor (1 = league average) */
    double pf;          /* foul proneness (1 = league average) */
    double d_perim;     /* opponent FG% delta when defending perimeter (negative = good) */
    double d_rim;       /* opponent FG% delta at rim (negative = good) */
    double stamina;     /* 0..1 */
    double rating;      /* overall rating, used for closing lineups */
} PIn;

typedef struct {
    int n;
    int pad_;
    PIn p[MAXP];
    double trans;           /* transition frequency on offense */
    double trans_allow;     /* opponent transition freq allowed, relative to league (1 = avg) */
    double zone_allow[NZ];  /* opponent zone frequency multipliers allowed */
    double off_mult;        /* calibrated offense make-prob multiplier */
    double def_mult;        /* calibrated defense multiplier on opponent make prob */
    double tov_force;       /* multiplier on opponent turnovers */
    double orb_mult;        /* offensive rebounding crash factor */
    double iso;             /* usage concentration exponent (1 = neutral) */
    double b2b;             /* 1 if second night of back-to-back */
    double depth_bias;      /* coach tendency: >0 shorter bench */
    double pad2_;
} TIn;

typedef struct {
    double pace;            /* expected possessions per team per 48 */
    double foul_mult;       /* referee crew foul multiplier */
    double home_foul_bias;  /* >0: more fouls called on away team */
    double hca;             /* home make-prob boost (fraction) */
    double eff_scale, tov_scale, orb_scale, ft_scale, three_scale, rim_scale, mid_scale, foul_scale, trans_scale, pace_scale;
    double sf_rate[NZ];     /* shooting-foul prob per FGA by zone */
    double nsf_rate;        /* non-shooting defensive foul prob per action */
    double and1[NZ];        /* make prob multiplier when fouled */
    double blk_base;        /* block prob given miss (rim) */
    double steal_share;     /* share of turnovers that are steals */
    double b2b_pen;         /* make-prob penalty on back-to-back */
    double fatigue_pen;     /* make-prob penalty at zero energy */
    double sub_energy_w;    /* weight of energy in substitution score */
    double trans_bonus_rim; /* additive make bonus in transition at rim */
    double trans_bonus_3;   /* additive make bonus in transition from 3 */
    double putback_bonus;   /* additive make bonus on putbacks */
    double min_gamma;       /* convexity of minutes allocation (>1 concentrates minutes) */
    double rb_k;            /* score effects: leading offence loses up to rb_k of make prob, trailing gains */
    double env_sd;          /* per-game shared shooting environment shock (sd of make-prob multiplier) */
    double pace_sd;         /* per-game pace shock (sd, fraction) */
} GIn;

typedef struct {
    int period;
    float clock;
    int team;
    int player;
    int type;
    int aux;
    int zone;
    int hs;
    int as;
} Ev;

/* ------------------------------------------------------------------ RNG */
typedef struct { uint64_t s[4]; } Rng;
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rnext(Rng *r) {
    const uint64_t result = r->s[0] + r->s[3];
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl(r->s[3], 45);
    return result;
}
static inline double U(Rng *r) { return (rnext(r) >> 11) * 0x1.0p-53; }
static void seed_rng(Rng *r, uint64_t seed) {
    uint64_t z = seed * 0x2545F4914F6CDD1DULL + 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 4; i++) {
        z += 0x9E3779B97F4A7C15ULL;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        r->s[i] = x ^ (x >> 31);
    }
}
static double gauss(Rng *r) {
    double u1 = U(r), u2 = U(r);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}
static inline double clampd(double x, double a, double b) { return x < a ? a : (x > b ? b : x); }

/* ----------------------------------------------------------- game state */
typedef struct {
    int avail[MAXP];
    double tgt[MAXP];
    double played[MAXP];
    double energy[MAXP];
    int fouls[MAXP];
    int on[5];
    int oncourt[MAXP];
    int team_fouls;
    int fouls_last2;
    int is_starter[MAXP];
    double stint_start[MAXP];
} TS;

typedef struct {
    const TIn *T[2];
    const GIn *G;
    Rng rng;
    TS ts[2];
    int score[2];
    int period;
    double clock;
    double plen;
    int qs[2][NQ];
    double *box;     /* [2][MAXP][NBOX] for this sim */
    double tst[2][NTS];
    Ev *ev; int nev; int maxev;
    int poss;        /* team with the ball */
    int prev;        /* how the previous possession ended */
    int dead;        /* dead ball -> sub opportunity */
    int mt1, mt2;    /* media timeouts this period taken */
    double gtime;    /* elapsed game seconds */
    double env;      /* shared shooting environment shock for this sim */
    double pace_mult;/* pace shock for this sim */
} Game;

#define BOX(g, t, i, k) ((g)->box[((t) * MAXP + (i)) * NBOX + (k)])

static void log_ev(Game *g, int team, int player, int type, int aux, int zone) {
    if (!g->ev || g->nev >= g->maxev) return;
    Ev *e = &g->ev[g->nev++];
    e->period = g->period; e->clock = (float)g->clock; e->team = team; e->player = player;
    e->type = type; e->aux = aux; e->zone = zone; e->hs = g->score[0]; e->as = g->score[1];
}

static double rem_reg(Game *g) {
    if (g->period > 4) return 0.0;
    return (4 - g->period) * 720.0 + g->clock;
}

static int eligible(TS *s, int i) { return s->avail[i] && s->fouls[i] < 6; }

static void add_time(Game *g, double dt) {
    if (dt > g->clock) dt = g->clock;
    if (dt <= 0) return;
    for (int t = 0; t < 2; t++) {
        TS *s = &g->ts[t];
        const TIn *T = g->T[t];
        double drain = 1.0 + 0.15 * T->b2b;
        for (int i = 0; i < T->n; i++) {
            if (!s->avail[i]) continue;
            if (s->oncourt[i]) {
                s->played[i] += dt;
                BOX(g, t, i, B_SEC) += dt;
                double tau = 60.0 * (9.0 + 12.0 * T->p[i].stamina);
                s->energy[i] -= drain * dt / tau;
                if (s->energy[i] < 0) s->energy[i] = 0;
            } else {
                s->energy[i] += dt / (60.0 * 4.5);
                if (s->energy[i] > 1) s->energy[i] = 1;
            }
        }
    }
    g->clock -= dt;
    g->gtime += dt;
    if (g->clock < 1e-9) g->clock = 0;
}

static void add_points(Game *g, int t, int pts) {
    g->score[t] += pts;
    g->tst[t][T_PTS] += pts;
    int q = g->period <= 4 ? g->period - 1 : 4;
    g->qs[t][q] += pts;
    for (int k = 0; k < 5; k++) {
        BOX(g, t, g->ts[t].on[k], B_PM) += pts;
        BOX(g, 1 - t, g->ts[1 - t].on[k], B_PM) -= pts;
    }
}

static int pick(Rng *r, const double *w, int n) {
    double s = 0; for (int i = 0; i < n; i++) s += w[i];
    if (s <= 0) return (int)(U(r) * n);
    double x = U(r) * s;
    for (int i = 0; i < n; i++) { x -= w[i]; if (x <= 0) return i; }
    return n - 1;
}

/* ------------------------------------------------------------ lineups */
static void enforce_positions(Game *g, int t, int *sel, int nsel, const double *score) {
    const TIn *T = g->T[t];
    TS *s = &g->ts[t];
    int inset[MAXP] = {0};
    for (int k = 0; k < nsel; k++) inset[sel[k]] = 1;
    for (int pass = 0; pass < 2; pass++) {
        int need_big = (pass == 0);
        int have = 0;
        for (int k = 0; k < nsel; k++) have += need_big ? T->p[sel[k]].big : T->p[sel[k]].guard;
        if (have > 0) continue;
        int best = -1; double bs = -1e9;
        for (int i = 0; i < T->n; i++) {
            if (inset[i] || !eligible(s, i) || s->tgt[i] < 1.0) continue;
            int ok = need_big ? T->p[i].big : T->p[i].guard;
            if (ok && score[i] > bs) { bs = score[i]; best = i; }
        }
        if (best < 0) continue;
        int worst = -1; double ws = 1e9;
        for (int k = 0; k < nsel; k++) {
            int i = sel[k];
            int keep = need_big ? 0 : T->p[i].big;  /* when adding a guard don't drop the only big */
            if (keep) {
                int nb = 0; for (int q = 0; q < nsel; q++) nb += T->p[sel[q]].big;
                if (nb <= 1) continue;
            }
            if (score[i] < ws) { ws = score[i]; worst = k; }
        }
        if (worst >= 0) { inset[sel[worst]] = 0; sel[worst] = best; inset[best] = 1; }
    }
    /* at most 3 bigs */
    int nb = 0; for (int k = 0; k < nsel; k++) nb += T->p[sel[k]].big;
    while (nb > 3) {
        int worst = -1; double ws = 1e9;
        for (int k = 0; k < nsel; k++) if (T->p[sel[k]].big && score[sel[k]] < ws) { ws = score[sel[k]]; worst = k; }
        int best = -1; double bs = -1e9;
        for (int i = 0; i < T->n; i++) {
            if (inset[i] || !eligible(s, i) || T->p[i].big) continue;
            if (score[i] > bs) { bs = score[i]; best = i; }
        }
        if (best < 0 || worst < 0) break;
        inset[sel[worst]] = 0; sel[worst] = best; inset[best] = 1; nb--;
    }
}

/* mode: 0 normal, 1 force starters */
static void choose_lineup(Game *g, int t, int mode) {
    const TIn *T = g->T[t];
    const GIn *G = g->G;
    TS *s = &g->ts[t];
    double score[MAXP];
    int margin = g->score[t] - g->score[1 - t];
    int am = margin < 0 ? -margin : margin;
    double rr = rem_reg(g);
    int ot = g->period > 4;
    int blowout = (g->period >= 4) && ((g->clock <= 540 && am >= 26) || (g->clock <= 420 && am >= 21) || (g->clock <= 240 && am >= 16));
    int closing = (!blowout) && ((g->period == 4 && g->clock <= 330 && am <= 12) || ot);

    for (int i = 0; i < T->n; i++) {
        score[i] = -1e9;
        if (!eligible(s, i)) continue;
        if (s->tgt[i] < 0.5 && !blowout) { score[i] = -1e6 + T->p[i].rating; continue; }
        double e = s->energy[i];
        if (blowout) {
            score[i] = (s->is_starter[i] ? -2.0 : 0.0) - 0.02 * T->p[i].rating + 0.3 * e + (s->tgt[i] < 0.5 ? 0.2 : 0.0);
            if (s->tgt[i] > 30 * 60) score[i] -= 1.0;
            continue;
        }
        if (closing) {
            score[i] = T->p[i].rating * (0.85 + 0.15 * e);
            if (s->fouls[i] == 5 && g->clock > 120) score[i] -= 3.0;
            continue;
        }
        if (mode == 1) {
            score[i] = (s->is_starter[i] ? 10.0 : 0.0) + s->tgt[i] / 3000.0;
            continue;
        }
        double need = (s->tgt[i] - s->played[i]) / (rr > 90.0 ? rr : 90.0);
        need = clampd(need, -1.0, 2.0);
        double sc = need + G->sub_energy_w * (e - 0.75) + (s->oncourt[i] ? 0.05 : 0.0);
        int f = s->fouls[i];
        if (s->oncourt[i] && e > 0.45) {
            double stint = g->gtime - s->stint_start[i];
            if (stint < 150.0) sc += 0.6;
            double into = g->plen - g->clock;
            if (s->is_starter[i] && ((g->period == 1 && into < 330.0) || (g->period == 3 && into < 270.0))) sc += 0.6;
        }
        if ((g->period == 1 && f >= 2) || (g->period == 2 && f >= 3) || (g->period == 3 && f >= 4) ||
            (g->period == 4 && f >= 5 && g->clock > 300))
            sc -= 0.6;
        score[i] = sc;
    }
    int sel[5]; int used[MAXP] = {0};
    for (int k = 0; k < 5; k++) {
        int best = -1; double bs = -1e18;
        for (int i = 0; i < T->n; i++) {
            if (used[i] || !s->avail[i] || s->fouls[i] >= 6) continue;
            if (score[i] > bs) { bs = score[i]; best = i; }
        }
        if (best < 0) {  /* emergency: allow fouled-out players */
            for (int i = 0; i < T->n; i++) if (!used[i] && s->avail[i]) { best = i; break; }
        }
        if (best < 0) best = k % T->n;
        sel[k] = best; used[best] = 1;
    }
    if (!blowout) enforce_positions(g, t, sel, 5, score);
    /* apply, logging substitutions */
    int newon[MAXP] = {0};
    for (int k = 0; k < 5; k++) newon[sel[k]] = 1;
    if (g->ev) {
        for (int i = 0; i < T->n; i++) {
            if (s->oncourt[i] && !newon[i]) {
                int in = -1;
                for (int j = 0; j < T->n; j++) if (newon[j] == 1 && !s->oncourt[j]) { in = j; newon[j] = 2; break; }
                if (in >= 0) log_ev(g, t, in, EV_SUB, i, 0);
            }
        }
    }
    for (int k = 0; k < 5; k++) if (!s->oncourt[sel[k]]) s->stint_start[sel[k]] = g->gtime;
    for (int i = 0; i < T->n; i++) s->oncourt[i] = 0;
    for (int k = 0; k < 5; k++) { s->on[k] = sel[k]; s->oncourt[sel[k]] = 1; }
}

/* --------------------------------------------------------- free throws */
/* returns 1 if the shooting team keeps the ball (offensive rebound on last miss) */
static int shoot_fts(Game *g, int t, int shooter, int n) {
    const TIn *T = g->T[t];
    const GIn *G = g->G;
    double ft = clampd(T->p[shooter].ft * G->ft_scale, 0.3, 0.97);
    int last_made = 1;
    for (int k = 0; k < n; k++) {
        g->tst[t][T_FTA] += 1; BOX(g, t, shooter, B_FTA) += 1;
        if (U(&g->rng) < ft) {
            g->tst[t][T_FTM] += 1; BOX(g, t, shooter, B_FTM) += 1; BOX(g, t, shooter, B_PTS) += 1;
            add_points(g, t, 1);
            log_ev(g, t, shooter, EV_FTM, k + 1, n);
            last_made = 1;
        } else {
            log_ev(g, t, shooter, EV_FTX, k + 1, n);
            last_made = 0;
        }
    }
    g->dead = 1;
    if (last_made) { g->prev = PV_FT; return 0; }
    /* rebound of missed last FT */
    int d = 1 - t;
    if (U(&g->rng) < 0.12) {
        double w[5]; for (int k = 0; k < 5; k++) w[k] = T->p[g->ts[t].on[k]].orb + 0.01;
        int r = g->ts[t].on[pick(&g->rng, w, 5)];
        BOX(g, t, r, B_OREB) += 1; g->tst[t][T_OREB] += 1;
        log_ev(g, t, r, EV_OREB, -1, 0);
        return 1;
    }
    double w[5]; for (int k = 0; k < 5; k++) w[k] = g->T[d]->p[g->ts[d].on[k]].drb + 0.01;
    int r = g->ts[d].on[pick(&g->rng, w, 5)];
    BOX(g, d, r, B_DREB) += 1;
    log_ev(g, d, r, EV_DREB, -1, 0);
    g->prev = PV_DREB;
    return 0;
}

static int in_bonus(Game *g, int def) {
    TS *s = &g->ts[def];
    return s->team_fouls >= 5 || s->fouls_last2 >= 2;
}

static int pick_fouler(Game *g, int d, int rim) {
    const TIn *D = g->T[d];
    double w[5];
    for (int k = 0; k < 5; k++) {
        const PIn *p = &D->p[g->ts[d].on[k]];
        w[k] = p->pf * (rim && p->big ? 1.6 : 1.0);
    }
    return g->ts[d].on[pick(&g->rng, w, 5)];
}

static void charge_foul(Game *g, int d, int j) {
    TS *s = &g->ts[d];
    s->fouls[j] += 1;
    BOX(g, d, j, B_PF) += 1;
    g->tst[d][T_PF] += 1;
    s->team_fouls += 1;
    if (g->clock <= 120.0) s->fouls_last2 += 1;
    g->dead = 1;
}

/* ------------------------------------------------------------ possession */
static void switch_poss(Game *g) { g->poss = 1 - g->poss; }

static void run_possession(Game *g) {
    Rng *R = &g->rng;
    const GIn *G = g->G;
    int off = g->poss, d = 1 - off;
    const TIn *O = g->T[off], *D = g->T[d];
    TS *so = &g->ts[off], *sd = &g->ts[d];

    /* sub opportunities: dead balls, media timeouts, exhausted players */
    int media = 0;
    if (!g->mt1 && g->clock <= 420.0 && g->period <= 4) { g->mt1 = 1; media = 1; }
    if (!g->mt2 && g->clock <= 180.0 && g->period <= 4) { g->mt2 = 1; media = 1; }
    int tired = 0;
    for (int t = 0; t < 2; t++) for (int k = 0; k < 5; k++) if (g->ts[t].energy[g->ts[t].on[k]] < 0.3) tired = 1;
    if (g->dead || media || (tired && g->prev != PV_MADE)) {
        choose_lineup(g, 0, 0); choose_lineup(g, 1, 0);
        g->dead = 0;
    }

    int lead = g->score[off] - g->score[d];
    int late = (g->period >= 4 && g->clock <= 120.0);
    g->tst[off][T_POSS] += 1;

    /* ---- intentional fouling by trailing defense */
    int ifoul = 0;
    if (g->period >= 4 && g->clock > 0.8) {
        if (lead >= 4 && lead <= 8 && g->clock <= 45.0 && g->clock >= 6.0) ifoul = 1;
        else if (lead == 3 && g->clock <= 28.0 && g->clock >= 6.0) ifoul = 1;
        else if (lead >= 1 && lead <= 2 && g->clock <= 15.0) ifoul = 1;
    }
    if (ifoul) {
        for (int tries = 0; tries < 4 && g->clock > 0; tries++) {
            add_time(g, 1.0 + 3.0 * U(R));
            double w[5];
            for (int k = 0; k < 5; k++) { const PIn *p = &O->p[so->on[k]]; w[k] = p->usg * (0.5 + p->ft); }
            int fouled = so->on[pick(R, w, 5)];
            int j = pick_fouler(g, d, 0);
            charge_foul(g, d, j);
            log_ev(g, d, j, EV_IFOUL, fouled, 0);
            if (in_bonus(g, d) || g->clock <= 120.0) {
                int keep = shoot_fts(g, off, fouled, 2);
                if (!keep) switch_poss(g);
                return;
            }
        }
        switch_poss(g); g->prev = PV_DEADTO;
        return;
    }

    /* ---- transition */
    double pmult = 1.0;
    switch (g->prev) {
        case PV_STEAL: pmult = 2.3; break;
        case PV_DREB:  pmult = 1.25; break;
        case PV_MADE:  pmult = 0.45; break;
        case PV_DEADTO: pmult = 0.55; break;
        case PV_FT:    pmult = 0.45; break;
        default:       pmult = 0.6;
    }
    double ptr_avg = clampd(O->trans * D->trans_allow * G->trans_scale, 0.03, 0.40);
    int trans = U(R) < clampd(ptr_avg * pmult, 0.0, 0.75);
    if (trans) g->tst[off][T_TRANS] += 1;

    /* ---- duration */
    double base = 2880.0 / (2.0 * G->pace * G->pace_scale * g->pace_mult);
    double dur;
    if (trans) dur = 2.5 + 6.0 * pow(U(R), 1.3);
    else {
        double mhc = (base - ptr_avg * 5.5) / (1.0 - ptr_avg);
        mhc -= 1.2;  /* offensive rebound extensions add time later */
        dur = clampd(mhc + 4.5 * gauss(R), 4.0, 23.5);
    }
    if (!late && g->clock > 28.0 && g->clock < 40.0) dur = fmin(dur, 3.0 + 5.0 * U(R));
    if (late) {
        if (lead < 0) dur = fmax(3.0, dur * 0.6);
        else if (lead > 0) dur = fmax(dur, 16.0 + 6.0 * U(R));
    }
    int buzzer = 0;
    if (dur >= g->clock) {
        if (g->clock < 2.0) {
            double c = g->clock;
            add_time(g, c);
            if (U(R) < 0.45) { /* heave */
                int s = so->on[(int)(U(R) * 5)];
                g->tst[off][T_FGA] += 1; g->tst[off][T_3PA] += 1;
                BOX(g, off, s, B_FGA) += 1; BOX(g, off, s, B_3PA) += 1;
                if (U(R) < 0.04) {
                    BOX(g, off, s, B_FGM) += 1; BOX(g, off, s, B_3PM) += 1; BOX(g, off, s, B_PTS) += 3;
                    g->tst[off][T_FGM] += 1; g->tst[off][T_3PM] += 1;
                    add_points(g, off, 3);
                    log_ev(g, off, s, EV_MADE, -2, 3);
                } else log_ev(g, off, s, EV_MISS, -2, 3);
            }
            switch_poss(g);
            return;
        }
        dur = g->clock - 0.6 * U(R);
        buzzer = 1;
    }

    int putback = -1;
    for (int iter = 0; iter < 12; iter++) {
        add_time(g, dur);
        lead = g->score[off] - g->score[d];

        /* ---- non-shooting defensive foul */
        double hb = (d == 1 ? 1.0 + G->home_foul_bias : 1.0 - G->home_foul_bias);
        double pnsf = G->nsf_rate * G->foul_mult * G->foul_scale * hb;
        if (!buzzer && putback < 0 && U(R) < pnsf) {
            int j = pick_fouler(g, d, 0);
            charge_foul(g, d, j);
            double w[5]; for (int k = 0; k < 5; k++) w[k] = O->p[so->on[k]].usg;
            int fouled = so->on[pick(R, w, 5)];
            log_ev(g, d, j, EV_FOUL, fouled, 0);
            if (in_bonus(g, d)) {
                int keep = shoot_fts(g, off, fouled, 2);
                if (!keep) { switch_poss(g); return; }
                dur = 3.0 + 6.0 * U(R); if (dur >= g->clock) { dur = g->clock - 0.3 * U(R); buzzer = 1; }
                if (g->clock <= 0.05) { switch_poss(g); return; }
                continue;
            }
            /* side out: possession continues */
            if (g->clock <= 0.05) { switch_poss(g); return; }
            choose_lineup(g, 0, 0); choose_lineup(g, 1, 0); g->dead = 0;
            dur = 2.0 + 7.0 * U(R);
            if (dur >= g->clock) { dur = g->clock - 0.3 * U(R); buzzer = 1; }
            continue;
        }

        /* ---- usage weights */
        double uw[5]; double usum = 0, tov_avg = 0, ast_on = 0;
        for (int k = 0; k < 5; k++) {
            int i = so->on[k];
            const PIn *p = &O->p[i];
            uw[k] = pow(p->usg, O->iso) * (0.85 + 0.15 * so->energy[i]);
            usum += uw[k];
        }
        for (int k = 0; k < 5; k++) { tov_avg += uw[k] / usum * O->p[so->on[k]].tov; ast_on += O->p[so->on[k]].ast; }
        double stl_on = 0, blk_on = 0, rim_def = 0, per_def = 0, rimw = 0, pf_on = 0;
        for (int k = 0; k < 5; k++) {
            const PIn *p = &D->p[sd->on[k]];
            stl_on += p->stl; blk_on += p->blk * (p->big ? 1.4 : 0.6); pf_on += p->pf;
            double w = p->big ? 0.45 : (p->guard ? 0.10 : 0.18);
            rim_def += p->d_rim * w; rimw += w;
            per_def += p->d_perim * 0.2;
        }
        rim_def = rim_def / (rimw > 0 ? rimw : 1.0);
        stl_on /= 5.0; blk_on /= 5.0; pf_on /= 5.0;

        /* ---- turnover */
        double ptov = tov_avg * G->tov_scale * D->tov_force * pow(stl_on, 0.5) * (trans ? 0.9 : 1.0);
        if (late && lead > 0) ptov *= 0.85;
        if (putback >= 0) ptov *= 0.35;
        if (U(R) < ptov) {
            double w[5]; for (int k = 0; k < 5; k++) w[k] = uw[k] * O->p[so->on[k]].tov;
            int h = so->on[pick(R, w, 5)];
            BOX(g, off, h, B_TOV) += 1; g->tst[off][T_TOV] += 1;
            if (U(R) < G->steal_share * pow(stl_on, 0.6)) {
                double ws[5]; for (int k = 0; k < 5; k++) ws[k] = D->p[sd->on[k]].stl;
                int st = sd->on[pick(R, ws, 5)];
                BOX(g, d, st, B_STL) += 1;
                log_ev(g, off, h, EV_TOV, st, 0);
                g->prev = PV_STEAL;
            } else {
                log_ev(g, off, h, EV_TOV, -1, 0);
                g->prev = PV_DEADTO; g->dead = 1;
            }
            switch_poss(g);
            return;
        }

        /* ---- shot: shooter & zone */
        int si;
        if (putback >= 0 && U(R) < 0.5) si = putback;
        else si = so->on[pick(R, uw, 5)];
        const PIn *sp = &O->p[si];
        double zw[NZ];
        for (int z = 0; z < NZ; z++) zw[z] = sp->diet[z] * D->zone_allow[z];
        if (trans) { zw[0] *= 1.45; zw[1] *= 0.55; zw[2] *= 1.25; zw[3] *= 1.05; }
        if (putback >= 0) { zw[0] *= 3.0; zw[2] *= 0.6; zw[3] *= 0.6; }
        if (g->period >= 4 && g->clock < 40.0 && lead <= -3) {
            double f = (lead <= -4) ? 8.0 : 5.0;
            zw[2] *= f; zw[3] *= f;
        }
        int z = pick(R, zw, NZ);
        int three = (z >= 2);

        double p = sp->pct[z] * G->eff_scale * O->off_mult * D->def_mult;
        if (z == 0) p *= G->rim_scale; else if (z == 1) p *= G->mid_scale; else p *= G->three_scale;
        if (off == 0) p *= (1.0 + G->hca); else p *= (1.0 - 0.5 * G->hca);
        p *= 1.0 + 0.02 * (ast_on / 5.0 / 0.16 - 1.0);
        p *= 1.0 - G->fatigue_pen * (1.0 - so->energy[si]);
        p *= 1.0 - G->b2b_pen * O->b2b;
        if (z == 0) p += 0.65 * rim_def; else if (z == 1) p += 0.5 * (0.5 * rim_def + per_def); else p += per_def;
        if (trans) p += (z == 0 ? G->trans_bonus_rim : (three ? G->trans_bonus_3 : 0.0));
        if (putback >= 0 && z == 0) p += G->putback_bonus;
        if (buzzer) p *= 0.85;
        p *= (1.0 + g->env) * (1.0 - G->rb_k * tanh(lead / 12.0));
        p = clampd(p, 0.05, 0.92);

        /* ---- shooting foul */
        double psf = G->sf_rate[z] * sp->draw * G->foul_mult * G->foul_scale * hb * pow(pf_on, 0.5);
        int fouled = U(R) < psf;
        int made;
        int j = -1;
        if (fouled) {
            j = pick_fouler(g, d, z == 0);
            made = U(R) < p * G->and1[z];
        } else made = U(R) < p;

        int pts = three ? 3 : 2;
        if (fouled && !made) {
            /* not an FGA */
            charge_foul(g, d, j);
            log_ev(g, d, j, EV_SFOUL, si, z);
            int keep = shoot_fts(g, off, si, three ? 3 : 2);
            if (!keep) { switch_poss(g); return; }
            dur = 3.0 + 6.0 * U(R); putback = -1; trans = 0;
            if (dur >= g->clock) { dur = g->clock - 0.3 * U(R); buzzer = 1; }
            if (g->clock <= 0.05) { switch_poss(g); return; }
            continue;
        }
        g->tst[off][T_FGA] += 1; BOX(g, off, si, B_FGA) += 1;
        if (three) { g->tst[off][T_3PA] += 1; BOX(g, off, si, B_3PA) += 1; }
        if (made) {
            g->tst[off][T_FGM] += 1; BOX(g, off, si, B_FGM) += 1;
            if (three) { g->tst[off][T_3PM] += 1; BOX(g, off, si, B_3PM) += 1; }
            BOX(g, off, si, B_PTS) += pts;
            add_points(g, off, pts);
            /* assist */
            double pa = (z == 0 ? 0.50 : (z == 1 ? 0.38 : (z == 2 ? 0.92 : 0.78)));
            if (putback >= 0 && si == putback) pa = 0.05;
            pa *= clampd((ast_on - sp->ast) / 4.0 / 0.15, 0.6, 1.4);
            int assister = -1;
            if (U(R) < clampd(pa, 0.0, 0.97)) {
                double w[5];
                for (int k = 0; k < 5; k++) { int i = so->on[k]; w[k] = (i == si) ? 0.0 : O->p[i].ast + 0.01; }
                assister = so->on[pick(R, w, 5)];
                BOX(g, off, assister, B_AST) += 1;
            }
            log_ev(g, off, si, EV_MADE, assister, z);
            if (fouled) {
                charge_foul(g, d, j);
                log_ev(g, d, j, EV_SFOUL, si, z);
                int keep = shoot_fts(g, off, si, 1);
                if (!keep) { switch_poss(g); return; }
                dur = 3.0 + 6.0 * U(R); putback = -1; trans = 0;
                if (dur >= g->clock) { dur = g->clock - 0.3 * U(R); buzzer = 1; }
                if (g->clock <= 0.05) { switch_poss(g); return; }
                continue;
            }
            g->prev = PV_MADE;
            switch_poss(g);
            return;
        }
        /* ---- miss: block? */
        int blocker = -1;
        double pblk = G->blk_base * blk_on * (z == 0 ? 1.0 : (z == 1 ? 0.45 : 0.12));
        if (U(R) < pblk) {
            double w[5]; for (int k = 0; k < 5; k++) { const PIn *q = &D->p[sd->on[k]]; w[k] = q->blk * (q->big ? 2.0 : 0.7); }
            blocker = sd->on[pick(R, w, 5)];
            BOX(g, d, blocker, B_BLK) += 1;
        }
        log_ev(g, off, si, EV_MISS, blocker, z);
        if (g->clock <= 0.05) { switch_poss(g); return; }
        /* ---- rebound */
        double oo = 0, dd = 0;
        for (int k = 0; k < 5; k++) { oo += O->p[so->on[k]].orb; dd += D->p[sd->on[k]].drb; }
        oo *= O->orb_mult;
        double poreb = clampd(G->orb_scale * oo / (oo + dd), 0.08, 0.55);
        if (three) poreb *= 1.05;
        if (U(R) < poreb) {
            double w[5]; for (int k = 0; k < 5; k++) w[k] = O->p[so->on[k]].orb + 0.005;
            int r = so->on[pick(R, w, 5)];
            BOX(g, off, r, B_OREB) += 1; g->tst[off][T_OREB] += 1;
            log_ev(g, off, r, EV_OREB, -1, 0);
            putback = (U(R) < 0.45) ? r : -1;
            trans = 0;
            dur = putback >= 0 ? 1.0 + 2.5 * U(R) : 3.0 + 9.0 * U(R);
            if (dur >= g->clock) { dur = g->clock - 0.2 * U(R); buzzer = 1; if (dur <= 0.05) { switch_poss(g); return; } }
            continue;
        }
        double w[5]; for (int k = 0; k < 5; k++) w[k] = D->p[sd->on[k]].drb + 0.005;
        int r = sd->on[pick(R, w, 5)];
        BOX(g, d, r, B_DREB) += 1;
        log_ev(g, d, r, EV_DREB, -1, 0);
        g->prev = PV_DREB;
        switch_poss(g);
        return;
    }
    switch_poss(g);
}

/* ---------------------------------------------------------- per-sim init */
static void init_team(Game *g, int t) {
    const TIn *T = g->T[t];
    TS *s = &g->ts[t];
    Rng *R = &g->rng;
    memset(s, 0, sizeof(*s));
    double sum = 0;
    for (int i = 0; i < T->n; i++) {
        s->avail[i] = U(R) < T->p[i].avail;
        s->energy[i] = 1.0;
        s->tgt[i] = s->avail[i] ? pow(T->p[i].base_min / 24.0, g->G->min_gamma) * 24.0 : 0.0;
        sum += s->tgt[i];
    }
    /* normalise to 240 minutes; each player capped near his usual role (and 42 overall) */
    double cap[MAXP]; int fixed[MAXP];
    for (int i = 0; i < T->n; i++) {
        double b = T->p[i].base_min;
        cap[i] = fmin(42.0, fmax(b * 1.2, b + 5.0));
        fixed[i] = 0;
    }
    if (sum > 0) {
        for (int it = 0; it < 12; it++) {
            double capped = 0, free_sum = 0;
            for (int i = 0; i < T->n; i++) {
                if (!s->avail[i]) continue;
                if (fixed[i]) capped += s->tgt[i]; else free_sum += s->tgt[i];
            }
            if (free_sum <= 0) break;
            double f = (240.0 - capped) / free_sum;
            int changed = 0;
            for (int i = 0; i < T->n; i++) {
                if (!s->avail[i] || fixed[i]) continue;
                double nv = s->tgt[i] * f;
                if (nv > cap[i]) { nv = cap[i]; fixed[i] = 1; changed = 1; }
                s->tgt[i] = nv;
            }
            if (!changed) break;
        }
    }
    for (int i = 0; i < T->n; i++) s->tgt[i] *= 60.0;  /* seconds */
    /* starters (replace unavailable starters by best available of same type) */
    int ns = 0;
    for (int i = 0; i < T->n; i++) if (s->avail[i] && T->p[i].starter) { s->is_starter[i] = 1; ns++; }
    while (ns < 5) {
        int best = -1; double bm = -1;
        for (int i = 0; i < T->n; i++) if (s->avail[i] && !s->is_starter[i] && s->tgt[i] > bm) { bm = s->tgt[i]; best = i; }
        if (best < 0) break;
        s->is_starter[best] = 1; ns++;
    }
    while (ns > 5) {  /* too many flagged starters */
        int worst = -1; double wm = 1e18;
        for (int i = 0; i < T->n; i++) if (s->is_starter[i] && s->tgt[i] < wm) { wm = s->tgt[i]; worst = i; }
        s->is_starter[worst] = 0; ns--;
    }
}

static void play_period(Game *g, int first) {
    g->clock = g->plen;
    g->poss = first;
    g->prev = PV_START;
    g->mt1 = g->mt2 = 0;
    for (int t = 0; t < 2; t++) { g->ts[t].team_fouls = 0; g->ts[t].fouls_last2 = 0; }
    int force = (g->period == 1 || g->period == 3);
    choose_lineup(g, 0, force); choose_lineup(g, 1, force);
    log_ev(g, first, -1, EV_PSTART, -1, 0);
    g->dead = 0;
    int guard = 0;
    while (g->clock > 0.0 && guard < 400) { run_possession(g); guard++; }
    log_ev(g, -1, -1, EV_PEND, -1, 0);
}

/* ------------------------------------------------------------- public API */
int sim_games(const TIn *home, const TIn *away, const GIn *G, int nsim, uint64_t seed,
              int *final_scores, int *qscores, int *n_ot, double *box_sum, double *box_sq,
              double *tstats, Ev *ev, int maxev, int *nev) {
    static double box_one[2 * MAXP * NBOX];
    if (box_sum) memset(box_sum, 0, sizeof(double) * 2 * MAXP * NBOX);
    if (box_sq) memset(box_sq, 0, sizeof(double) * 2 * MAXP * NBOX);
    for (int sidx = 0; sidx < nsim; sidx++) {
        Game g;
        memset(&g, 0, sizeof(g));
        g.T[0] = home; g.T[1] = away; g.G = G;
        seed_rng(&g.rng, seed + (uint64_t)sidx);
        memset(box_one, 0, sizeof(box_one));
        g.box = box_one;
        if (ev && sidx == 0) { g.ev = ev; g.maxev = maxev; g.nev = 0; }
        init_team(&g, 0); init_team(&g, 1);
        g.env = G->env_sd * gauss(&g.rng);
        g.pace_mult = clampd(1.0 + G->pace_sd * gauss(&g.rng), 0.85, 1.15);
        int tip = U(&g.rng) < 0.5 ? 0 : 1;
        int order[4] = { tip, 1 - tip, 1 - tip, tip };
        for (int q = 1; q <= 4; q++) { g.period = q; g.plen = 720.0; play_period(&g, order[q - 1]); }
        int ot = 0;
        while (g.score[0] == g.score[1] && ot < 8) {
            ot++; g.period = 4 + ot; g.plen = 300.0;
            play_period(&g, U(&g.rng) < 0.5 ? 0 : 1);
        }
        final_scores[2 * sidx] = g.score[0];
        final_scores[2 * sidx + 1] = g.score[1];
        if (qscores) for (int t = 0; t < 2; t++) for (int q = 0; q < NQ; q++) qscores[(sidx * 2 + t) * NQ + q] = g.qs[t][q];
        if (n_ot) n_ot[sidx] = ot;
        if (tstats) for (int t = 0; t < 2; t++) for (int k = 0; k < NTS; k++) tstats[(sidx * 2 + t) * NTS + k] = g.tst[t][k];
        if (box_sum) for (int k = 0; k < 2 * MAXP * NBOX; k++) { box_sum[k] += box_one[k]; if (box_sq) box_sq[k] += box_one[k] * box_one[k]; }
        if (ev && sidx == 0 && nev) *nev = g.nev;
    }
    return 0;
}

int sizeof_pin(void) { return (int)sizeof(PIn); }
int sizeof_tin(void) { return (int)sizeof(TIn); }
int sizeof_gin(void) { return (int)sizeof(GIn); }
int sizeof_ev(void) { return (int)sizeof(Ev); }
