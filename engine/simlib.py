"""ctypes bridge to the C possession engine (sim.c)."""
import ctypes as C
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAXP, NZ, NBOX, NTS, NQ = 16, 4, 16, 12, 5
BOX_KEYS = ["sec", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "pm"]
TS_KEYS = ["poss", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "oreb", "tov", "pf", "pts", "trans"]


class PIn(C.Structure):
    _fields_ = [
        ("avail", C.c_double), ("base_min", C.c_double),
        ("starter", C.c_int), ("big", C.c_int), ("guard", C.c_int), ("pad_", C.c_int),
        ("usg", C.c_double), ("tov", C.c_double),
        ("diet", C.c_double * NZ), ("pct", C.c_double * NZ),
        ("ft", C.c_double), ("draw", C.c_double), ("ast", C.c_double),
        ("orb", C.c_double), ("drb", C.c_double), ("stl", C.c_double), ("blk", C.c_double),
        ("pf", C.c_double), ("d_perim", C.c_double), ("d_rim", C.c_double),
        ("stamina", C.c_double), ("rating", C.c_double),
    ]


class TIn(C.Structure):
    _fields_ = [
        ("n", C.c_int), ("pad_", C.c_int), ("p", PIn * MAXP),
        ("trans", C.c_double), ("trans_allow", C.c_double), ("zone_allow", C.c_double * NZ),
        ("off_mult", C.c_double), ("def_mult", C.c_double), ("tov_force", C.c_double),
        ("orb_mult", C.c_double), ("iso", C.c_double), ("b2b", C.c_double),
        ("depth_bias", C.c_double), ("pad2_", C.c_double),
    ]


class GIn(C.Structure):
    _fields_ = [
        ("pace", C.c_double), ("foul_mult", C.c_double), ("home_foul_bias", C.c_double), ("hca", C.c_double),
        ("eff_scale", C.c_double), ("tov_scale", C.c_double), ("orb_scale", C.c_double), ("ft_scale", C.c_double),
        ("three_scale", C.c_double), ("rim_scale", C.c_double), ("mid_scale", C.c_double), ("foul_scale", C.c_double),
        ("trans_scale", C.c_double), ("pace_scale", C.c_double),
        ("sf_rate", C.c_double * NZ), ("nsf_rate", C.c_double), ("and1", C.c_double * NZ),
        ("blk_base", C.c_double), ("steal_share", C.c_double), ("b2b_pen", C.c_double), ("fatigue_pen", C.c_double),
        ("sub_energy_w", C.c_double), ("trans_bonus_rim", C.c_double), ("trans_bonus_3", C.c_double),
        ("putback_bonus", C.c_double), ("min_gamma", C.c_double),
        ("rb_k", C.c_double), ("env_sd", C.c_double), ("pace_sd", C.c_double),
    ]


class Ev(C.Structure):
    _fields_ = [("period", C.c_int), ("clock", C.c_float), ("team", C.c_int), ("player", C.c_int),
                ("type", C.c_int), ("aux", C.c_int), ("zone", C.c_int), ("hs", C.c_int), ("as_", C.c_int)]


def _load():
    so = os.path.join(HERE, "libsim.so")
    src = os.path.join(HERE, "sim.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", so, src, "-lm"])
    lib = C.CDLL(so)
    lib.sim_games.restype = C.c_int
    lib.sim_games.argtypes = [C.POINTER(TIn), C.POINTER(TIn), C.POINTER(GIn), C.c_int, C.c_uint64,
                              C.POINTER(C.c_int), C.POINTER(C.c_int), C.POINTER(C.c_int),
                              C.POINTER(C.c_double), C.POINTER(C.c_double), C.POINTER(C.c_double),
                              C.POINTER(Ev), C.c_int, C.POINTER(C.c_int)]
    for name, st in [("sizeof_pin", PIn), ("sizeof_tin", TIn), ("sizeof_gin", GIn), ("sizeof_ev", Ev)]:
        f = getattr(lib, name); f.restype = C.c_int
        assert f() == C.sizeof(st), f"struct size mismatch {name}: C={f()} py={C.sizeof(st)}"
    return lib


LIB = _load()


def run(home: TIn, away: TIn, g: GIn, nsim: int, seed: int, want_box=True, want_ts=False, log=False, maxev=1500):
    fs = np.zeros(nsim * 2, dtype=np.int32)
    qs = np.zeros(nsim * 2 * NQ, dtype=np.int32)
    ot = np.zeros(nsim, dtype=np.int32)
    bs = np.zeros(2 * MAXP * NBOX, dtype=np.float64)
    bq = np.zeros(2 * MAXP * NBOX, dtype=np.float64)
    ts = np.zeros(nsim * 2 * NTS, dtype=np.float64) if want_ts else None
    evs = (Ev * maxev)() if log else None
    nev = C.c_int(0)
    P = lambda a, t: a.ctypes.data_as(C.POINTER(t)) if a is not None else None
    LIB.sim_games(C.byref(home), C.byref(away), C.byref(g), nsim, C.c_uint64(seed),
                  P(fs, C.c_int), P(qs, C.c_int), P(ot, C.c_int), P(bs, C.c_double), P(bq, C.c_double),
                  P(ts, C.c_double), evs, maxev if log else 0, C.byref(nev))
    out = {
        "scores": fs.reshape(nsim, 2),
        "quarters": qs.reshape(nsim, 2, NQ),
        "ot": ot,
        "box_sum": bs.reshape(2, MAXP, NBOX),
        "box_sq": bq.reshape(2, MAXP, NBOX),
    }
    if want_ts:
        out["tstats"] = ts.reshape(nsim, 2, NTS)
    if log:
        out["events"] = [
            dict(period=e.period, clock=float(e.clock), team=e.team, player=e.player, type=e.type,
                 aux=e.aux, zone=e.zone, hs=e.hs, as_=e.as_)
            for e in evs[: nev.value]
        ]
    return out
