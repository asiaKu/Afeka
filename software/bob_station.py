#!/usr/bin/env python3
"""
bob_station.py - the logic of Bob's receiver station (no user interface here)
=============================================================================
What the operator console (bob_console.py) runs. Kept apart from the window so
that it can be tested on its own and later driven by the real hardware.

Data sources - each gives the clicks of one session at a time:
    SimSource     clicks from bb84_blinding_sim.make_tags; Eve can be switched
                  on and off while the station runs (test equipment).
    ReplaySource  clicks from a recorded tags.csv / meta.json (simulation or lab).
    FpgaSource    placeholder for the development board (not written yet).

BobStation:
    calibrate()   sessions without an attacker -> gate position and thresholds
    process()     one session -> counts, QBER, alarm, key bookkeeping
    After an alarm the key generation stays stopped until the operator resets it.

A session is a block of gates (for example 1e6 gates = 0.1 s at 10 MHz). The
decision uses the same code as analyze_tags.py.
"""
import math
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

import bb84_blinding_sim as sim
import analyze_tags as an

ATTACKS = {"normal": "אין תוקף", "dba": "סנוור + מצבים מזויפים", "cw": "אור חזק"}


def make_meta(fG, tG, t_out, N, system, scenario="", sync=False):
    return {"format": "bb84-tags v1", "time_unit": "ps", "scenario": scenario, "gates": int(N),
            "fG_hz": fG, "tG_ps": tG * 1e12, "t_out_ps": t_out * 1e12,
            "channels": {"1": "H", "2": "V", "3": "D", "4": "A"}, "pairs": {"0": [1, 2], "1": [3, 4]},
            "sync_channel": 5 if sync else None, "gate0_start_ps": None, "system": system}


# --------------------------------------------------------------------------- sources
class SimSource:
    """Simulated receiver hardware. `attack` can be changed between sessions."""
    kind = "sim"

    def __init__(self, fG=10e6, tG=5e-9, preset="typical", seed=1, delay=12.3e-9):
        self.a = sim.get_args(["--preset", preset, "--fG", f"{fG:g}", "--tG", f"{tG:g}",
                               "--seed", str(seed), "--delay", f"{delay:g}"])
        self.rng = np.random.default_rng(seed)
        self.attack = "normal"

    def set_attack(self, attack, m=None, fBPR=None, polarized=None, predictable=None, f_req=None):
        """attack: normal | dba | cw. The other settings are the game's attack variants."""
        self.attack = attack
        if m is not None:
            self.a.m = m
        if fBPR is not None:
            self.a.fBPR = fBPR
        if polarized is not None:
            self.a.blind_polarized = bool(polarized)
        if predictable is not None:
            self.a.qrng_predictable = bool(predictable)
        if f_req is not None:
            self.a.f_req = f_req

    def label(self):
        if self.attack == "dba":
            return "סנוור, פולסים מקוטבים" if getattr(self.a, "blind_polarized", False) else "סנוור"
        return ATTACKS[self.attack] if self.attack != "normal" else "אין"

    def meta(self, N):
        a = self.a
        return make_meta(a.fG, a.tG, sim.t_out_of(a), N,
                         {"n_mean": a.n_mean, "eB": a.eB, "fDCR_cps": a.fDCR,
                          "sigma_dcr_cps": a.sigma_dcr, "sigma_qintot_cps": a.sigma_qintot},
                         scenario=self.attack) | {"eve": self.label()}

    def next_session(self, N):
        t, c, g = sim.make_tags(self.a, self.attack, int(N), self.rng)
        return t, c, g, self.meta(N)


class ReplaySource:
    """Plays a recorded run session by session (no sync channel: fixed gate clock)."""
    kind = "replay"

    def __init__(self, tags, meta, gates=None):
        self.t = tags["time_ps"].to_numpy(np.int64)
        self.c = tags["channel"].to_numpy(np.int64)
        o = np.argsort(self.t, kind="stable")
        self.t, self.c = self.t[o], self.c[o]
        self.m0, self.g = meta, gates
        self.T = 1e12 / meta["fG_hz"]
        self.pos = 0
        self.total = int(meta["gates"])

    def remaining(self):
        return self.total - self.pos

    def next_session(self, N):
        N = int(N)
        if self.pos + N > self.total:
            return None
        lo, hi = self.pos * self.T, (self.pos + N) * self.T
        i0, i1 = np.searchsorted(self.t, [lo, hi])
        t = self.t[i0:i1] - int(round(lo))
        c = self.c[i0:i1]
        g = None
        if self.g is not None:
            g = self.g.iloc[self.pos:self.pos + N].reset_index(drop=True)
        meta = dict(self.m0, gates=N)
        self.pos += N
        return t, c, g, meta


class FpgaSource:
    """Placeholder for the development board.

    The board is expected to deliver, for each session, either every click
    (time, channel) like a time-tagger, or - at high rates - a summary:
    clicks per detector, in-gate and out-of-gate coincidences, sifted bits.
    next_session() must then return the same tuple as the other sources,
    or BobStation.process_summary() can be added for the summary form.
    """
    kind = "fpga"

    def __init__(self, port=None):
        raise NotImplementedError("FPGA connection is not written yet")


# --------------------------------------------------------------------------- station
class BobStation:
    def __init__(self, pconf=0.9999, qber_limit=0.11, seed=0, monitor_coinc=True):
        self.pconf, self.qber_limit = pconf, qber_limit
        self.monitor_coinc = monitor_coinc   # False = an ordinary receiver that checks only the QBER
        self.key_eve = 0                     # bits in the kept key that Eve also knows
        self.discarded = 0                   # bits thrown away by the operator
        self.public = []                     # what Bob announces on the public channel (Eve sees it)
        self.rng = np.random.default_rng(seed)
        self.calibrated = False
        self.offset = None
        self.k_in = self.k_out = None
        self.N = None
        self.history = []          # one dict per session
        self.log = []              # events for the operator
        self.key_halted = False
        self.key_bits = 0          # sifted bits kept while the key was running
        self.key_errors = 0
        self.last = None           # last session's arrival phases, for the histogram

    # ---- events
    def event(self, kind, text, session=None):
        self.log.append({"זמן": datetime.now().strftime("%H:%M:%S"),
                         "מושב": len(self.history) if session is None else session, "סוג": kind, "פירוט": text})

    # ---- calibration: sessions with no attacker
    def calibrate(self, source, n_sessions, N):
        sess = [source.next_session(N) for _ in range(int(n_sessions))]
        sess = [s for s in sess if s is not None]
        if not sess:
            raise RuntimeError("no data for calibration")
        meta = sess[0][3]
        ph = []
        for t, c, g, m in sess:
            p, _, _, T = an.raw_phase(t, c, m)
            ph.append(p)
        self.offset = an.find_offset(np.concatenate(ph), T, meta["tG_ps"])
        cin = cout = 0
        for t, c, g, m in sess:
            r, _ = an.count(t, c, m, self.offset)
            cin += r["c_in"]; cout += r["c_out"]
        Ncal = int(N) * len(sess)
        lam_in = stats.chi2.ppf(0.99, 2 * (cin + 1)) / 2 * N / Ncal
        lam_out = stats.chi2.ppf(0.99, 2 * (cout + 1)) / 2 * N / Ncal
        self.lam = (lam_in, lam_out)
        self.set_pconf(self.pconf)
        self.N, self.fG = int(N), meta["fG_hz"]
        self.calibrated = True
        self.cal = dict(sessions=len(sess), gates=Ncal, c_in=cin, c_out=cout)
        self.event("כיול", f"{len(sess)} מושבים ({Ncal:,} חלונות): {cin} צירופים בחלון, {cout} מחוצה לו. "
                           f"ספים למושב: {self.k_in} בחלון, {self.k_out} מחוץ לחלון. "
                           f"תחילת חלון {self.offset / 1e3:.2f} ns אחרי השעון.")
        return self.cal

    def set_pconf(self, pconf):
        """Thresholds for a confidence level, from the calibration already made."""
        self.pconf = pconf
        lam_in, lam_out = self.lam
        self.k_in = int(stats.poisson.isf(1 - pconf, lam_in)) + 1
        self.k_out = int(stats.poisson.isf(1 - pconf, lam_out)) + 1

    def _sift(self, in_gate, g):
        """Sifted bits, errors, and how many sifted bits Eve knows (simulation only)."""
        gi, pi, mi = in_gate
        ok = (gi >= 0) & (gi < len(g))
        gi, pi, mi = gi[ok], pi[ok], mi[ok]
        bb = g["bob_basis"].to_numpy()[gi]
        sel = pi == bb
        gi, mi, bb = gi[sel], mi[sel], bb[sel]
        bit = np.where(mi == 1, 0, np.where(mi == 2, 1, self.rng.integers(0, 2, mi.size)))
        ab = g["alice_basis"].to_numpy()[gi]
        sifted = ab == bb
        err = sifted & (bit != g["alice_bit"].to_numpy()[gi])
        known = np.zeros_like(sifted)
        if "eve_basis" in g:
            known = sifted & (g["eve_basis"].to_numpy()[gi] == ab)
        return int(sifted.sum()), int(err.sum()), int(known.sum())

    def say(self, text):
        self.public.append({"מושב": len(self.history), "בוב מודיע": text})

    # ---- one session
    def process(self, t, c, g, meta):
        r, (ph, k, cd) = an.count(t, c, meta, self.offset)
        sifted = errors = None
        known = 0
        if g is not None:
            sifted, errors, known = self._sift(r["in_gate"], g)
        qber = errors / sifted if sifted else None
        reasons = []
        if self.monitor_coinc and r["c_in"] >= self.k_in:
            reasons.append("צירופים בתוך החלון")
        if self.monitor_coinc and r["c_out"] >= self.k_out:
            reasons.append("צירופים מחוץ לחלון")
        if qber is not None and sifted >= 100 and qber > self.qber_limit:
            reasons.append("QBER גבוה")
        alarm = bool(reasons)
        dur = meta["gates"] / meta["fG_hz"]
        clicks = {ch: int((c == ch).sum()) for ch in (1, 2, 3, 4)}
        if alarm and not self.key_halted:
            self.key_halted = True
            self.public.append({"מושב": len(self.history) + 1,
                                "בוב מודיע": "זוהתה חריגה. הפקת המפתח נעצרה, והביטים של המושב נזרקים."})
            self.event("התרעה", "חשד לתקיפה (" + ", ".join(reasons) + f"): {r['c_in']} צירופים בחלון "
                       f"(סף {self.k_in}), {r['c_out']} מחוץ לחלון (סף {self.k_out}). הפקת המפתח נעצרה.",
                       session=len(self.history) + 1)
        kept = kept_eve = 0
        if not self.key_halted and sifted:
            kept, kept_eve = sifted, known
            self.key_bits += sifted
            self.key_errors += errors
            self.key_eve += known
        row = dict(session=len(self.history) + 1, time_s=(len(self.history) + 1) * dur,
                   c_in=r["c_in"], c_out=r["c_out"], thr_in=self.k_in, thr_out=self.k_out,
                   sifted=sifted, errors=errors, qber=qber, alarm=alarm, reasons=", ".join(reasons),
                   key_running=not self.key_halted, bits_kept=kept, eve_kept=kept_eve,
                   eve_known=known, truth=meta.get("eve", ""), discarded=False,
                   **{f"cps_{n}": clicks[ch] / dur for ch, n in zip((1, 2, 3, 4), "HVDA")})
        self.history.append(row)
        self.last = (ph, cd, meta)
        return row

    def reset_alarm(self):
        if self.key_halted:
            self.key_halted = False
            self.event("איפוס", "המפעיל אישר חזרה להפקת מפתח.")
            self.say("ממשיכים בהפקת מפתח.")

    def new_round(self):
        """Start again with the same calibration (for the demonstration game)."""
        self.history, self.log, self.public = [], [], []
        self.key_halted = False
        self.key_bits = self.key_errors = self.key_eve = self.discarded = 0
        self.last = None
        self.event("סיבוב חדש", "הנתונים אופסו; הכיול נשמר.")

    def eve_lost(self):
        """Bits Eve learned in sessions whose key Bob did not keep."""
        return sum(r["eve_known"] - (0 if r["discarded"] else r["eve_kept"]) for r in self.history)

    def discard_last(self, n):
        """Throw away the key bits of the last n sessions that are still in the key."""
        bits = eve = 0
        for row in self.history[-int(n):]:
            if row["bits_kept"] and not row["discarded"]:
                bits += row["bits_kept"]; eve += row["eve_kept"]
                self.key_errors -= row["errors"] or 0
                row["discarded"] = True
        self.key_bits -= bits; self.key_eve -= eve; self.discarded += bits
        self.event("מחיקה", f"המפעיל מחק {bits:,} ביטים מ-{int(n)} המושבים האחרונים.")
        self.say(f"מוחקים את המפתח של {int(n)} המושבים האחרונים.")
        return bits

    def history_df(self):
        return pd.DataFrame(self.history)
