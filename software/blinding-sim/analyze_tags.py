#!/usr/bin/env python3
"""
analyze_tags.py - blinding-attack check from time tags
======================================================
Reads a folder of time tags (from bb84_blinding_sim.py --tags, or lab data converted
to the same format), finds where the gates are, counts in-gate and out-of-gate
coincidences, computes QBER if the basis log is there, and decides: attack or not.

The program knows nothing about the simulation, so the same code runs on lab data.

Input folder
------------
tags.csv   time_ps, channel        (required)  one line per click, any order
meta.json                          (required)  see below
gates.csv / gates.npz              (optional)  gate, bob_basis, alice_basis, alice_bit
                                               -> needed only for sifting and QBER

meta.json fields used:
  fG_hz, tG_ps, t_out_ps, gates, pairs {"0":[1,2],"1":[3,4]},
  sync_channel (or null: gates follow a fixed clock from the first gate),
  gate0_start_ps (or null: found from the arrival-time histogram),
  system {n_mean, eB, fDCR_cps, sigma_dcr_cps, sigma_qintot_cps}  (paper thresholds)

How to run
----------
    python analyze_tags.py sim_results/tags_normal
    python analyze_tags.py sim_results/tags_dba --calib sim_results/tags_calib
    python analyze_tags.py RUN --pconf 0.9999 --offset-ps 12300

--calib points to a normal-operation run (no attack, longer is better); its
coincidence counts set the Poisson thresholds. Without it only the paper
thresholds (Stipcevic 2023, eqs. 12-21) are used.

Outputs (in the run folder): result.json, arrival_histogram.png
"""
import argparse, json, math, os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_run(d):
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    tags = pd.read_csv(os.path.join(d, "tags.csv"))
    t = tags["time_ps"].to_numpy(np.int64)
    c = tags["channel"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable")
    gates = None
    if os.path.exists(os.path.join(d, "gates.csv")):
        gates = pd.read_csv(os.path.join(d, "gates.csv"))
    elif os.path.exists(os.path.join(d, "gates.npz")):
        z = np.load(os.path.join(d, "gates.npz"))
        gates = pd.DataFrame({k: z[k] for k in z.files})
    return meta, t[o], c[o], gates


def detector_mask(c, meta):
    chans = [ch for pr in meta["pairs"].values() for ch in pr]
    return np.isin(c, chans)


def raw_phase(t, c, meta):
    """Arrival time of each detector click after its gate clock edge (before the offset), ps."""
    T = 1e12 / meta["fG_hz"]
    det = detector_mask(c, meta)
    td, cd = t[det], c[det]
    sch = meta.get("sync_channel")
    if sch:
        s = t[c == sch]
        k = np.searchsorted(s, td, side="right") - 1
        ok = k >= 0
        td, cd, k = td[ok], cd[ok], k[ok]
        return td - s[k], k, cd, T
    k = np.floor(td / T).astype(np.int64)
    return td - k * T, k, cd, T


def find_offset(ph, T, tG, bin_ps=50.0):
    """Gate start = the tG-wide window with the most clicks in the phase histogram."""
    nb = max(1, int(round(T / bin_ps)))
    h, edges = np.histogram(np.mod(ph, T), bins=nb, range=(0, T))
    w = max(1, int(round(tG / (T / nb))))
    s = np.convolve(np.concatenate([h, h[:w]]), np.ones(w), "valid")[:nb]   # window sum, wraps around
    lo = edges[np.argmax(s)]
    v = np.mod(np.mod(ph, T) - lo, T)               # clicks measured from that window's start
    v = v[v < tG]
    centre = lo + (np.median(v) if v.size else tG / 2)   # centre the gate on the arrival peak
    return float(np.mod(centre - tG / 2, T))


def classify(t, c, meta, offset):
    ph0, k0, cd, T = raw_phase(t, c, meta)
    ph = ph0 - offset
    shift = np.floor(ph / T).astype(np.int64)        # clicks before the offset belong to the previous gate
    ph = ph - shift * T
    k = k0 + shift
    tG, tout = meta["tG_ps"], meta["t_out_ps"]
    N = int(meta["gates"])
    ok = (k >= 0) & (k < N)
    ph, k, cd = ph[ok], k[ok], cd[ok]
    ing = ph < tG
    outg = (ph >= tG) & (ph < tG + tout)
    return ph, k, cd, ing, outg, T


def pair_tables(meta):
    pair_of, bit_of = {}, {}
    for p, (a, b) in meta["pairs"].items():
        pair_of[a], pair_of[b] = int(p), int(p)
        bit_of[a], bit_of[b] = 1, 2
    return pair_of, bit_of


def per_gate_masks(k, cd, sel, meta):
    """For each (gate, pair) with clicks in `sel`: which detectors clicked (1, 2 or 3 = both)."""
    pair_of, bit_of = pair_tables(meta)
    pr = np.vectorize(pair_of.get)(cd[sel]) if sel.any() else np.array([], int)
    bt = np.vectorize(bit_of.get)(cd[sel]) if sel.any() else np.array([], int)
    key = k[sel] * 2 + pr
    uk, inv = np.unique(key, return_inverse=True)
    acc = np.zeros(uk.size, np.int64)
    np.bitwise_or.at(acc, inv, bt)
    return uk // 2, uk % 2, acc


def count(t, c, meta, offset):
    ph, k, cd, ing, outg, T = classify(t, c, meta, offset)
    gi, pi, mi = per_gate_masks(k, cd, ing, meta)
    go, po, mo = per_gate_masks(k, cd, outg, meta)
    n_in = int(2 * (mi == 3).sum() + ((mi == 1) | (mi == 2)).sum())   # detector-gates with a click
    return dict(c_in=int((mi == 3).sum()), c_out=int((mo == 3).sum()), n_in=n_in,
                in_gate=(gi, pi, mi)), (ph, k, cd)


def sift(in_gate, gates, rng, shift=0):
    gi, pi, mi = in_gate
    gi = gi + shift
    ok = (gi >= 0) & (gi < len(gates))
    gi, pi, mi = gi[ok], pi[ok], mi[ok]
    bb = gates["bob_basis"].to_numpy()[gi]
    sel = pi == bb                                   # clicks in the basis Bob's QRNG selected
    gi, mi = gi[sel], mi[sel]
    bit = np.where(mi == 1, 0, np.where(mi == 2, 1, rng.integers(0, 2, mi.size)))
    sifted = gates["alice_basis"].to_numpy()[gi] == gates["bob_basis"].to_numpy()[gi]
    err = sifted & (bit != gates["alice_bit"].to_numpy()[gi])
    return int(sifted.sum()), int(err.sum())


def paper_thresholds(f_qintot, meta, pconf):
    s = meta["system"]
    n, eB, fD = s["n_mean"], s["eB"], s["fDCR_cps"]
    fG, tG, tout = meta["fG_hz"], meta["tG_ps"] * 1e-12, meta["t_out_ps"] * 1e-12
    pq = min(max(f_qintot / fG - 4 * tG * fD, 1e-12), 1 - 1e-12)                       # eq 12
    eq = (1 - (1 - pq) ** (1 / n)) / eB                                                 # eq 14
    s_q = math.sqrt(s["sigma_qintot_cps"] ** 2 / fG ** 2 + 16 * tG ** 2 * s["sigma_dcr_cps"] ** 2) \
        * (1 - pq) ** (1 / n - 1) / (n * eB)                                            # eq 15
    s_in = math.sqrt(4 * tG ** 4 * fD ** 4 + n ** 4 * eB ** 4 * eq ** 4 / 16 * (s_q / eq) ** 2)  # eq 16
    s_out = math.sqrt(4 * tout ** 4 * fD ** 4 * (s["sigma_dcr_cps"] / fD) ** 2)        # eq 17
    kk = 1 / math.sqrt(1 - pconf)                                                       # eqs 20-21
    return s_in * kk, s_out * kk, eq


def plot_hist(ph, cd, T, meta, offset_found, path):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    tG, tout = meta["tG_ps"], meta["t_out_ps"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    cols = {1: "#1f5fbf", 2: "#7fa7e0", 3: "#c0392b", 4: "#e59a90"}
    names = {int(k): v for k, v in meta["channels"].items()}
    zoom = 6 * tG
    for ax, lo, hi, nb, title in [(axes[0], 0, T, 400, "Whole gate period"),
                                  (axes[1], -zoom / 2, tG + zoom / 2, 200, "Around the gate")]:
        for ch in sorted(cols):
            v = ph[cd == ch]
            if lo < 0:
                v = np.where(v > T + lo, v - T, v)
            h, e = np.histogram(v, bins=nb, range=(lo, hi))
            ax.step(e[:-1] / 1e3, np.maximum(h, 0.5), where="post", lw=0.9, color=cols[ch],
                    label=f"ch {ch} ({names.get(ch, '')})")
        ax.axvspan(0, tG / 1e3, color="#2e8b57", alpha=0.18, lw=0, label="gate")
        ax.axvspan(tG / 1e3, min(hi, tG + tout) / 1e3, color="#999999", alpha=0.12, lw=0,
                   label="out of gate")
        ax.set_yscale("log"); ax.set_ylim(0.7, None)
        ax.set_xlim(lo / 1e3, hi / 1e3)
        ax.set_xlabel("Time after gate start [ns]"); ax.set_title(title, loc="left")
    axes[0].set_ylabel("Clicks per bin")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(0.83, 0.5))
    fig.suptitle(f"{meta.get('scenario', '')}: gate start {offset_found / 1e3:.2f} ns after the clock edge",
                 fontsize=7, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def analyze(run, calib=None, pconf=0.9999, offset_ps=None, seed=0, figure=True, verbose=True):
    meta, t, c, gates = load_run(run)
    rng = np.random.default_rng(seed)
    N = int(meta["gates"])
    ph0, _, _, T = raw_phase(t, c, meta)
    if offset_ps is None:
        offset_ps = meta.get("gate0_start_ps")
    found = offset_ps is None
    if found:
        offset_ps = find_offset(ph0, T, meta["tG_ps"])
    r, (ph, k, cd) = count(t, c, meta, offset_ps)
    res = dict(run=os.path.basename(os.path.normpath(run)), gates=N, duration_s=N / meta["fG_hz"],
               gate_offset_ps=offset_ps, offset_found_from_data=found,
               clicks=int(detector_mask(c, meta).sum()), in_gate_clicks=r["n_in"],
               c_in=r["c_in"], c_out=r["c_out"], p_in=r["c_in"] / N, p_out=r["c_out"] / N)
    if gates is not None:                           # gate numbering: pick the shift with fewest errors
        q = {s: (lambda x: x[1] / max(x[0], 1))(sift(r["in_gate"], gates, rng, s)) for s in range(-3, 4)}
        best = min(q, key=q.get)
        if q[best] > 0.25:                          # no shift gives a working key: keep the clock numbering
            best = 0
        sf, er = sift(r["in_gate"], gates, rng, best)
        res.update(gate_index_shift=best, sifted=sf, errors=er, qber=er / sf if sf else None)
    thr_in, thr_out, eq = paper_thresholds(r["n_in"] / N * meta["fG_hz"], meta, pconf)
    res.update(eQCh_est=eq, thr_paper_in=thr_in, thr_paper_out=thr_out,
               alarm_paper=bool(res["p_in"] >= thr_in or res["p_out"] >= thr_out))
    if calib:
        cm, ct, cc, _ = load_run(calib)
        cph, _, _, cT = raw_phase(ct, cc, cm)
        coff = cm.get("gate0_start_ps") or find_offset(cph, cT, cm["tG_ps"])
        cr, _ = count(ct, cc, cm, coff)
        Nc = int(cm["gates"])
        lam_in = stats.chi2.ppf(0.99, 2 * (cr["c_in"] + 1)) / 2 * N / Nc
        lam_out = stats.chi2.ppf(0.99, 2 * (cr["c_out"] + 1)) / 2 * N / Nc
        k_in = int(stats.poisson.isf(1 - pconf, lam_in)) + 1
        k_out = int(stats.poisson.isf(1 - pconf, lam_out)) + 1
        res.update(calib_run=os.path.basename(os.path.normpath(calib)), calib_gates=Nc,
                   calib_c_in=cr["c_in"], calib_c_out=cr["c_out"],
                   thr_poisson_in_count=k_in, thr_poisson_out_count=k_out,
                   alarm_poisson=bool(r["c_in"] >= k_in or r["c_out"] >= k_out))
    # with a calibration run its thresholds decide; the paper thresholds are reported beside them
    alarm = res["alarm_poisson"] if calib else res["alarm_paper"]
    res["decided_by"] = "poisson (calibration run)" if calib else "paper thresholds"
    res["verdict"] = "ATTACK SUSPECTED" if alarm else "no alarm"
    with open(os.path.join(run, "result.json"), "w") as f:
        json.dump(res, f, indent=2)
    if figure:
        plot_hist(ph, cd, T, meta, offset_ps, os.path.join(run, "arrival_histogram.png"))
    if verbose:
        for kk, v in res.items():
            print(f"  {kk:24s} {v:.4g}" if isinstance(v, float) else f"  {kk:24s} {v}")
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description="Blinding-attack check from time tags")
    p.add_argument("run", help="folder with tags.csv and meta.json")
    p.add_argument("--calib", default=None, help="folder of a normal-operation run for Poisson thresholds")
    p.add_argument("--pconf", type=float, default=0.9999)
    p.add_argument("--offset-ps", type=float, default=None, help="gate start after the clock edge [ps]")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-figure", action="store_true")
    a = p.parse_args(argv)
    return analyze(a.run, a.calib, a.pconf, a.offset_ps, a.seed, not a.no_figure)


if __name__ == "__main__":
    main()
