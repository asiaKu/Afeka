#!/usr/bin/env python3
"""
bb84_blinding_sim.py  (version 2)
=================================
Monte Carlo simulation of a BB84 receiver with FULLY ACTIVE basis selection
(an optical switch driven by a private internal QRNG routes all incoming light
to one basis pair), under normal operation and under two attacks.
Model and defense criterion: M. Stipcevic, Entropy 25, 1518 (2023), Sec. 5.

Scenarios
---------
normal : Alice sends weak coherent pulses, no attacker.
cw     : strong-light model (paper eq. 10): Eve adds light with a mean of m photons
         per gate at Bob, split evenly between the two detectors of the selected
         basis. Detectors are not blinded.
dba    : detector-blinding attack with fake states. Detectors are blinded (no Geiger
         clicks). Eve measures each qubit in a random basis and resends a fake state
         with power between Pthr and 2*Pthr: one click if her basis equals Bob's,
         nothing otherwise (50% loss, QBER ~ 0). To keep the detectors blinded she
         sends blinding pulses at rate fBPR; each pulse in the observed out-of-gate
         window gives one coincidence in the selected pair (paper eq. 11).

Hardware imperfections (all off by default; --preset typical turns them on)
---------------------------------------------------------------------------
--p-xt       crosstalk: a click makes the other detector of its pair click too.
             Typical value 0.01 = the paper's upper bound for coincidences caused by
             polarizer imperfection ("typically less than 0.01", Sec. 5).
--ext-db     switch extinction ratio [dB]: a fraction 10^(-ext/10) of the light goes
             to the non-selected basis. Typical 20 dB = the target in the report.
--p-ap       afterpulsing probability per click (afterpulse lands in the following
             out-of-gate window). Typical 0.01: order of magnitude for Si SPAD
             modules - REPLACE WITH YOUR DATASHEET VALUE.
--tau-d      detector dead time [s]. Typical 25e-9: order of magnitude for Si SPAD
             modules - REPLACE WITH YOUR DATASHEET VALUE.
--jitter     timing jitter, rms [s]; a click can be tagged outside its gate.
             Typical 350e-12: order of magnitude for Si SPAD modules - REPLACE.

Decision criteria (both are computed for every session)
-------------------------------------------------------
poisson : thresholds from a calibration run of normal operation; a threshold is the
          smallest count k with P(K >= k) <= 1 - pCONF (Poisson statistics).
paper   : thresholds of the paper, eqs. 12-21: channel efficiency estimated from the
          session's total in-gate detection rate, uncertainties propagated, and
          p_THR = sigma / sqrt(1 - pCONF) (Chebyshev). Uses --sigma-dcr and
          --sigma-qintot (paper values 100 cps and 1 kcps).
A session is flagged if either coincidence probability reaches its threshold.

How to run
----------
    pip install numpy scipy pandas matplotlib
    python bb84_blinding_sim.py                           # ideal hardware, paper parameters
    python bb84_blinding_sim.py --preset typical          # typical imperfections switched on
    python bb84_blinding_sim.py --preset typical --p-ap 0.005   # override one value
    python bb84_blinding_sim.py --fG 1e3 --t-out 1e-6     # low-rate (galvo) design
    python bb84_blinding_sim.py --sensitivity             # each imperfection alone, then all together
    python bb84_blinding_sim.py --help

Outputs (folder --outdir, default ./sim_results):
    sessions.csv, summary.csv, fig1_coincidences.png, fig2_detection_vs_m.png
    with --sensitivity: sensitivity.csv, fig3_sensitivity.png

Time tags (version 3)
---------------------
    python bb84_blinding_sim.py --preset typical --tags normal,cw,dba
writes, for each scenario, a folder tags_<scenario>/ with
    tags.csv   time_ps, channel   - every click, as a time-tagger records it
                                    (1=H 2=V 3=D 4=A, 5=sync if --tag-sync)
    gates.csv  gate, bob_basis, alice_basis, alice_bit  (gates.npz above 2e6 gates)
    meta.json  rates, windows, channel map, system parameters
Analyse them with analyze_tags.py - the same program is meant for lab data.
"""
import argparse, os, math
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TYPICAL = {"p_xt": 0.01, "ext_db": 20.0, "p_ap": 0.01, "tau_d": 25e-9, "jitter": 350e-12}
IDEAL = {"p_xt": 0.0, "ext_db": None, "p_ap": 0.0, "tau_d": 0.0, "jitter": 0.0}


def get_args(argv=None):
    p = argparse.ArgumentParser(description="BB84 active-receiver blinding-attack simulation")
    p.add_argument("--fG", type=float, default=10e6, help="gate (qubit) rate [Hz]")
    p.add_argument("--tG", type=float, default=5e-9, help="gate width [s]")
    p.add_argument("--t-out", type=float, default=None, help="observed out-of-gate window per period [s] (default 1/fG - tG)")
    p.add_argument("--n-mean", type=float, default=0.1, help="mean photon number per pulse")
    p.add_argument("--eB", type=float, default=0.25, help="Bob detection efficiency")
    p.add_argument("--eQCh", type=float, default=0.16, help="quantum channel transmission")
    p.add_argument("--fDCR", type=float, default=1e3, help="dark count rate per detector [cps]")
    p.add_argument("--e-opt", type=float, default=0.01, help="optical misalignment error probability")
    p.add_argument("--m", type=float, default=20.0, help="strong-light photons per gate at Bob (cw)")
    p.add_argument("--fBPR", type=float, default=140e3, help="blinding pulse rate [Hz] (dba)")
    p.add_argument("--preset", choices=["ideal", "typical"], default="ideal")
    p.add_argument("--p-xt", type=float, default=None, help="crosstalk probability")
    p.add_argument("--ext-db", type=float, default=None, help="switch extinction ratio [dB]")
    p.add_argument("--p-ap", type=float, default=None, help="afterpulsing probability")
    p.add_argument("--tau-d", type=float, default=None, help="dead time [s]")
    p.add_argument("--jitter", type=float, default=None, help="timing jitter rms [s]")
    p.add_argument("--sigma-dcr", type=float, default=100.0, help="uncertainty of DCR [cps] (paper)")
    p.add_argument("--sigma-qintot", type=float, default=1e3, help="uncertainty of total in-gate rate [cps] (paper)")
    p.add_argument("--pconf", type=float, default=0.9999, help="confidence level per criterion")
    p.add_argument("--gates", type=int, default=1_000_000, help="gates per session")
    p.add_argument("--cal-gates", type=int, default=20_000_000, help="gates in the calibration run")
    p.add_argument("--normal-sessions", type=int, default=100)
    p.add_argument("--attack-sessions", type=int, default=30)
    p.add_argument("--sweep-sessions", type=int, default=10, help="sessions per point of the m sweep (0 = skip)")
    p.add_argument("--sensitivity", action="store_true", help="run each imperfection alone and all together")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--outdir", default="sim_results")
    g = p.add_argument_group("time-tag export (version 3)")
    g.add_argument("--tags", default=None,
                   help="write time-tag files instead of running the statistics, for these scenarios, "
                        "comma separated: normal,cw,dba")
    g.add_argument("--tag-gates", type=int, default=1_000_000, help="gates per time-tag file")
    g.add_argument("--delay", type=float, default=12.3e-9,
                   help="fixed delay from gate clock to detector clicks [s] (cable + electronics); "
                        "the analysis has to find it, as in the lab")
    g.add_argument("--ap-delay", type=float, default=20e-9,
                   help="mean extra delay of an afterpulse after the dead time [s] - placeholder")
    g.add_argument("--tag-sync", action="store_true",
                   help="also write a sync channel (5) with one tag per gate, like a laser trigger")
    a = p.parse_args(argv)
    base = TYPICAL if a.preset == "typical" else IDEAL
    for k, v in base.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


def t_out_of(a):
    return a.t_out if a.t_out is not None else 1 / a.fG - a.tG


def run_chunk(n, a, scen, m, rng):
    """Simulate n gates; returns counts."""
    R = lambda: rng.random(n)
    t_out = t_out_of(a)
    pd_in = 1 - math.exp(-a.fDCR * a.tG)
    leak = 10 ** (-a.ext_db / 10) if a.ext_db else 0.0
    ab, ak, bb = rng.integers(0, 2, n), rng.integers(0, 2, n), rng.integers(0, 2, n)
    match = ab == bb
    z = np.zeros(n, bool)
    if scen == "dba":
        eb = rng.integers(0, 2, n)
        ebit = np.where(eb == ab, ak, rng.integers(0, 2, n))
        hit = eb == bb
        S0, S1, O0, O1 = hit & (ebit == 0), hit & (ebit == 1), z.copy(), z.copy()
    else:
        k = rng.poisson(a.n_mean * a.eQCh, n)
        k_o = rng.binomial(k, leak)                 # photons leaking to the other basis
        k_s = k - k_o
        ncorr, nhalf = rng.binomial(k_s, 1 - a.e_opt), rng.binomial(k_s, 0.5)
        nA = np.where(match, np.where(ak == 0, ncorr, k_s - ncorr), nhalf)
        S0, S1 = rng.binomial(nA, a.eB) > 0, rng.binomial(k_s - nA, a.eB) > 0
        no = rng.binomial(k_o, 0.5)
        O0, O1 = rng.binomial(no, a.eB) > 0, rng.binomial(k_o - no, a.eB) > 0
        if scen == "cw":
            ps = 1 - math.exp(-a.eB * m * (1 - leak) / 2)
            po = 1 - math.exp(-a.eB * m * leak / 2)
            S0 |= R() < ps; S1 |= R() < ps; O0 |= R() < po; O1 |= R() < po
        S0 |= R() < pd_in; S1 |= R() < pd_in; O0 |= R() < pd_in; O1 |= R() < pd_in
        if a.p_xt > 0:                              # crosstalk inside each pair
            x0, x1 = S1 & (R() < a.p_xt), S0 & (R() < a.p_xt)
            S0, S1 = S0 | x0, S1 | x1
            x0, x1 = O1 & (R() < a.p_xt), O0 & (R() < a.p_xt)
            O0, O1 = O0 | x0, O1 | x1
        nblock = int(a.tau_d * a.fG)                # dead time longer than one period
        if nblock > 0:
            out = []
            for d in (S0, S1, O0, O1):
                blocked = np.zeros(n, bool)
                for j in range(1, min(nblock, 10) + 1):
                    blocked[j:] |= d[:-j]
                out.append(d & ~blocked)
            S0, S1, O0, O1 = out
    p_leak = 2 * stats.norm.sf(a.tG / 2 / a.jitter) if a.jitter > 0 else 0.0
    ins, leaks = [], []
    for d in (S0, S1, O0, O1):                      # jitter moves clicks out of the gate
        lk = d & (R() < p_leak) if p_leak > 0 else z
        ins.append(d & ~lk); leaks.append(lk)
    S0i, S1i, O0i, O1i = ins
    if scen == "dba":
        c_out = int((R() < min(1.0, a.fBPR * t_out)).sum())
    else:
        outs = []
        dead_in_window = max(0.0, a.tau_d - a.tG / 2)
        q_full = 1 - math.exp(-a.fDCR * t_out)
        q_short = 1 - math.exp(-a.fDCR * max(0.0, t_out - dead_in_window))
        for d, lk in zip(ins, leaks):
            q = np.where(d, q_short, q_full)
            o = (R() < q) | lk
            if a.p_ap > 0:
                o |= d & (R() < a.p_ap)
            outs.append(o)
        c_out = int((outs[0] & outs[1]).sum() + (outs[2] & outs[3]).sum())
    c_in = int((S0i & S1i).sum() + (O0i & O1i).sum())
    n_in = int(S0i.sum() + S1i.sum() + O0i.sum() + O1i.sum())
    click = S0i | S1i
    bob = np.where(S0i & ~S1i, 0, np.where(S1i & ~S0i, 1, rng.integers(0, 2, n)))
    sifted = match & click
    return dict(gates=n, c_in=c_in, c_out=c_out, n_in=n_in, sifted=int(sifted.sum()),
                errors=int((sifted & (bob != ak)).sum()))


def run_session(N, a, scen, m, rng, chunk=1_000_000):
    tot = None
    left = N
    while left > 0:
        r = run_chunk(min(chunk, left), a, scen, m, rng)
        tot = r if tot is None else {k: tot[k] + r[k] for k in tot}
        left -= min(chunk, left)
    return tot


def paper_thresholds(f_qintot, a, pconf):
    """Thresholds of Stipcevic (2023), eqs. 12-21. f_qintot: total in-gate detection rate [cps]."""
    n, eB, tG, fG, fD = a.n_mean, a.eB, a.tG, a.fG, a.fDCR
    pq = f_qintot / fG - 4 * tG * fD                                   # eq 12
    pq = min(max(pq, 1e-12), 1 - 1e-12)
    eq = (1 - (1 - pq) ** (1 / n)) / eB                                 # eq 14
    s_q = math.sqrt(a.sigma_qintot ** 2 / fG ** 2 + 16 * tG ** 2 * a.sigma_dcr ** 2) \
        * (1 - pq) ** (1 / n - 1) / (n * eB)                            # eq 15
    s_in = math.sqrt(4 * tG ** 4 * fD ** 4 + n ** 4 * eB ** 4 * eq ** 4 / 16 * (s_q / eq) ** 2)  # eq 16
    s_out = math.sqrt(4 * t_out_of(a) ** 4 * fD ** 4 * (a.sigma_dcr / fD) ** 2)                 # eq 17
    k = 1 / math.sqrt(1 - pconf)                                        # eqs 20, 21
    return s_in * k, s_out * k, eq


def poisson_threshold(lam, pconf):
    return int(stats.poisson.isf(1 - pconf, lam)) + 1


def simulate(a, make_figs=True, verbose=True):
    os.makedirs(a.outdir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    N = a.gates
    cal = run_session(a.cal_gates, a, "normal", 0, rng)
    lam_in = stats.chi2.ppf(0.99, 2 * (cal["c_in"] + 1)) / 2 * N / a.cal_gates
    lam_out = stats.chi2.ppf(0.99, 2 * (cal["c_out"] + 1)) / 2 * N / a.cal_gates
    k_in, k_out = poisson_threshold(lam_in, a.pconf), poisson_threshold(lam_out, a.pconf)
    if verbose:
        print(f"Imperfections: p_xt={a.p_xt}, ext_db={a.ext_db}, p_ap={a.p_ap}, tau_d={a.tau_d:g}, jitter={a.jitter:g}")
        print(f"Calibration ({a.cal_gates:.1e} gates): {cal['c_in']} in-gate, {cal['c_out']} out-of-gate coincidences")
        print(f"Poisson thresholds per session of {N:.1e} gates ({N / a.fG:.3g} s): "
              f"in-gate p >= {k_in / N:.2e}, out-of-gate p >= {k_out / N:.2e}")
    rows = []
    plan = [("normal", 0, a.normal_sessions), ("cw", a.m, a.attack_sessions), ("dba", 0, a.attack_sessions)]
    if a.sweep_sessions > 0:
        plan += [("cw_sweep", m, a.sweep_sessions) for m in np.logspace(-2.5, 1.5, 13)]
    for scen, m, ns in plan:
        for s in range(ns):
            r = run_session(N, a, "cw" if scen == "cw_sweep" else scen, m, rng)
            thr_in, thr_out, eq_est = paper_thresholds(r["n_in"] / N * a.fG, a, a.pconf)
            r.update(scenario=scen, m=m, session=s, thr_paper_in=thr_in, thr_paper_out=thr_out, eQCh_est=eq_est)
            rows.append(r)
    df = pd.DataFrame(rows)
    df["p_in"], df["p_out"] = df.c_in / df.gates, df.c_out / df.gates
    df["qber"] = df.errors / df.sifted.where(df.sifted > 0)
    df["alarm_poisson"] = (df.c_in >= k_in) | (df.c_out >= k_out)
    df["alarm_paper"] = (df.p_in >= df.thr_paper_in) | (df.p_out >= df.thr_paper_out)
    df.to_csv(os.path.join(a.outdir, "sessions.csv"), index=False)
    main_df = df[df.scenario != "cw_sweep"]
    summ = main_df.groupby("scenario", sort=False).agg(
        sessions=("session", "size"), errors=("errors", "sum"), sifted=("sifted", "sum"),
        p_in=("p_in", "mean"), p_out=("p_out", "mean"),
        alarm_poisson=("alarm_poisson", "mean"), alarm_paper=("alarm_paper", "mean"),
        thr_paper_in=("thr_paper_in", "median"), thr_paper_out=("thr_paper_out", "median"))
    summ.insert(1, "qber", summ.errors / summ.sifted)
    summ = summ.drop(columns=["errors", "sifted"])
    summ["thr_poisson_in"], summ["thr_poisson_out"] = k_in / N, k_out / N
    summ.to_csv(os.path.join(a.outdir, "summary.csv"))
    if verbose:
        with pd.option_context("display.float_format", "{:.3g}".format, "display.width", 200):
            print(summ.to_string())
    if make_figs:
        draw_figures(a, df, main_df, k_in / N, k_out / N, rng)
    return df, summ, (k_in / N, k_out / N)


def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def draw_figures(a, df, main_df, thr_in, thr_out, rng):
    style()
    N = a.gates
    names = {"normal": "Normal", "cw": f"Strong light\n(m = {a.m:g})", "dba": "Blinding +\nfake states"}
    order = ["normal", "cw", "dba"]
    floor = 0.3 / N
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax, col, thr, pcol, title in [(axes[0], "p_in", thr_in, "thr_paper_in", "In-gate coincidences"),
                                      (axes[1], "p_out", thr_out, "thr_paper_out", "Out-of-gate coincidences")]:
        for i, sc in enumerate(order):
            v = main_df.loc[main_df.scenario == sc, col].to_numpy()
            x = i + rng.uniform(-0.12, 0.12, v.size)
            pos, zero = v > 0, v == 0
            ax.scatter(x[pos], v[pos], s=10, color="#555555" if sc == "normal" else "#1f5fbf", alpha=0.6, lw=0)
            if zero.any():
                ax.scatter(x[zero], np.full(zero.sum(), floor), s=12, facecolors="none", edgecolors="#555555", lw=0.8)
        ax.axhline(thr, color="#c0392b", ls="--", lw=1, label="threshold (Poisson)")
        pthr = main_df.loc[main_df.scenario == "normal", pcol].median()
        ax.axhline(pthr, color="#7b3fa0", ls=":", lw=1.2, label="threshold (paper, normal)")
        ax.set_yscale("log"); ax.set_ylim(floor / 2, 3)
        ax.set_xticks(range(3), [names[s] for s in order]); ax.set_xlim(-0.5, 2.5)
        ax.set_title(title, loc="left"); ax.set_ylabel("Coincidence probability per gate")
    axes[0].legend(loc="upper right", bbox_to_anchor=(1.0, 0.62))
    fig.suptitle(f"fG = {a.fG:.3g} Hz, out-of-gate window = {t_out_of(a):.3g} s, {N:.0e} gates per session, "
                 f"preset: {a.preset}; open circles = 0", fontsize=7, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.outdir, "fig1_coincidences.png"), dpi=300)
    plt.close(fig)
    sw = df[df.scenario == "cw_sweep"]
    if len(sw):
        g = sw.groupby("m")[["alarm_poisson", "alarm_paper"]].mean()
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        ax.plot(g.index, g.alarm_poisson, "o-", color="#1f5fbf", ms=4, lw=1.2, label="Poisson threshold")
        ax.plot(g.index, g.alarm_paper, "s--", color="#7b3fa0", ms=4, lw=1.2, label="Paper threshold")
        ax.set_xscale("log"); ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("Injected photons per gate at Bob, m"); ax.set_ylabel("Share of sessions flagged")
        ax.set_title("Detection of strong light vs its level", loc="left")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(a.outdir, "fig2_detection_vs_m.png"), dpi=300)
        plt.close(fig)


def sensitivity(a):
    configs = [("ideal", {})] + [(k, {k: v}) for k, v in TYPICAL.items()] + [("all typical", dict(TYPICAL))]
    rows = []
    for name, over in configs:
        b = argparse.Namespace(**vars(a))
        for k, v in IDEAL.items():
            setattr(b, k, v)
        for k, v in over.items():
            setattr(b, k, v)
        b.sweep_sessions = 0
        b.outdir = os.path.join(a.outdir, "sens_" + name.replace(" ", "_"))
        print(f"\n--- {name} ---")
        df, summ, (ti, to) = simulate(b, make_figs=False, verbose=False)
        s = summ
        rows.append(dict(config=name, normal_p_in=s.loc["normal", "p_in"], normal_p_out=s.loc["normal", "p_out"],
                         normal_qber=s.loc["normal", "qber"], thr_poisson_in=ti, thr_poisson_out=to,
                         thr_paper_in=s.loc["normal", "thr_paper_in"], thr_paper_out=s.loc["normal", "thr_paper_out"],
                         false_alarm_poisson=s.loc["normal", "alarm_poisson"], false_alarm_paper=s.loc["normal", "alarm_paper"],
                         detect_cw_poisson=s.loc["cw", "alarm_poisson"], detect_dba_poisson=s.loc["dba", "alarm_poisson"],
                         detect_cw_paper=s.loc["cw", "alarm_paper"], detect_dba_paper=s.loc["dba", "alarm_paper"],
                         dba_qber=s.loc["dba", "qber"]))
        print({k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in rows[-1].items()})
    sens = pd.DataFrame(rows)
    sens.to_csv(os.path.join(a.outdir, "sensitivity.csv"), index=False)
    plot_sensitivity(sens, a.outdir)
    return sens


def plot_sensitivity(sens, outdir):
    from matplotlib.ticker import NullFormatter
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    y = np.arange(len(sens))[::-1]
    for ax, col, thr, title in [(axes[0], "normal_p_in", "thr_poisson_in", "In-gate, normal operation"),
                                (axes[1], "normal_p_out", "thr_poisson_out", "Out-of-gate, normal operation")]:
        vals = sens[col].clip(lower=1e-9)
        ax.scatter(vals, y, color="#555555", s=18, zorder=3, label="measured (mean of sessions)")
        ax.scatter(sens[thr], y, marker="|", color="#c0392b", s=120, lw=1.5, zorder=3, label="Poisson threshold")
        ax.set_xscale("log"); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title, loc="left"); ax.set_xlabel("Coincidence probability per gate")
        ax.set_ylim(-0.7, len(sens) - 0.3)
    axes[0].set_yticks(y, sens.config)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.55, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(outdir, "fig3_sensitivity.png"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Version 3: time-tag export. Same physics as run_chunk, but every click gets a
# time in picoseconds and a detector channel, as a time-tagger records it.
# ---------------------------------------------------------------------------
CH_NAMES = {1: "H", 2: "V", 3: "D", 4: "A", 5: "SYNC"}   # basis 0 = channels 1,2; basis 1 = channels 3,4


def _dead_filter(t, tau):
    """Drop clicks that fall inside the dead time of the previous kept click (one channel)."""
    t = np.sort(t)
    if tau <= 0 or t.size < 2 or not (np.diff(t) < tau).any():
        return t
    keep = np.ones(t.size, bool)
    last = t[0]
    for i in range(1, t.size):
        if t[i] - last < tau:
            keep[i] = False
        else:
            last = t[i]
    return t[keep]


def make_tags(a, scen, N, rng):
    """Simulate N gates in continuous time. Returns (time_ps, channel, gates DataFrame)."""
    T, tG = 1 / a.fG, a.tG
    leak = 10 ** (-a.ext_db / 10) if a.ext_db else 0.0
    jit = (lambda n: rng.normal(0, a.jitter, n)) if a.jitter > 0 else (lambda n: 0.0)
    ab, ak, bb = rng.integers(0, 2, N), rng.integers(0, 2, N), rng.integers(0, 2, N)
    match = ab == bb
    start = np.arange(N) * T + a.delay            # gate k opens here at the detectors
    centre = start + tG / 2
    s0 = np.where(bb == 0, 1, 3); s1 = s0 + 1     # detectors of the basis the switch selected
    o0 = np.where(bb == 0, 3, 1); o1 = o0 + 1     # detectors of the other basis
    ts, cs = [], []

    def put(mask, ch, t=None):
        tt = centre[mask] if t is None else t
        ts.append(tt + jit(tt.size)); cs.append(ch[mask])

    blinded = scen == "dba"
    eve_basis = np.full(N, -1, np.int8)
    eve_bit = np.full(N, -1, np.int8)
    if blinded:
        # Optional attack variants (version 4, used by the operator console's game).
        # They are this project's own illustrative models, not from the paper:
        #   qrng_predictable  Eve knows Bob's basis in advance (a weak, predictable RNG)
        #   blind_polarized   each blinding pulse is polarized to one detector; it
        #                     reaches only that detector if Eve guessed Bob's basis,
        #                     otherwise it splits over both detectors of the pair
        #   f_req             pulse rate needed to keep the detectors blinded; below it
        #                     the detectors wake up for a share 1 - fBPR/f_req of the gates
        predictable = getattr(a, "qrng_predictable", False)
        polarized = getattr(a, "blind_polarized", False)
        f_req = getattr(a, "f_req", None) or a.fBPR
        eb = bb.copy() if predictable else rng.integers(0, 2, N)
        ebit = np.where(eb == ab, ak, rng.integers(0, 2, N))
        eve_basis, eve_bit = eb.astype(np.int8), ebit.astype(np.int8)
        hit = eb == bb
        put(hit & (ebit == 0), s0); put(hit & (ebit == 1), s1)       # fake states: one click
        awake = rng.random(N) < max(0.0, 1 - a.fBPR / f_req)
        put(awake & ~hit, s0); put(awake & ~hit, s1)                   # awake: a wrong-basis fake state
        u = max(0.0, 1 - a.fBPR / f_req)                               # splits and fires both detectors
        for ch in (1, 2, 3, 4):                                        # dark counts while awake
            nd = rng.poisson(a.fDCR * N * T * u)
            ts.append(rng.random(nd) * N * T); cs.append(np.full(nd, ch))
        npul = rng.poisson(a.fBPR * N * T)                             # blinding pulses, outside gates
        if polarized:                                                  # a careful Eve: never two pulses
            kk = rng.choice(N, min(npul, N), replace=False)            # in the same gate period
            npul = kk.size
        else:
            kk = rng.integers(0, N, npul)
        tp = start[kk] + tG + rng.random(npul) * (T - tG)
        if polarized:
            guess = bb[kk] if predictable else rng.integers(0, 2, npul)
            right = guess == bb[kk]
            one = np.where(rng.integers(0, 2, npul) == 0, s0[kk], s1[kk])
            ts.append(tp[right] + jit(right.sum())); cs.append(one[right])     # one detector only
            for ch in (s0, s1):                                                # wrong guess: both
                ts.append(tp[~right] + jit((~right).sum())); cs.append(ch[kk][~right])
        else:
            for ch in (s0, s1):                                        # each pulse fires both detectors
                ts.append(tp + jit(npul)); cs.append(ch[kk])
    else:
        k = rng.poisson(a.n_mean * a.eQCh, N)
        k_o = rng.binomial(k, leak); k_s = k - k_o
        ncorr, nhalf = rng.binomial(k_s, 1 - a.e_opt), rng.binomial(k_s, 0.5)
        nA = np.where(match, np.where(ak == 0, ncorr, k_s - ncorr), nhalf)
        S0, S1 = rng.binomial(nA, a.eB) > 0, rng.binomial(k_s - nA, a.eB) > 0
        no = rng.binomial(k_o, 0.5)
        O0, O1 = rng.binomial(no, a.eB) > 0, rng.binomial(k_o - no, a.eB) > 0
        if scen == "cw":
            ps = 1 - math.exp(-a.eB * a.m * (1 - leak) / 2)
            po = 1 - math.exp(-a.eB * a.m * leak / 2)
            S0 |= rng.random(N) < ps; S1 |= rng.random(N) < ps
            O0 |= rng.random(N) < po; O1 |= rng.random(N) < po
        put(S0, s0); put(S1, s1); put(O0, o0); put(O1, o1)
        for ch in (1, 2, 3, 4):                                        # dark counts, free running
            nd = rng.poisson(a.fDCR * N * T)
            ts.append(rng.random(nd) * N * T); cs.append(np.full(nd, ch))
    t, c = np.concatenate(ts), np.concatenate(cs)
    if not blinded and a.p_xt > 0:                                     # crosstalk to the pair partner
        x = rng.random(t.size) < a.p_xt
        partner = c[x] + np.where(c[x] % 2 == 1, 1, -1)
        t, c = np.concatenate([t, t[x] + jit(x.sum())]), np.concatenate([c, partner])
    out_t, out_c = [], []
    for ch in (1, 2, 3, 4):
        tc = _dead_filter(t[c == ch], a.tau_d)
        if not blinded and a.p_ap > 0:                                 # afterpulses after the dead time
            y = rng.random(tc.size) < a.p_ap
            tc = _dead_filter(np.concatenate([tc, tc[y] + a.tau_d + rng.exponential(a.ap_delay, y.sum())]),
                              a.tau_d)
        out_t.append(tc); out_c.append(np.full(tc.size, ch))
    if a.tag_sync:                                                     # laser trigger, no delay
        out_t.append(np.arange(N) * T); out_c.append(np.full(N, 5))
    t, c = np.concatenate(out_t), np.concatenate(out_c)
    t_ps = np.rint(t * 1e12).astype(np.int64)
    keep = t_ps >= 0
    order = np.argsort(t_ps[keep], kind="stable")
    gates = pd.DataFrame({"gate": np.arange(N), "bob_basis": bb.astype(np.int8),
                          "alice_basis": ab.astype(np.int8), "alice_bit": ak.astype(np.int8),
                          "eve_basis": eve_basis, "eve_bit": eve_bit})   # -1 = Eve did not measure
    return t_ps[keep][order], c[keep][order].astype(np.int8), gates


def export_tags(a):
    import json
    rng = np.random.default_rng(a.seed)
    for scen in [s.strip() for s in a.tags.split(",") if s.strip()]:
        if scen not in ("normal", "cw", "dba"):
            raise SystemExit(f"unknown scenario {scen!r}; use normal, cw, dba")
        N = a.tag_gates
        t_ps, ch, gates = make_tags(a, scen, N, rng)
        d = os.path.join(a.outdir, f"tags_{scen}")
        os.makedirs(d, exist_ok=True)
        pd.DataFrame({"time_ps": t_ps, "channel": ch}).to_csv(os.path.join(d, "tags.csv"), index=False)
        if N <= 2_000_000:
            gates.to_csv(os.path.join(d, "gates.csv"), index=False)
        else:
            np.savez_compressed(os.path.join(d, "gates.npz"), **{k: gates[k].to_numpy() for k in gates})
        meta = {
            "format": "bb84-tags v1", "time_unit": "ps", "scenario": scen, "gates": N,
            "fG_hz": a.fG, "tG_ps": a.tG * 1e12, "t_out_ps": t_out_of(a) * 1e12,
            "channels": {str(k): v for k, v in CH_NAMES.items() if k <= 4 or a.tag_sync},
            "pairs": {"0": [1, 2], "1": [3, 4]},
            "sync_channel": 5 if a.tag_sync else None,
            "gate0_start_ps": None,           # unknown in the lab: the analysis finds it
            "true_delay_ps_simulation_only": a.delay * 1e12,
            "system": {"n_mean": a.n_mean, "eB": a.eB, "fDCR_cps": a.fDCR,
                       "sigma_dcr_cps": a.sigma_dcr, "sigma_qintot_cps": a.sigma_qintot},
            "simulation": {"preset": a.preset, "eQCh": a.eQCh, "e_opt": a.e_opt, "m": a.m, "fBPR_hz": a.fBPR,
                           "p_xt": a.p_xt, "ext_db": a.ext_db, "p_ap": a.p_ap, "tau_d_s": a.tau_d,
                           "jitter_s": a.jitter, "ap_delay_s": a.ap_delay, "seed": a.seed},
        }
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"{scen}: {N:.2e} gates ({N / a.fG:.3g} s), {t_ps.size} tags -> {d}")


def main(argv=None):
    a = get_args(argv)
    if a.tags:
        return export_tags(a)
    if a.sensitivity:
        return sensitivity(a)
    return simulate(a)


if __name__ == "__main__":
    main()
