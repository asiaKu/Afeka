#!/usr/bin/env python3
"""
test_design.py - sample-size design for the three detection tests (report Sec. 5.5)
===================================================================================
Each test is a one-sided binomial hypothesis test on N samples:

    healthy  (no attack):  X ~ Binomial(N, p_h)
    attacked            :  X ~ Binomial(N, p_a)     with p_a > p_h

Alarm if X >= k. For each test we find the SMALLEST N, and a threshold k, for which
both error probabilities are at most alpha:

    false alarm  P(X >= k | N, p_h) <= alpha
    miss         P(X <  k | N, p_a) <= alpha

alpha = beta = 1e-4  ->  >= 99.99% confidence, <= 0.01% false alarm.

The rates p_h (healthy) and p_a (under attack) are ASSUMPTIONS until measured on the
kit; replace them with calibrated values when available.

Run:  python test_design.py
Needs: scipy
"""
from scipy.stats import binom

ALPHA = 1e-4

# (name, p_h healthy rate, p_a under-attack rate)
TESTS = [
    ("T1 - loss, natural 1%",          0.01, 0.50),
    ("T1 - loss, natural 5%",          0.05, 0.50),
    ("T2 - QBER, natural 2%",          0.02, 0.25),
    ("T2 - QBER, natural 5%",          0.05, 0.25),
    ("T3 - coincidences, cw 1%",       0.01, 0.50),
    ("T3 - coincidences, cw 5%",       0.05, 0.50),
    ("T3 - coincidences, pulsed 1%",   0.01, 0.90),
    ("T3 - coincidences, pulsed 5%",   0.05, 0.90),
]


def design(p_h, p_a, alpha=ALPHA, nmax=5000):
    """Smallest (N, k) with false-alarm <= alpha and miss <= alpha. Returns (N, k, fa, miss)."""
    for N in range(1, nmax + 1):
        for k in range(1, N + 1):
            fa = binom.sf(k - 1, N, p_h)       # P(X >= k | healthy)
            miss = binom.cdf(k - 1, N, p_a)    # P(X <  k | attack)
            if fa <= alpha and miss <= alpha:
                return N, k, fa, miss
    raise ValueError(f"no design up to N={nmax} for p_h={p_h}, p_a={p_a}")


def main():
    print(f"alpha = beta = {ALPHA:g}\n")
    print(f"{'test':30} {'p_h':>5} {'p_a':>5} {'N':>5} {'k':>4} {'false_alarm':>13} {'miss':>13}")
    print("-" * 80)
    for name, p_h, p_a in TESTS:
        N, k, fa, miss = design(p_h, p_a)
        print(f"{name:30} {p_h:5.2f} {p_a:5.2f} {N:5d} {k:4d} {fa:13.2e} {miss:13.2e}")


if __name__ == "__main__":
    main()
