"""
Rows of two tables of the paper, computed with the same functions as the other
scripts:

  tab:spins  (Sect. 5)  part of the published mass range of each source that is
                        valid at the spin measured from X-ray reflection
                        (Reynolds 2021), fiducial disc parameters;
  tab:srcpar (App. B)   largest valid prograde spin and largest precession
                        radius of the sources for different (h_ISCO, alpha, q).

The row '1ES 1927+654 (both)' is the joint solution: spins and masses for which
the two frequencies of the drifting QPO are both valid, and the radius at the
lower one. The script also prints, for each source, the lowest valid spin and
the radius rbar(a = 0.998, P_low), which limits the size of the flow for any
disc parameters.

Usage: python pif_tables_disc.py     (a few minutes; no file is written)
"""

import numpy as np

import pif_constraints as pc
from catalog import CATALOG
from pif_Na import g_max, radial_nodes
from pif_core import N_RAD, PIFGeometric, Q_SOUND, pif_geometric
from pif_hr_alpha import rescaling
from pif_mass_freq_map import (R_IN_MARGIN, R_OUT_GRID, VALID, SpinCurves,
                               classify_on_P)
from setup import r_isco

R_MAX = 1e3              # last r_out; the grid of the other scripts ends at 200
N_P = 400                # values of P per source
SRC = {s['idx']: s for s in CATALOG}

# idx: (lowest, highest) spin from reflection; lower limits end at a = 0.998
REFLECTION = {2: (0.92, 0.998), 3: (0.84, 0.97), 12: (0.94, 0.998),
              13: (0.94, 0.998), 14: (0.97, 0.998), 15: (0.89, 0.97),
              17: (0.90, 0.998)}
GRID = [(h, al) for h in (0.03, 0.1, 0.3) for al in (1e-3, 1e-2, 1e-1)]
CASES = [('fiducial', Q_SOUND, [(0.1, 0.01)]), ('grid, q=3/2', Q_SOUND, GRID),
         ('q=1/2', 0.5, [(0.1, 0.01)]), ('q=1/2, h=0.2', 0.5, [(0.2, 0.01)])]


def curves_q(spins, q):
    """As pif_mass_freq_map.build_spin_curves, for any q and up to R_MAX."""
    step = R_OUT_GRID[-1] / R_OUT_GRID[-2]
    n = int(np.ceil(np.log(R_MAX / R_OUT_GRID[-1]) / np.log(step) - 1e-9))
    far = R_OUT_GRID[-1] * step ** np.arange(1, n + 1)
    out = {}
    for a in spins:
        first = R_IN_MARGIN * r_isco(a)
        near = np.r_[first, R_OUT_GRID[R_OUT_GRID > first]]
        parts = [pif_geometric(a, near, q=q, n_rad=N_RAD),
                 pif_geometric(a, far, q=q, n_rad=radial_nodes(far[-1]))]
        geo = PIFGeometric(*(np.concatenate([getattr(p, k) for p in parts])
                             for k in ('g', 'tau_w', 'tau_a')),
                           parts[0].HR_ref, parts[0].alpha_ref)
        out[float(a)] = SpinCurves(np.r_[near, far], geo)
    return out


def extent(curves, s, combos):
    """Largest valid spin, lowest valid spin and largest valid radius of the
    source s for each (h, alpha) of combos."""
    P = np.geomspace(*(m * s['nu_rest'] for m in s['mass_range']), N_P)
    res = []
    for h, al in combos:
        a_val, r_val = [], []
        for a, c in curves.items():
            ok = classify_on_P(c, P, *rescaling(h, al)) == VALID
            if ok.any():
                a_val.append(a)
                r_val.append(np.nanmax(pc.r_bar(c, P[ok])))
        res.append((max(a_val), min(a_val), max(r_val)))
    return np.array(res)


def joint(curves, s1, s2, combos, n_m=1000):
    """Largest spin, lowest spin, largest radius (at the lower frequency) and
    largest mass for which both QPOs of a source are valid with the same mass
    and spin; one row per (h, alpha), NaN if there is no joint solution."""
    M = np.geomspace(*s1['mass_range'], n_m)
    nu_lo = min(s1['nu_rest'], s2['nu_rest'])
    res = []
    for h, al in combos:
        a_val, r_val, m_val = [], [], []
        for a, c in curves.items():
            k = rescaling(h, al)
            ok = ((classify_on_P(c, M * s1['nu_rest'], *k) == VALID)
                  & (classify_on_P(c, M * s2['nu_rest'], *k) == VALID))
            if ok.any():
                a_val.append(a)
                r_val.append(np.nanmax(pc.r_bar(c, M[ok] * nu_lo)))
                m_val.append(M[ok].max())
        res.append((max(a_val), min(a_val), max(r_val), max(m_val))
                   if a_val else (np.nan,) * 4)
    return np.array(res)


def fmt_a(a):
    return '0.998' if np.isclose(a, pc.A_THORNE) else f'{a:.2f}'


def fmt_r(r):
    return f'{r:.1f}' if r < 9.95 else f'{r:.0f}'


def span(x, fmt):
    lo, hi = fmt(np.nanmin(x)), fmt(np.nanmax(x))
    return lo if lo == hi else f'{lo}--{hi}'


def table_spins(spins):
    print('\n% tab:spins, masses in 1e6 Msun: published & valid')
    for idx, (lo, hi) in REFLECTION.items():
        s = SRC[idx]
        a = np.unique(np.r_[lo, spins[(spins > lo) & (spins < hi)], hi])
        c = curves_q(a, Q_SOUND)
        m_lo = min(pc.window(x)[2] for x in c.values()) / s['nu_rest']
        m_hi = max(g_max(x) for x in a) / s['nu_rest']
        p_lo, p_hi = s['mass_range']
        print(f"{s['name']:20s} & {lo:g}--{hi:g} & {p_lo/1e6:.3g}--{p_hi/1e6:.3g}"
              f" & {max(m_lo, p_lo)/1e6:.3g}--{min(m_hi, p_hi)/1e6:.3g} \\\\")


def table_sources(spins):
    curves = {q: curves_q(spins[spins != 0], q) for q in (Q_SOUND, 0.5)}
    print('\n% tab:srcpar, a_max and r_max for:', ' | '.join(c[0] for c in CASES))
    extra = []
    for s in CATALOG:
        res = [extent(curves[q], s, comb) for _, q, comb in CASES]
        extra.append((s, res))
        if res[0][0, 0] > 0.997:               # 0.998 already in the fiducial case
            print(f"% {s['name']:18s} a_max = {[span(r[:, 0], fmt_a) for r in res]}")
            continue
        print(f"{s['name']:20s} & "
              + ' & '.join(span(r[:, 0], fmt_a) for r in res) + ' & '
              + ' & '.join(span(r[:, 2], fmt_r) for r in res) + r' \\')
    res = [joint(curves[q], SRC[10], SRC[11], comb) for _, q, comb in CASES]
    print(f"{'1ES 1927+654 (both)':20s} & "
          + ' & '.join(span(r[:, 0], fmt_a) for r in res) + ' & '
          + ' & '.join(span(r[:, 2], fmt_r) for r in res) + r' \\')
    print('%   no joint solution for (h, alpha) =',
          [c for (_, _, comb), r in zip(CASES, res)
           for c, x in zip(comb, r) if np.isnan(x[0])])
    print('%   joint: lowest spin', ' | '.join(span(r[:, 1], fmt_a) for r in res),
          ' largest mass [1e6 Msun]',
          ' | '.join(span(r[:, 3] / 1e6, fmt_r) for r in res))
    print('\n% lowest valid spin in the same cases (nine values for the grid),'
          ' and rbar(0.998, P_low)')
    c = curves[Q_SOUND][float(pc.A_THORNE)]
    for s, res in extra:
        r = float(pc.r_bar(c, s['mass_range'][0] * s['nu_rest']))
        print(f"{s['name']:20s}", ' | '.join(' '.join(f'{x:.2f}' for x in q[:, 1])
                                            for q in res), f'| {r:.1f}')


if __name__ == '__main__':
    grid = np.array([a for a in pc.SPINS if -1 <= a < 1])   # a = 1: never valid
    table_spins(grid)
    table_sources(grid)