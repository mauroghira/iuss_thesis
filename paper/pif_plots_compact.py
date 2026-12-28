"""
Compact full-width figure (2 rows x 3 columns) with the timescales of the
single sources discussed in Sect. 3, in place of one two-panel figure each.

Columns: sources. Top row: spin scan at the reference mass, with one spin
legend for all the sources. Bottom row: mass scan at fixed spin, with the
masses of each source in its own panel.

The curves are read from the archive saved by pif_timescales.py, so nothing
is recomputed. Usage:

    python pif_plots_compact.py [output file]
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import (FixedLocator, FuncFormatter, LogLocator,
                               NullFormatter)

from setup import fix_spines
from pif_plots import (SECONDS_PER_YEAR, _plot_precession_markers,
                       load_analysis_data)

# names in catalog.py, in the order in which Sect. 3 discusses them
SOURCES = ['Mrk 766', 'J1257', 'J1231']
OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      'output_catalog', 'pif_timescales_3sources.pdf')

FIGSIZE = (7, 4.1)      # inches; 7 = full text width (2 columns)
X_LIM = (1, 200)        # R_g
# The curves span ~17 decades, but all the crossings with 1/nu_0 lie between
# 1e3 and 1e5 s: the axis is cut to the decades around them.
Y_LIM = (5, 1e11)       # s
PERIOD_LS = (0, (12, 5))


def _sci(value, digits=1):
    """LaTeX scientific notation, e.g. 3.1 \\times 10^{6}."""
    mantissa, exponent = f'{value:.{digits}e}'.split('e')
    return fr'{mantissa}\times10^{{{int(exponent)}}}'


def _even_decades(value, _position=None):
    """Tick label for every second decade (the ticks are at each decade)."""
    exponent = int(round(np.log10(value)))
    return fr'$\mathdefault{{10^{{{exponent}}}}}$' if exponent % 2 == 0 else ''


def _draw_panel(ax, matches, nu0, colors):
    for match, color in zip(matches, colors):
        # as in pif_plots: the first node (1.001 r_isco) is not drawn
        r_out = match['r_out'][1:]
        ax.plot(r_out, match['t_wave'][1:], color=color, lw=1, ls=':')
        ax.plot(r_out, match['t_align'][1:], color=color, lw=1, ls='--')
        _plot_precession_markers(ax, match, nu0, color)
    ax.axhline(1 / nu0, color='black', ls=PERIOD_LS, lw=0.6)
    fix_spines(ax)


def _mass_legend(ax, matches, colors):
    """Masses in units of a common power of ten, given in the legend title."""
    masses = np.array([match['parameter'] for match in matches])
    exponent = int(np.floor(np.log10(masses.max() * (1 + 1e-9))))
    handles = [Line2D([], [], color=color, lw=1.5, label=f'{m:.2f}')
               for m, color in zip(masses / 10.0**exponent, colors)]
    ax.legend(
        handles=handles, title=fr'$M\ [10^{{{exponent}}}\,M_\odot]$',
        loc='upper right', bbox_to_anchor=(0.975, 0.98), ncol=3,
        fontsize=7, title_fontsize=7,
        frameon=True, handlelength=0.8, handletextpad=0.3,
        columnspacing=0.7, labelspacing=0.15, borderaxespad=0.0,
        borderpad=0.25,
    )


def _add_year_axis(ax):
    ax.tick_params(axis='y', which='both', right=False)
    year_ax = ax.twinx()
    year_ax.set_yscale('log')
    year_ax.set_ylim(*(y / SECONDS_PER_YEAR for y in Y_LIM))
    year_ax.yaxis.set_major_locator(LogLocator(numticks=20))
    year_ax.yaxis.set_major_formatter(FuncFormatter(_even_decades))
    year_ax.yaxis.set_minor_formatter(NullFormatter())
    year_ax.tick_params(axis='y', which='both', labelright=True)
    fix_spines(year_ax)
    year_ax.set_ylabel('Time [yr]')


def plot_sources_compact(analyses, names=SOURCES, output=OUTPUT):
    by_name = {analysis['source']['name']: analysis for analysis in analyses}
    selected = [by_name[name] for name in names]

    # one spin legend is valid only if all the sources use the same spins
    spins = [match['parameter'] for match in selected[0]['panel1_matches']]
    for analysis in selected[1:]:
        other = [match['parameter'] for match in analysis['panel1_matches']]
        if len(other) != len(spins) or not np.allclose(other, spins):
            raise ValueError('The sources do not share the same spin values')
    colors_a = plt.cm.rainbow(np.linspace(0, 1, len(spins)))

    fig, axes = plt.subplots(2, len(selected), figsize=FIGSIZE,
                             sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.93, bottom=0.145, top=0.885,
                        wspace=0.04, hspace=0.05)
    axes[0, 0].set(xscale='log', yscale='log', xlim=X_LIM, ylim=Y_LIM)
    axes[0, 0].yaxis.set_major_locator(
        FixedLocator(10.0**np.arange(1, 12)))
    axes[0, 0].yaxis.set_major_formatter(FuncFormatter(_even_decades))
    axes[0, 0].yaxis.set_minor_formatter(NullFormatter())

    # same frame as the legends
    text = dict(ha='right', fontsize=7, zorder=6, bbox=dict(
        boxstyle='round,pad=0.2,rounding_size=0.2', facecolor='white',
        edgecolor='0.8', alpha=0.8, linewidth=1.0))
    for column, analysis in enumerate(selected):
        top, bottom = axes[:, column]
        nu0 = analysis['source']['nu_rest']

        _draw_panel(top, analysis['panel1_matches'], nu0, colors_a)
        top.set_title(fr"{analysis['source']['name']}  "
                      fr"($\nu_0={_sci(nu0, 2)}$ Hz)", fontsize=8, pad=4)
        top.text(0.965, 0.965, fr"$M={_sci(analysis['M_ref'])}\,M_\odot$",
                 transform=top.transAxes, va='top', **text)

        matches = analysis['panel2_matches']
        colors_m = plt.cm.plasma(np.linspace(0, 0.9, len(matches)))
        _draw_panel(bottom, matches, nu0, colors_m)
        _mass_legend(bottom, matches, colors_m)
        bottom.text(0.965, 0.04, fr"$a={analysis['a_fixed']:g}$",
                    transform=bottom.transAxes, va='bottom', **text)
        bottom.set_xlabel(r'$r_{\rm out}$ [$R_g$]', labelpad=1)

    for ax in axes[:, 0]:
        ax.set_ylabel('Time [s]')
    for ax in axes[:, -1]:
        _add_year_axis(ax)

    # spins: one legend for the three sources, above the panels
    spin_handles = [Line2D([], [], color=color, lw=1.5, label=f'$a={spin:g}$')
                    for spin, color in zip(spins, colors_a)]
    fig.legend(handles=spin_handles, loc='upper center', ncol=len(spin_handles),
               bbox_to_anchor=(0.5, 0.995), borderaxespad=0, frameon=True, fontsize=7.5,
               handlelength=1.1, handletextpad=0.4, columnspacing=1.0)

    # line styles and markers, below the panels
    marker = dict(color='black', marker='o', ms=4, ls='None')
    style_handles = [
        Line2D([], [], color='gray', lw=1, ls=':', label=r'$t_{\rm wave}$'),
        Line2D([], [], color='gray', lw=1, ls='--', label=r'$t_{\rm align}$'),
        Line2D([], [], color='black', lw=0.6, ls=PERIOD_LS,
               label=r'$1/\nu_0$'),
        Line2D([], [], **marker,
               label=r'$\bar r$ with $t_{\rm wave}<1/\nu_0<t_{\rm align}$'),
        Line2D([], [], **marker, markerfacecolor='none', markeredgewidth=0.7,
               label=r'$\bar r$, condition not satisfied'),
    ]
    fig.legend(handles=style_handles, loc='lower center', ncol=5,
               bbox_to_anchor=(0.5, 0.005), borderaxespad=0, frameon=True, fontsize=7.5,
               handlelength=2.6, columnspacing=1.8)

    fig.savefig(output, dpi=300)
    plt.close(fig)
    return output


if __name__ == '__main__':
    analyses, _, _ = load_analysis_data()
    target = sys.argv[1] if len(sys.argv) > 1 else OUTPUT
    print(f'Saved: {plot_sources_compact(analyses, output=target)}')
