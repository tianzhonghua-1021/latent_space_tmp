#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""19h/19i: spectral recoverability vs property substitutability.
Run: python tmp_visual.py
Optional: --dark (reference-style dark background), --ci (show 95% CI).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(r'D:\TJU\Automatic experiment\meso_encoder\polybench2026')
H_PATH = ROOT / '4_latent_19h_outputs' / '4_latent_19h_overfitting_audit_and_ftir_landscape.json'
I_PATH = ROOT / '4_latent_19i_outputs' / '4_latent_19i_chain_recoverable_residual_audit.json'
WINDOWS = ['1120-1200', '1740-1800', '3200-3400']
DPI = 600


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--json19h', type=Path, default=H_PATH)
    p.add_argument('--json19i', type=Path, default=I_PATH)
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'tmp_visual.png')
    p.add_argument('--dark', action='store_true')
    p.add_argument('--ci', action='store_true', help='Draw fixed-OOF paired bootstrap 95%% CI in panel b.')
    a = p.parse_args()

    with a.json19h.open(encoding='utf-8-sig') as f:
        h = json.load(f)
    with a.json19i.open(encoding='utf-8-sig') as f:
        i = json.load(f)

    recovery = h['spectral_recovery']['Chain RBF']['window_R2']
    audit = i['protocols']['historical']['window_audit']
    rows = [audit[w.replace('-', '–')]['conditional_gain_change'] for w in WINDOWS]
    x1 = np.array([recovery[w] for w in WINDOWS], dtype=float)
    x2 = np.array([r['delta_r2'] for r in rows], dtype=float)
    ci = np.array([r['ci95'] for r in rows], dtype=float)
    if not all(np.isfinite(v).all() for v in (x1, x2, ci)):
        raise ValueError('Non-finite value in selected windows')
    if np.any(ci[:, 0] > x2) or np.any(ci[:, 1] < x2):
        raise ValueError('Point estimates outside supplied intervals')

    bg = '#2b2b2b' if a.dark else '#ffffff'
    fg = '#f3f3f3' if a.dark else '#242424'
    zero = '#a0a0a0' if a.dark else '#929292'
    blue = '#5289c5'
    orange = '#c57d57'
    teal = '#308e85'
    colors = [teal if lo > 0 else orange for lo, hi in ci]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'text.color': fg, 'axes.labelcolor': fg,
                         'xtick.color': fg, 'ytick.color': fg,
                         'axes.edgecolor': zero, 'axes.linewidth': .8,
                         'figure.facecolor': bg, 'axes.facecolor': bg,
                         'savefig.facecolor': bg, 'axes.unicode_minus': True})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.3), sharey=True)
    y = np.arange(len(WINDOWS))
    for ax in (ax1, ax2):
        ax.axvline(0, color=zero, lw=1.2, zorder=1)
        ax.set_ylim(len(y)-.5, -.5)
        ax.set_yticks(y, labels=[w.replace('-', '–') for w in WINDOWS])
        ax.tick_params(axis='y', length=0, pad=10)
        ax.tick_params(axis='x', length=3, width=.8)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.set_axisbelow(True)

    ax1.barh(y, x1, height=.30, color=blue, zorder=3)
    ax2.barh(y, x2, height=.30, color=colors, zorder=3)
    ax1.set_title('a | Spectral recoverability', loc='left', fontsize=13, fontweight='bold', pad=13)
    ax2.set_title('b | Property substitutability', loc='left', fontsize=13, fontweight='bold', pad=13)
    ax1.set_xlabel('Chain spectral recovery $R^2$')
    ax2.set_xlabel('Conditional gain change $\\Delta R^2$')
    ax1.set_ylabel('Wavenumber (cm$^{-1}$)')
    ax2.tick_params(axis='y', labelleft=False)
    ax1.set_xlim(-.10, .36)
    ax1.xaxis.set_major_locator(MultipleLocator(.1))
    if a.ci:
        ax2.errorbar(x2, y, xerr=np.vstack((x2-ci[:, 0], ci[:, 1]-x2)),
                     fmt='none', ecolor=fg, elinewidth=1, capsize=3, zorder=4)
        ax2.set_xlim(-.055, .132)
        ax2.xaxis.set_major_locator(MultipleLocator(.04))
    else:
        ax2.set_xlim(-.027, .078)
        ax2.xaxis.set_major_locator(MultipleLocator(.02))

    # Numbers beneath the bars, like the reference schematic; no sign on positive recovery R².
    for j, (v1, v2) in enumerate(zip(x1, x2)):
        ax1.text(v1/2, j+.24, f'{v1:.3f}', ha='center', va='center', fontsize=11)
        ax2.text(v2/2, j+.24, f'{v2:+.3f}', ha='center', va='center', fontsize=11)

    fig.subplots_adjust(left=.19, right=.97, top=.86, bottom=.24, wspace=.30)
    fig.text(.5, .055, '19h: historical split  |  19i: fresh split  |  Teal: paired 95% CI entirely above zero',
             ha='center', fontsize=8.5, color=fg)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=DPI, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)
    for w, v1, v2, bounds in zip(WINDOWS, x1, x2, ci):
        print(f'{w}: recovery R2={v1:.8f}, substitution delta R2={v2:+.8f}, CI95={bounds.tolist()}')
    print(f'Saved: {a.out.resolve()} ({DPI} dpi)')


if __name__ == '__main__':
    main()
