#!/usr/bin/env python3
"""Batch plot original FTIR CSV spectra without spectral preprocessing."""
from pathlib import Path
import argparse
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / '2_spec_stage1_reproduction' / 'sources' / 'ftir_prior' / 'data'
DEFAULT_OUTPUT = ROOT / 'ftir_vis'


def plot_spectrum(csv_path: Path, output_dir: Path) -> None:
    # No interpolation, smoothing, normalization, or baseline correction.
    df = pd.read_csv(csv_path, header=None, usecols=[0, 1])
    df = df.apply(pd.to_numeric, errors='coerce').dropna()
    df = df[np.isfinite(df[0]) & np.isfinite(df[1])]
    if len(df) < 2:
        raise ValueError('Fewer than two valid spectral points')
    df = df.sort_values(0, kind='stable')
    x = df[0].to_numpy()
    y = df[1].to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    try:
        ax.plot(x, y, color='#245780', linewidth=1.25)
        ax.set_xlim(x.max(), x.min())
        ax.set_xlabel(r'Wavenumber (cm$^{-1}$)', fontsize=12)
        ax.set_ylabel('Absorbance (a.u.)', fontsize=12)
        ax.set_title(f'FTIR spectrum: {csv_path.stem}', fontsize=13, pad=10)
        ax.tick_params(axis='both', labelsize=10, direction='out', width=0.9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.tight_layout()
        fig.savefig(output_dir / f'{csv_path.stem}.png', dpi=600, facecolor='white')
    finally:
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT, help='Directory containing original spectrum CSVs')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='Directory for PNG plots')
    args = parser.parse_args()
    input_dir = args.input.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    if not input_dir.is_dir():
        parser.error(f'Input directory not found: {input_dir}')
    csv_files = sorted((p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == '.csv'), key=lambda p: (0, int(p.stem), p.name) if p.stem.isdigit() else (1, 0, p.name.lower()))
    if not csv_files:
        parser.error(f'No CSV files found in {input_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f'Input : {input_dir}\nOutput: {output_dir}\nSpectra: {len(csv_files)}\nDPI: 600')
    failures = []
    for path in tqdm(csv_files, desc='Plotting FTIR', unit='spectrum'):
        try:
            plot_spectrum(path, output_dir)
        except Exception as exc:
            failures.append((path.name, str(exc)))
            tqdm.write(f'[FAILED] {path.name}: {exc}', file=sys.stderr)
    print(f'Completed: {len(csv_files)-len(failures)}/{len(csv_files)}; failed: {len(failures)}')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
