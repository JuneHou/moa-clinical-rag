#!/usr/bin/env python3
"""ROC curves for the threshold sweep (camera-ready, R3-W1c / R4-W1a).

Each system's full trade-off curve on the two mortality cells, with its default
cutoff-0.5 operating point marked. The shaded band is the high-sensitivity region
(Sens >= 50%) where mortality screening actually operates and where the partial
AUROC is measured.

Encoding matches the existing slope figures (same palette, Agg backend).
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, '.')
from threshold_sweep import (SYSTEMS, load_cell, metrics_at, roc_points,  # noqa: E402
                             auc_mw, partial_auc)

REPO_ROOT = Path(os.environ.get("MOA_ROOT") or next(
    q for q in Path(__file__).resolve().parents if (q / "config").is_dir()))
OUT = REPO_ROOT / 'figures' / 'fig_roc_threshold_sweep.png'
OUT.parent.mkdir(parents=True, exist_ok=True)
CELLS = [('mortality', 'mimic4', 'MIMIC-IV mortality'),
         ('mortality', 'mimic3', 'MIMIC-III mortality')]
COL = {'oss CoT': '#4c72b0', 'qwen CoT': '#dd8452', "A'": '#55a868', "D'": '#c44e52'}
MIN_SENS = 0.5

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))

for ax, (task, ds, title) in zip(axes, CELLS):
    ax.axhspan(MIN_SENS * 100, 100, color='0.92', zorder=0)
    ax.plot([0, 100], [0, 100], ls=':', c='0.6', lw=1, zorder=1)

    for label, tmpl in SYSTEMS.items():
        y, p, _, _ = load_cell(tmpl, task, ds)
        fpr, tpr = roc_points(y, p)
        a, pa = auc_mw(y, p), partial_auc(y, p)
        lw = 2.4 if label == "D'" else 1.6
        ax.plot(fpr * 100, tpr * 100, c=COL[label], lw=lw, zorder=3,
                label=f'{label}  AUC {a:.3f} / pAUC {pa:.3f}')
        m = metrics_at(y, p, 0.5)                       # default operating point
        ax.plot(100 - m['spec'], m['sens'], 'o', c=COL[label], ms=8,
                mec='white', mew=1.4, zorder=4)

    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel('False-alarm rate on survivors (100 − Specificity)')
    ax.set_ylabel('Deaths caught (Sensitivity)')
    ax.set_title(title, fontsize=11)
    ax.legend(loc='lower right', fontsize=7.5, framealpha=0.9)
    ax.grid(alpha=0.25, lw=0.5)

fig.tight_layout(rect=[0, 0.07, 1, 1])
fig.text(0.5, 0.025, 'Filled dots = each system at its default cutoff of 0.5;  '
         'shaded band = high-sensitivity region (Sens ≥ 50%)',
         ha='center', fontsize=9)
fig.savefig(OUT, dpi=200)
print('wrote', OUT)
