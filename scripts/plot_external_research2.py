"""Plot verified campaign means without pooling different protocols."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/pra_counterrotating_multipoles/external_v13_v19/analysis'


def rows(name):
    with (OUT / name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main():
    v5 = {r['group']: r for r in rows('V5_transfer_metrics.csv')}
    v19 = {(r['group'], r['branch'], r['model']): r for r in rows('V19_metrics_recomputed.csv')}
    v18 = {(r['dataset'], r['model']): r for r in rows('V18_metrics_recomputed.csv')}
    panels = [
        ('Transfer to frozen V5 (1000 RF)', [
            (label, float(v5[key]['V10_MAE_pp']), float(v5[key]['V19_MAE_pp']))
            for key, label in [('all', 'All 102 conditions'), ('main_g0p5_g1', 'Main grid (88)'),
                               ('strong_g2.0', 'Strong field (8)'), ('phase_control', 'Phase checks (6)')]]),
        ('Collaborator campaigns (separate protocols)', [
            ('Historical holdout (130), 1000 RF', float(v19['historical_holdout', 'all', 'V10']['MAE_pp']), float(v19['historical_holdout', 'all', 'V19']['MAE_pp'])),
            ('New central (12), 5000 RF', float(v18['new_fields_5000', 'V10']['MAE_pp']), float(v18['new_fields_5000', 'best']['MAE_pp'])),
            ('New noncentral (16), 5000 RF', float(v19['new_16', 'all', 'V10']['MAE_pp']), float(v19['new_16', 'all', 'V19']['MAE_pp'])),
            ('Archived FEM (6), 1000 RF', float(v19['v10_holdout', 'FEM', 'V10']['MAE_pp']), float(v19['v10_holdout', 'FEM', 'V19']['MAE_pp']))])]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={'width_ratios': [1, 1.4]})
    for ax, (title, data) in zip(axes, panels):
        y = np.arange(len(data))
        for offset, col, color, label in [(-.17, 1, '#687a8f', 'Baseline (V10)'), (.17, 2, '#007f78', 'Refined (V18/V19)')]:
            v = [d[col] for d in data]
            ax.barh(y + offset, v, height=.30, color=color, label=label)
            for yy, value in zip(y + offset, v):
                ax.text(value + .05, yy, f'{value:.3f}', va='center', fontsize=9)
        ax.set_yticks(y, [d[0] for d in data], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('Mean absolute retention-fraction error (percentage points)')
        ax.set_title(title, fontsize=11, loc='left')
        ax.set_xlim(0, max(d[1] for d in data) * 1.21)
        ax.spines[['top', 'right']].set_visible(False)
        ax.xaxis.grid(alpha=.18)
        ax.set_axisbelow(True)
    axes[0].legend(loc='lower right', fontsize=8, frameon=False)
    fig.suptitle('Micromotion refinement improves some regimes; new-field benefit is not uniform', fontsize=12)
    fig.text(.02, .015, 'Equal weight per condition; no pooled estimate or population confidence interval. V5 transfer is retrospective. FEM spectra are symmetry projected.', fontsize=8)
    fig.tight_layout(rect=(0, .055, 1, .95), w_pad=3)
    for suffix in ('png', 'svg', 'pdf'):
        fig.savefig(OUT / ('model_comparison.' + suffix), dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
