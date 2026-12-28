"""Plot the confusion matrices of every results_<tag>.npy, and score the cross-database runs.

Usage:
    python Classifier/plot_confusion.py
    python Classifier/plot_confusion.py combine mitdb_2lead mitdb mitdb_ch1
    python Classifier/plot_confusion.py figures
"""

import argparse
import glob
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, roc_curve

from config import CLASSIFIER, SEED

RESULTS_DIR = Path(__file__).resolve().parent.parent / 'results'
TEST_SETS = ('mitdb', 'ltafdb')
NAVY = '#0A2A4E'
CORAL = '#F26A6A'


def load_scores(name, run=''):
    """A run is the ending of its files, e.g. 2lead"""
    if run:
        name = f'{name}_{run}'
    return np.load(RESULTS_DIR / f'scores_{name}.npz')


def threshold(run=''):
    """Best sensitivity + specificity on the 4 validation patients"""
    d = load_scores('inner_val', run)
    fpr, tpr, thresholds = roc_curve(d['label'], d['score'])
    return thresholds[np.argmax(tpr - fpr)]


def combine(out, *names):
    """Averages the two leads of mitdb"""
    files = []
    for name in names:
        d = load_scores(name)
        score_of = {}
        for record, start, score in zip(d['record'], d['start'], d['score']):
            score_of[(record, start)] = score
        files.append(score_of)

    d = load_scores(names[0])
    rows, scores = [], []
    for i, window in enumerate(zip(d['record'], d['start'])):
        if all(window in f for f in files):
            rows.append(i)
            scores.append(sum(f[window] for f in files) / len(files))

    np.savez(RESULTS_DIR / f'scores_{out}.npz', score=scores, label=d['label'][rows], patient=d['patient'][rows],
             record=d['record'][rows], start=d['start'][rows], end=d['end'][rows])
    print(f"scores_{out}: {len(rows)} windows")


def accuracy_range(correct, patients):
    """95% range of the accuracy if the patients are drawn again at random"""
    groups = [correct[patients == p] for p in np.unique(patients)]
    rng = np.random.default_rng(SEED)
    accuracies = []
    for _ in range(2000):
        drawn = rng.integers(0, len(groups), size=len(groups))
        accuracies.append(np.concatenate([groups[i] for i in drawn]).mean())
    return np.percentile(accuracies, [2.5, 97.5])


def metrics(name, run, t):
    """Results of a run on one test set at threshold t"""
    d = load_scores(name, run)
    y = d['label']
    y_pred = (d['score'] >= t).astype(int)
    low, high = accuracy_range(y_pred == y, d['patient'])
    return dict(
        accuracy    = accuracy_score(y, y_pred),
        low         = low,
        high        = high,
        sensitivity = recall_score(y, y_pred),
        specificity = recall_score(y, y_pred, pos_label=0),
        auc         = roc_auc_score(y, d['score']),
        baseline    = max(y.mean(), 1 - y.mean()),
    )


def plot_accuracy():
    """Accuracy at 0.5 and at the tuned threshold"""
    x = np.arange(len(TEST_SETS))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (t, color) in enumerate([(0.5, NAVY), (threshold(), CORAL)]):
        results = [metrics(name, '', t) for name in TEST_SETS]
        acc = np.array([r['accuracy'] for r in results])
        low = np.array([r['low'] for r in results])
        high = np.array([r['high'] for r in results])
        bars = ax.bar(x + 0.36 * i, acc, 0.36, color=color, yerr=[acc - low, high - acc], capsize=3,
                      label=f'threshold {t:.3f}')
        ax.bar_label(bars, fmt='%.3f', label_type='center', color='white')
    ax.hlines([r['baseline'] for r in results], x - 0.18, x + 0.54, colors='black', linestyles='--',
              label='majority-class baseline')
    ax.axhline(0.86, color='grey', linestyle=':', label='thesis 5-fold CV: about 86%')
    ax.set_xticks(x + 0.18, TEST_SETS)
    ax.set_ylabel('Accuracy')
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1))
    plt.savefig(RESULTS_DIR / 'fig_accuracy.png', dpi=200, bbox_inches='tight')


def plot_patients():
    """Accuracy of each ltafdb patient, from the least to the most AFIB"""
    d = load_scores('ltafdb')
    y, patients = d['label'], d['patient']
    correct = (d['score'] >= threshold()) == y
    order = sorted(np.unique(patients), key=lambda p: y[patients == p].mean())

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(order, [y[patients == p].mean() for p in order], color='#DDDDDD', label='AFIB share')
    ax.plot(order, [correct[patients == p].mean() for p in order], 'o', color=NAVY, label='accuracy')
    ax.tick_params(axis='x', rotation=90, labelsize=7)
    ax.legend(fontsize=8)
    plt.savefig(RESULTS_DIR / 'fig_ltafdb_patients.png', dpi=200, bbox_inches='tight')




def plot_synthetic(tuned):
    """Accuracy against the number of synthetic windows, hollow points are the second seed"""
    sizes = [0, 7500, 15073, 26743]
    one_lead = ['', 'synth7500', 'synth15073', 'synth26743']
    two_leads = ['2lead', 'synth7500_2lead', 'synth15073_2lead', 'synth26743_2lead']

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, name in zip(axes, TEST_SETS):
        ax.plot(sizes, [tuned.get((name, run), np.nan) for run in one_lead], 'o-', color=NAVY, label='one lead')
        ax.plot(sizes, [tuned.get((name, run), np.nan) for run in two_leads], 'o-', color=CORAL, label='two leads')
        ax.plot(0, tuned.get((name, 'seed1'), np.nan), 'o', color=NAVY, markerfacecolor='white')
        ax.plot(0, tuned.get((name, 'seed1_2lead'), np.nan), 'o', color=CORAL, markerfacecolor='white')
        ax.axhline(metrics(name, '', 0.5)['baseline'], color='black', linestyle='--', label='majority-class baseline')
        ax.set_xticks(sizes)
        ax.set_title(name)
        ax.set_xlabel('Synthetic AFIB windows added (hollow: second seed)')
    axes[0].set_ylabel('Accuracy at the tuned threshold')
    axes[0].legend(fontsize=8)
    plt.savefig(RESULTS_DIR / 'fig_synthetic.png', dpi=200, bbox_inches='tight')


def figures():
    """Prints the results of every run and draws the figures"""
    tuned = {}
    for f in sorted(RESULTS_DIR.glob('scores_inner_val*.npz')):
        run = f.stem.replace('scores_inner_val', '').strip('_')
        for name in ('inner_val', 'mitdb', 'ltafdb'):
            for t in (0.5, threshold(run)):
                r = metrics(name, run, t)
                print(name, run or 'real', round(t, 3), {k: round(float(v), 3) for k, v in r.items()})
            tuned[name, run] = r['accuracy']
    plot_accuracy()
    plot_patients()
    plot_synthetic(tuned)


def confusion_grid():
    results_dir = CLASSIFIER.results_dir
    files = sorted(glob.glob(os.path.join(results_dir, 'results_*.npy')))
    if not files:
        print(f"No results_*.npy found in {results_dir}")
        return

    runs = {Path(f).stem.replace('results_', ''):
            np.load(f, allow_pickle=True).tolist() for f in files}

    n_rows = len(runs)
    n_cols = max(len(results) for results in runs.values())
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.2 * n_cols, 4.2 * n_rows),
                             squeeze=False)

    for i, (tag, results) in enumerate(runs.items()):
        for j, r in enumerate(results):
            cm = np.array(r['confusion'])
            cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
            ax = axes[i, j]
            ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=100)

            for ii in range(2):
                for jj in range(2):
                    color = 'white' if cm_pct[ii, jj] > 50 else 'black'
                    ax.text(jj, ii,
                            f"{cm[ii, jj]}\n({cm_pct[ii, jj]:.1f}%)",
                            ha='center', va='center',
                            color=color, fontsize=11)

            ax.set_xticks([0, 1], ['N', 'AFIB'])
            ax.set_yticks([0, 1], ['N', 'AFIB'])
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            ax.set_title(f"{tag} / {r['model']}\n"
                         f"acc={r['accuracy']:.3f}  "
                         f"f1={r['f1']:.3f}  "
                         f"auc={r['auc']:.3f}+/-{r['auc_std']:.3f}",
                         fontsize=10)
        for j in range(len(results), n_cols):
            axes[i, j].set_visible(False)

    plt.tight_layout()
    out = os.path.join(results_dir, 'confusion_grid.png')
    plt.savefig(out, dpi=200, bbox_inches='tight')
    print(f"Saved {out}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('cmd', nargs='?', choices=['combine', 'figures'])
    p.add_argument('names', nargs='*', help="see the examples at the top of this file")
    args = p.parse_args()
    if args.cmd == 'combine':
        combine(*args.names)
    elif args.cmd == 'figures':
        figures()
    else:
        confusion_grid()
