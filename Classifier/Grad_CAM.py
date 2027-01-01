"""Grad-CAM on the AF classifier"""

import argparse
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import tensorflow as tf
import wfdb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tensorflow.keras.applications import EfficientNetB0

from config import CLASSIFIER, WAVELET, SEED
from cwt_utils import signal_to_scalogram
from Classifier.AFIB_CNN_Classifier import build_model
from Classifier.Classifier_Preprocessor import LABEL_MAP, SCALES, _plan_record, _read_record

HIGHLIGHT = 0.20  # share of the image to highlight
COLOURS = {'AFIB': 'tab:red', 'N': 'tab:blue'}


def load_model(weights):
    """Rebuilds the classifier with its trained weights. Returns the score and the last feature maps."""
    model, _ = build_model((WAVELET.n_scales, CLASSIFIER.seg_length, 2), EfficientNetB0, 'EfficientNetB0')
    model.load_weights(weights)
    # Without the sigmoid
    model.layers[-1].activation = tf.keras.activations.linear
    features = model.get_layer('top_activation').output
    return tf.keras.Model(model.input, [model.output, features])


def scalogram(seg):
    """The input of the classifier scaled per window"""
    W, _ = signal_to_scalogram(seg, SCALES, WAVELET.wavelet)
    return (W / np.max(np.hypot(W[..., 0], W[..., 1]))).astype(np.float32)


def grad_cam(model, x, label):
    """Returns the Grad-CAM map of one scalogram"""
    with tf.GradientTape() as tape:
        score, features = model(x[None], training=False)
        if label == 'N':
            score = -score       # low AFIB score = high N score
    gradient = tape.gradient(score, features)
    # gradient averaged over the image.
    weights = tf.reduce_mean(gradient, axis=(1, 2), keepdims=True)
    # Weighted sum of the channels
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1, keepdims=True))
    return tf.image.resize(cam, x.shape[:2])[0, ..., 0].numpy()


def find_window(model, sig, windows, label, rng):
    """returns the start and scalogram of a random window of this class that the model gets right"""
    starts = [start for start, _, y in windows if y == LABEL_MAP[label]]
    for start in rng.permutation(starts):
        x = scalogram(sig[start:start + CLASSIFIER.seg_length])
        score, _ = model(x[None], training=False)
        predicted = 'AFIB' if score[0, 0] >= 0 else 'N'    # score 0 = probability 0.5
        if predicted == label:
            return start, x
    return None, None


def draw(ax, x, cam, beats, label):
    """draws the scalogram with the highlighted area and the heartbeats"""
    magnitude = np.hypot(x[..., 0], x[..., 1])
    t = np.arange(CLASSIFIER.seg_length) / CLASSIFIER.fs
    rows = np.arange(WAVELET.n_scales)
    ax.imshow(np.sqrt(magnitude), cmap='gray', aspect='auto', extent=(0, CLASSIFIER.seg_seconds, rows[-1] + 0.5, -0.5))
    # The small minimum keeps zeros out of the highlight
    limit = max(np.quantile(cam, 1 - HIGHLIGHT), 0.001 * cam.max())
    ax.contourf(t, rows, cam, levels=[limit, cam.max()], colors=[COLOURS[label]], alpha=0.45)
    ax.contour(t, rows, cam, levels=[limit], colors=[COLOURS[label]], linewidths=2)
    ax.plot(beats, np.full(len(beats), 1.5), 'v', color='white', ms=5)
    ax.set_yticks([0, 20, 43, 63], ['40 Hz', '10 Hz', '2 Hz', '0.5 Hz'])


def save_figure(items, title, path):
    """one panel per patient"""
    fig, axes = plt.subplots(6, 4, figsize=(20, 17), sharex=True, sharey=True, constrained_layout=True)
    for ax in axes.flat[len(items):]:
        ax.axis('off')
    for ax, (rec, x, cam, beats, label) in zip(axes.flat, items):
        draw(ax, x, cam, beats, label)
        ax.set_title(rec)
    fig.supxlabel('Time (s). Triangles: heartbeats')
    fig.suptitle(title, fontsize=16)
    fig.savefig(path, dpi=80)
    plt.close(fig)
    print(f"Saved {path}")


def compare_runs(runs, out):
    """Grad-CAM of the 5 fold models of each run, on the same windows. Each patient uses the model that did not see it"""
    rng = np.random.default_rng(SEED)
    folders = [os.path.join(run, CLASSIFIER.results_dir) for run in runs]
    panels = {(run, label): [] for run in runs for label in COLOURS}
    for fold in range(1, CLASSIFIER.n_folds + 1):
        models = [load_model(os.path.join(f, f'EfficientNetB0_fold{fold}.weights.h5')) for f in folders]
        files = [np.load(os.path.join(f, f'scores_EfficientNetB0_fold{fold}.npz')) for f in folders]
        labels, patients = files[0]['label'], files[0]['patient']
        # Windows that every run gets right
        right = np.all([(f['score'] >= 0.5) == labels for f in files], axis=0)
        for rec in np.unique(patients):
            rec = str(rec)
            sig, rhythm_ann = _read_record(rec)
            windows, _ = _plan_record(sig, rhythm_ann)
            r_peaks = wfdb.rdann(os.path.join(CLASSIFIER.data_path, rec), 'qrs').sample
            rows = patients == rec
            for label in COLOURS:
                choices = np.flatnonzero(right[rows] & (labels[rows] == LABEL_MAP[label]))
                if len(choices) == 0:
                    print(f"  {rec}: no correct {label} window")
                    continue
                start = windows[rng.choice(choices)][0]
                x = scalogram(sig[start:start + CLASSIFIER.seg_length])
                inside = (r_peaks >= start) & (r_peaks < start + CLASSIFIER.seg_length)
                beats = (r_peaks[inside] - start) / CLASSIFIER.fs
                for run, model in zip(runs, models):
                    panels[run, label].append((rec, x, grad_cam(model, x, label), beats, label))
            print(f"  {rec}: done", flush=True)

    for (run, label), items in panels.items():
        items.sort(key=lambda item: item[0])
        name = Path(run).name
        save_figure(items, f"{name}: {HIGHLIGHT:.0%} of each scalogram that pushed the most towards {label}",
                    os.path.join(out, f'gradcam_{name}_{label}.png'))


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--weights', help='trained EfficientNetB0 weights (.weights.h5)')
    p.add_argument('--runs', nargs='+', help='folders where the 5-fold runs were launched')
    p.add_argument('--out', default='figures')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.runs:
        return compare_runs(args.runs, args.out)
    if not args.weights:
        p.error("give --weights or --runs")

    model = load_model(args.weights)
    rng = np.random.default_rng(SEED)
    panels = {'AFIB': [], 'N': []}
    for rec in CLASSIFIER.records:
        sig, rhythm_ann = _read_record(rec)
        if sig is None:
            continue
        windows, _ = _plan_record(sig, rhythm_ann)
        r_peaks = wfdb.rdann(os.path.join(CLASSIFIER.data_path, rec), 'qrs').sample
        for label in panels:
            start, x = find_window(model, sig, windows, label, rng)
            if x is None:
                print(f"  {rec}: no correct {label} window")
                continue
            inside = (r_peaks >= start) & (r_peaks < start + CLASSIFIER.seg_length)
            beats = (r_peaks[inside] - start) / CLASSIFIER.fs
            panels[label].append((rec, x, grad_cam(model, x, label), beats, label))
        print(f"  {rec}: done", flush=True)

    for label, items in panels.items():
        save_figure(items, f"{HIGHLIGHT:.0%} of each scalogram that pushed the most towards {label}",
                    os.path.join(args.out, f'gradcam_{label}.png'))


if __name__ == '__main__':
    main()
