# Generative Adversarial Networks in the Time-Scale Domain for ECG Augmentation and Diagnosis

Bachelor's thesis (TFG) code, ICAI - Universidad Pontificia Comillas.

The project asks whether synthetic ECG data can help an atrial
fibrillation (AF) classifier. Ten-second ECG windows are turned into
complex Morlet wavelet scalograms, a Wasserstein GAN with gradient
penalty learns to generate new ones, and an ImageNet CNN is trained to
tell AF from non-AF windows, with and without the synthetic data.

## Pipeline

1. **Preprocessing.**
   `Classifier/Classifier_Preprocessor.py` cuts the MIT-BIH Atrial
   Fibrillation Database (afdb) into 10 s windows that lie entirely
   inside a single rhythm, N or AFIB, and stores the CWT of each one.
   `GAN/Wavelet_Preprocessor.py` builds the GAN training set from afdb
   AFIB episodes with the same purity rule, using windows that overlap
   by 50% and one of the channel groups in `config.py`.
2. **Generation.**
   `GAN/Wavelet_WGAN.py` trains the WGAN-GP on those scalograms.
   `GAN/Wavelet_Reconstruct.py` draws samples and inverts them back to
   ECG with the inverse CWT.
3. **Classification.**
   `Classifier/AFIB_CNN_Classifier.py` fine-tunes ResNet50 and
   EfficientNetB0 under cross-validation grouped by patient, optionally
   adding synthetic windows to the training folds.


`GAN/inspect_cwt.py` holds the diagnostics and tools: CWT round trips, 
dataset browsing, and validity and mode-collapse checks for trained generators.

## Layout

```
config.py                  all parameters (wavelet, GAN, classifier, afdb channels)
cwt_utils.py               forward and inverse CWT, filtering, windowing, afdb rhythm lookup
generate_figs.py           thesis figures 2.3 and 5.1-5.3
Classifier/
  Classifier_Preprocessor.py
  AFIB_CNN_Classifier.py
  RR_Baseline.py           R-R interval baseline, no CWT
  plot_confusion.py        confusion-matrix grid of every results_*.npy
  Grad_CAM.py              which parts of the scalogram the classifier relies on
GAN/
  Wavelet_Preprocessor.py
  Wavelet_WGAN.py
  Wavelet_Reconstruct.py
  inspect_cwt.py
```

## Setup

```bash
pip install -r requirements.txt
```

The afdb database is public on PhysioNet:

```bash
python -c "import wfdb; wfdb.dl_database('afdb', 'data/mitdb_atf')"
```

All paths in `config.py` start at `$DATA_DIR`, which defaults to `/data`.
Without Docker, run the scripts with `DATA_DIR=./data`. 
With Docker, `docker compose up -d` mounts `./data` (or `$DATA_DIR` if set) at `/data`.

## Usage

```bash
# classifier data and training
python Classifier/Classifier_Preprocessor.py
python Classifier/AFIB_CNN_Classifier.py --backbone EfficientNetB0
python Classifier/RR_Baseline.py
python Classifier/plot_confusion.py
python Classifier/Grad_CAM.py --weights models/effb0_afdb.weights.h5

# GAN data and training
python GAN/Wavelet_Preprocessor.py --lead-group upright
python GAN/Wavelet_WGAN.py --tag upright

# samples and checks
python GAN/Wavelet_Reconstruct.py --model wavelet_generator_final_upright.keras
python GAN/inspect_cwt.py roundtrip --generator wavelet_generator_final_upright.keras

# figures
python generate_figs.py --out figures
```

## Results

Every figure below comes from the thesis, on 83 150 ten-second windows from the 23 records
of the MIT-BIH Atrial Fibrillation Database, 49 805 of them normal rhythm. Cross-validation
is grouped by patient throughout, so no record appears in both a training and a test fold,
and each figure is the mean over folds with its standard deviation.

### The transform

The inverse CWT recovers a real mitdb segment at a Pearson correlation of **0.9976** and a
normalised RMSE of **0.0605**. On sinusoids of one to four components the correlation is
0.9940, and on synthetic ECG from the McSharry model 0.9744. The representation is therefore
invertible in practice as well as in principle, which is what allows a generated scalogram to
be carried back to a waveform a cardiologist can read.

### The generator

Two WGAN-GP runs, one per QRS orientation group, 1000 epochs each. The Wasserstein estimate
shrinks throughout and the output is diverse rather than collapsed: mean pairwise distance
172.07 among generated windows against 172.88 among real ones.

The output is not, however, a valid transform. Inverting a tensor to a signal, transforming
that signal again and correlating the two gives **0.9986** for real windows and **0.9439**
for generated ones, with the distributions not overlapping. Nothing in the Wasserstein
objective requires a generated tensor to be the transform of any signal, so the generator
learned scalogram-like texture rather than the manifold of real scalograms. Measured with a
ratio-based Fréchet distance against a patient-disjoint floor, generated samples sit **10.68**
times further from real data than two disjoint groups of real patients sit from each other.

Both trained generators are published as release assets.

### The classifier

| Backbone | Acc. | Sens. | Spec. | F1 | AUC |
|---|---|---|---|---|---|
| ResNet-50 | 0.788 | 0.852 | 0.744 | 0.763 | 0.938 ± 0.067 |
| EfficientNet-B0 | 0.866 | 0.889 | 0.850 | 0.841 | 0.955 ± 0.046 |

Both with BatchNorm frozen in the fine-tuning phase, which is the configuration Chapter 7
selects. EfficientNet-B0 was chosen for the augmentation experiment, where it reaches an AUC
of **0.9319 ± 0.0376**.

The threshold-dependent figures sit well below the AUC because `cross_validate` cuts at a
fixed 0.5 and never tunes it. The ranking the classifier achieves is good; the operating point
is not chosen. Tuning it on the inner validation split would cost nothing in AUC and is left
undone.

The R-R interval baseline in `Classifier/RR_Baseline.py` reaches an AUC of **0.9767 ± 0.0053**
from fourteen interval statistics and no wavelet transform at all. It beats the CNN on this
task. Atrial fibrillation is defined by irregular beat timing, which those statistics measure
directly and which the real recordings already contain in quantity, so the time-scale
representation has nothing to add here. The case where it would is an arrhythmia decided by
the shape of the complex rather than by its timing.

### Augmentation

| Training set | Acc. | Sens. | Spec. | F1 | AUC |
|---|---|---|---|---|---|
| Real data only | 0.854 | 0.804 | 0.888 | 0.816 | 0.9319 ± 0.0376 |
| With synthetic data | 0.840 | 0.714 | 0.925 | 0.782 | 0.9279 ± 0.0387 |

Adding 15 000 synthetic AFIB windows moves the AUC by **−0.0040**. The experiment was repeated
on reduced patient sets to see whether the effect depends on how much real data is available:

| Patients | Real only | With synthetic | Change |
|---|---|---|---|
| 23 | 0.9319 | 0.9279 | −0.0040 |
| 10 | 0.9611 | 0.9560 | −0.0051 |
| 5 | 0.9673 | 0.9685 | +0.0012 |

**Synthetic data produced no detectable effect on classifier performance.** All three changes
are smaller than the spread between folds of a single run by an order of magnitude, and the
sign varies. Whether synthetic data helps in a regime with far fewer patients than five is a
question this cohort cannot answer.

The variation along any row of the fold-level results is much larger than the difference
between any pair of rows, which is the observation the thesis rests on: what this classifier
is short of is patients, not windows. Per-fold figures are in Annex A of the thesis.

### What the classifier looks at (Grad-CAM)

This was added after the thesis. Grad-CAM was applied to the last convolutional layer of an
EfficientNet-B0 trained once with the thesis code on 19 patients, because the weights of the
cross-validation models were not kept. The other four patients (05121, 05261, 07859 and 07910)
were used to decided when training stopped. Each panel shows one random window that the model classifies correctly.

![Regions that push towards AFIB](figures/gradcam_AFIB.png)
![Regions that push towards N](figures/gradcam_N.png)

For AFIB the highlight falls mostly on the heartbeats, in the upper half of the scalogram. For
normal rhythm it varies by patient, and often covers the slow bands at the bottom. The map has
only 2 x 16 positions, so it shows broad regions and not single beats. It shows where the model
looks, not why, and most of these patients were in its training set.

The weights are published as a release asset, `effb0_afdb.weights.h5`. Save the file in `models/`
to run the script.

## Use of AI tools
AI coding assistants were used to assist in generating the figures used (generate_figs.py) 