"""Generate synthetic AFIB scalograms as |W| for AFIB_CNN_Classifier.py --synth-n.

Usage:
    python GAN/Scalogram_Generator.py both 26743 --generator-dir /data/generators
"""

import argparse
import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import tensorflow as tf

from config import GAN, CLASSIFIER, SEED
from Classifier.Classifier_Preprocessor import EXTERNAL_DIR

SYNTH_DIR = f'{EXTERNAL_DIR}/synth'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('group', choices=['upright', 'inverted', 'both'], help="both splits n 50/50")
    p.add_argument('n', type=int)
    p.add_argument('--generator-dir', default='.')
    args = p.parse_args()

    if args.group == 'both':
        n_inverted = args.n // 2
        counts = {'upright': args.n - n_inverted, 'inverted': n_inverted}
    else:
        counts = {args.group: args.n}

    os.makedirs(SYNTH_DIR, exist_ok=True)
    X = np.lib.format.open_memmap(os.path.join(SYNTH_DIR, 'synthetic_scalograms.npy'), mode='w+', dtype=np.float16, shape=(args.n, 64, 2500, 2))
    source = np.empty(args.n, dtype='<U8')
    rng = np.random.default_rng(SEED)
    # Shuffled so that the first k rows, which --synth-n k uses, keep the mix.
    order = rng.permutation(args.n)

    row = 0
    for name, n in counts.items():
        model_file = os.path.join(args.generator_dir, GAN.gen_model_file.replace('.keras', f'_{name}.keras'))
        gen = tf.keras.models.load_model(model_file, compile=False)
        noise = rng.standard_normal((n, GAN.latent_dim)).astype(np.float32)
        for start in range(0, n, CLASSIFIER.batch_size):
            batch = noise[start:start + CLASSIFIER.batch_size]
            for tensor in gen.predict(batch, verbose=0):
                scale = np.max(np.hypot(tensor[..., 0], tensor[..., 1]))
                tensor = (tensor / scale).astype(np.float16)
                position = order[row]
                X[position] = tensor
                source[position] = name
                row += 1
    X.flush()
    np.save(os.path.join(SYNTH_DIR, 'source.npy'), source)
    print(f"Saved {counts} -> {SYNTH_DIR}")


if __name__ == "__main__":
    main()
