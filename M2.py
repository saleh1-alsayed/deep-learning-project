"""Train the tiny student using the same-seed teacher and true labels."""
import argparse
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import tensorflow as tf

from M0 import build_model
from Tiny_NIDS import MODELS, RESULTS, train_classifier


def train_student(seed):
    teacher_path = MODELS / f"M1_seed{seed}.keras"
    if not teacher_path.is_file():
        raise SystemExit(f"Train the teacher first: py -3.12 M1.py --seed {seed}")
    teacher = tf.keras.models.load_model(teacher_path, compile=False)
    with np.load(RESULTS / "train.npz") as data:
        probabilities = teacher.predict(data["x"], batch_size=512, verbose=0).ravel()
    del teacher
    tf.keras.backend.clear_session()
    train_classifier("M2", build_model, seed, teacher_probabilities=probabilities)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    train_student(parser.parse_args().seed)
