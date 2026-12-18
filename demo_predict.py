"""Place in the Tiny-NIDS project root and run: py -3.12 demo_predict.py"""
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import tensorflow as tf


def main():
    project = Path(__file__).resolve().parent
    if not (project / "results" / "test.npz").exists():
        project = project.parent
    model = tf.keras.models.load_model(
        project / "models" / "inference" / "M2_seed42.keras", compile=False
    )
    print(f"M2 student loaded  |  {model.count_params():,} parameters", flush=True)
    print("Held-out CICIoT2023 rows  |  decision threshold 0.50", flush=True)
    with np.load(project / "results" / "test.npz") as data:
        x, y = data["x"], data["y"]
    # Select the first row of each true class, independently of model output.
    for label in (0, 1):
        index = int(np.flatnonzero(y == label)[0])
        score = float(model(x[index:index + 1], training=False).numpy().item())
        actual = "Malicious" if label else "Benign"
        predicted = "Malicious" if score >= 0.5 else "Benign"
        print(f"Row {index}  |  actual: {actual}", flush=True)
        print(f"Malicious score: {score:.4f}  |  prediction: {predicted}", flush=True)


if __name__ == "__main__":
    main()
