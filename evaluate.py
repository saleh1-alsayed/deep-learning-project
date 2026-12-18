"""Evaluate the nine fixed checkpoints at threshold 0.5 on the saved test split."""
import json
import os
import platform
from time import perf_counter_ns

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from Tiny_NIDS import MODELS, RESULTS, ROOT


def main():
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    seeds = [42, 123, 2026]
    names = ["M0", "M1", "M2"]
    with np.load(RESULTS / "test.npz") as data:
        x, y = data["x"].astype("float32"), data["y"]
    exports = MODELS / "inference"
    exports.mkdir(exist_ok=True)
    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    rows = {}
    functions = {}
    models = {}
    for seed in seeds:
        for name in names:
            key = (name, seed)
            filename = f"{name}_seed{seed}.keras"
            model = tf.keras.models.load_model(MODELS / filename, compile=False)
            model.save(exports / filename)
            # Benchmark and score the standalone, optimizer-free export.
            model = tf.keras.models.load_model(exports / filename, compile=False)
            models[key] = model
            predict = tf.function(model.call, autograph=False)
            functions[key] = predict
            scores = model.predict(x, batch_size=512, verbose=0).ravel()
            labels = scores >= 0.5
            tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
            rows[key] = dict(model=name, seed=seed, parameters=model.count_params(),
                             size_mb=(exports / filename).stat().st_size / 1e6,
                             accuracy=accuracy_score(y, labels), macro_f1=f1_score(y, labels, average="macro"),
                             precision=precision_score(y, labels), recall=recall_score(y, labels),
                             fpr=fp/(fp+tn), fnr=fn/(fn+tp), tn=tn, fp=fp, fn=fn, tp=tp)

    rng = np.random.default_rng(42)
    inputs = [tf.constant(x[i:i+1]) for i in rng.choice(len(x), size=100, replace=False)]
    for predict in functions.values():
        for item in inputs[:30]:
            predict(item).numpy()
    keys = list(functions)
    timings = {key: [] for key in keys}
    for _ in range(10):
        rng.shuffle(keys)
        for key in keys:
            predict = functions[key]
            for item in inputs:
                start = perf_counter_ns()
                predict(item).numpy()
                timings[key].append((perf_counter_ns() - start) / 1e6)
    for key, values in timings.items():
        rows[key]["latency_ms"] = np.median(values)
    runs = pd.DataFrame(rows.values())
    runs.to_csv(RESULTS / "test_runs.csv", index=False)
    metrics = ["accuracy", "macro_f1", "precision", "recall", "fpr", "fnr",
               "parameters", "size_mb", "latency_ms"]
    summary = runs.groupby("model")[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary.to_csv(RESULTS / "test_summary.csv")
    ablation = runs.pivot(index="seed", columns="model", values="macro_f1")
    ablation["M2_minus_M0"] = ablation.M2 - ablation.M0
    ablation["M2_minus_M1"] = ablation.M2 - ablation.M1
    ablation.to_csv(RESULTS / "test_ablation.csv")
    config = dict(cpu=platform.processor(), platform=platform.platform(), tensorflow=tf.__version__,
                  seeds=seeds, threshold=0.5, precision="float32", inference_batch=1,
                  threads_intra=1, threads_inter=1, warmup_calls=30, timed_calls=1000,
                  latency="Median model call including synchronized numpy output; preprocessed tensor input",
                  size="Standalone uncompiled Keras file, decimal MB", std="sample, across training seeds")
    (RESULTS / "evaluation_config.json").write_text(json.dumps(config, indent=2))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), layout="constrained")
    for ax, name in zip(axes, names):
        row = rows[name, 42]
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        fractions = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
        for (i, j), fraction in np.ndenumerate(fractions):
            ax.text(j, i, f"{cm[i,j]:,}\n{fraction:.1%}", ha="center", va="center",
                    color="white" if fraction > .55 else "black")
        ax.set(xticks=[0,1], yticks=[0,1], xticklabels=["Benign","Malicious"],
               yticklabels=["Benign","Malicious"], title=name, xlabel="Predicted class")
    axes[0].set_ylabel("True class")
    fig.suptitle("Held-out test predictions · seed 42")
    fig.savefig(figures / "test_confusion_seed42.png", dpi=300)
    print(summary.to_string())
    print(ablation.to_string())


if __name__ == "__main__":
    main()
