"""Diagnostic only. Never edits the official split or the saved scores."""
from verify_v1 import MODELS, SEEDS, Path, sys, np, pd
from lineage import vectors
from sklearn.metrics import f1_score
import tensorflow as tf

root = Path(sys.argv[1])
seen = set()
for name in ("train", "val"):
    with np.load(root / f"results/{name}.npz") as data:
        seen.update(vectors(data["x"]))
with np.load(root / "results/test.npz") as data:
    x, y = data["x"], data["y"]
keep = np.array([v not in seen for v in vectors(x)])
print("Excluded benign, malicious:", np.bincount(y[~keep].astype(int), minlength=2))
print("Remaining:", keep.sum())
records = []
for name in MODELS:
    for seed in SEEDS:
        file = f"models/inference/{name}_seed{seed}.keras"
        m = tf.keras.models.load_model(root / file, compile=False)
        if len(sys.argv) > 2:
            fresh = tf.keras.models.load_model(Path(sys.argv[2]) / file, compile=False)
            for a, b in zip(m.get_weights(), fresh.get_weights(), strict=True):
                np.testing.assert_array_equal(a, b)
        pred = m.predict(x, batch_size=512, verbose=0).ravel() >= .5
        full = f1_score(y, pred, average="macro")
        filtered = f1_score(y[keep], pred[keep], average="macro")
        records.append([name, seed, full, filtered, 100*(filtered-full)])
if len(sys.argv) > 2:
    print("PASS all nine reproduced inference weight arrays match exactly")
frame = pd.DataFrame(records, columns=["model","seed","official","filtered","delta_pp"])
print(frame.to_string(index=False))
print(frame.drop(columns="seed").groupby("model").mean().to_string())
