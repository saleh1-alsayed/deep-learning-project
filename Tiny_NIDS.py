from pathlib import Path

import argparse
import json
import os
import platform
import random
import joblib
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"
ROWS_PER_FILE = 1_000


def main():
    files = sorted(DATA_DIR.rglob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files found under {DATA_DIR}")

    print(f"CSV files: {len(files)}")
    total_bytes = sum(path.stat().st_size for path in files)
    print(f"Total CSV size: {total_bytes / 1_000_000_000:.2f} GB")

    # Read only the header of each file. Preserve feature names and order.
    schemas = {}
    for path in files:
        columns = tuple(pd.read_csv(path, nrows=0).columns)
        schemas.setdefault(columns, []).append(path)

    print(f"\nDistinct column layouts: {len(schemas)}")
    for columns, paths in schemas.items():
        print(f"{len(paths)} files | example: {paths[0].relative_to(DATA_DIR)}")
        print(list(columns))

    # Look for documentation or mappings that could identify source captures.
    other_files = sorted(
        path.relative_to(DATA_DIR)
        for path in DATA_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() != ".csv"
    )
    print(f"\nNon-CSV files under data/: {len(other_files)}")
    for path in other_files[:20]:
        print(" ", path)

    if len(schemas) != 1 or "label" not in next(iter(schemas)):
        print("Review the column layouts before combining rows.")
        return

    positions = np.linspace(0, len(files) - 1, min(5, len(files)), dtype=int)
    previews = []

    print("\nFiles previewed:")
    for position in positions:
        path = files[position]
        frame = pd.read_csv(path, nrows=ROWS_PER_FILE)
        print(f"  {path.relative_to(DATA_DIR)} | {len(frame)} rows")
        previews.append(frame)

    preview = pd.concat(previews, ignore_index=True)
    features = preview.drop(columns="label")
    labels = preview["label"]

    print(f"\nPreview: {len(preview)} rows, {features.shape[1]} features")
    print("\nOriginal labels and counts in preview:")
    print(labels.value_counts(dropna=False).to_string())

    missing = preview.isna().sum()
    print("\nMissing values by affected column:")
    print(missing[missing > 0].to_dict())

    numeric = features.select_dtypes(include="number")
    print("\nFeatures read as non-numeric:")
    print(features.columns.difference(numeric.columns).tolist())

    infinite = np.isinf(numeric).sum()
    print("\nInfinite values by affected numeric column:")
    print(infinite[infinite > 0].to_dict())

    print("\nDuplicate counts in preview (copies after first occurrence):")
    print("Full rows including label:", int(preview.duplicated().sum()))
    print("Feature rows ignoring label:", int(features.duplicated().sum()))


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
SPLIT_SEED = 42
SAMPLE_RATE = 0.005
ATTACK_LABELS = set("""
DDoS-ICMP_Flood DDoS-UDP_Flood DDoS-TCP_Flood DDoS-PSHACK_Flood DDoS-SYN_Flood
DDoS-RSTFINFlood DDoS-SynonymousIP_Flood DoS-UDP_Flood DoS-TCP_Flood DoS-SYN_Flood
Mirai-greeth_flood Mirai-udpplain Mirai-greip_flood DDoS-ICMP_Fragmentation
MITM-ArpSpoofing DDoS-UDP_Fragmentation DDoS-ACK_Fragmentation DNS_Spoofing
Recon-HostDiscovery Recon-OSScan Recon-PortScan DoS-HTTP_Flood VulnerabilityScan
DDoS-HTTP_Flood DDoS-SlowLoris DictionaryBruteForce BrowserHijacking CommandInjection
SqlInjection XSS Backdoor_Malware Recon-PingSweep Uploading_Attack
""".split())


def prepare(data_dir):
    files = sorted(data_dir.rglob("*.csv"))
    if not files:
        raise SystemExit(f"No CSVs found under {data_dir}")
    rng = random.Random(SPLIT_SEED)
    pieces = []
    schema = pd.read_csv(files[0], nrows=0).columns
    for index, path in enumerate(files, 1):
        # Keep the header and give every data row the same inclusion probability.
        part = pd.read_csv(path, skiprows=lambda row: row > 0 and rng.random() >= SAMPLE_RATE)
        if not part.columns.equals(schema):
            raise ValueError(f"Different schema in {path}")
        pieces.append(part)
        if index % 25 == 0:
            print(f"Sampled {index}/{len(files)} files", flush=True)
    sample = pd.concat(pieces, ignore_index=True)
    del pieces
    labels = sample.pop("label").str.strip()
    if not labels.isin(ATTACK_LABELS | {"BenignTraffic"}).all():
        raise ValueError("Found an unknown or missing label in the sample.")
    features = sample.apply(pd.to_numeric, errors="coerce").astype("float32")
    valid = np.isfinite(features).all(axis=1)
    features = features.loc[valid].copy()
    labels = labels.loc[valid]
    # Group equal float32 inputs before assigning splits. Drop binary label conflicts.
    groups = features.groupby(list(features.columns), sort=False).ngroup()
    binary = labels.ne("BenignTraffic").astype("int8")
    conflict = binary.groupby(groups).transform("nunique").gt(1)
    keep = ~conflict & ~groups.duplicated()
    x = features.loc[keep].reset_index(drop=True)
    raw = labels.loc[keep].reset_index(drop=True)
    y = raw.ne("BenignTraffic").to_numpy(dtype="int8")
    train, held = train_test_split(np.arange(len(y)), test_size=0.30,
                                   stratify=y, random_state=SPLIT_SEED)
    val, test = train_test_split(held, test_size=0.50, stratify=y[held],
                                 random_state=SPLIT_SEED)
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    scaler = StandardScaler().fit(x.iloc[train])
    joblib.dump(scaler, MODELS / "scaler.joblib")
    counts = {}
    for name, indices in [("train", train), ("val", val), ("test", test)]:
        np.savez_compressed(RESULTS / f"{name}.npz",
                            x=scaler.transform(x.iloc[indices]), y=y[indices])
        counts[name] = raw.iloc[indices].value_counts()
    pd.DataFrame(counts).fillna(0).astype(int).to_csv(RESULTS / "split_labels.csv")
    corr = x.iloc[train].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    upper[upper >= 0.99].to_csv(RESULTS / "correlated_features.csv", header=["abs_pearson"])
    audit = dict(files=len(files), sampled=len(sample), sample_rate=SAMPLE_RATE,
                 split_seed=SPLIT_SEED, invalid_rows=int((~valid).sum()),
                 conflicting_rows=int(conflict.sum()),
                 duplicate_copies=int((~conflict & groups.duplicated()).sum()),
                 features=list(x.columns), python=platform.python_version(),
                 sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__,
                 splits={k: {"rows": int(v.sum()), "benign": int(v.get("BenignTraffic", 0))}
                         for k, v in counts.items()})
    (RESULTS / "split_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps({k: v for k, v in audit.items() if k != "features"}, indent=2))


def train_classifier(name, build_model, seed, teacher_probabilities=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    with np.load(RESULTS / "train.npz") as data:
        x_train, y_train = data["x"], data["y"]
    with np.load(RESULTS / "val.npz") as data:
        x_val, y_val = data["x"], data["y"]
    model = build_model(tf.keras, x_train.shape[1])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="binary_crossentropy")
    targets = y_train
    if teacher_probabilities is not None:
        if teacher_probabilities.shape != y_train.shape:
            raise ValueError("Expected one teacher probability per training row.")
        if not np.all((teacher_probabilities >= 0) & (teacher_probabilities <= 1)):
            raise ValueError("Invalid teacher probabilities.")
        # At temperature 1, this BCE equals equally weighted hard and soft BCE.
        targets = 0.5 * y_train + 0.5 * teacher_probabilities
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                            restore_best_weights=True)
    history = model.fit(x_train, targets, validation_data=(x_val, y_val),
                        batch_size=512, epochs=20, callbacks=[stop], verbose=2)
    pred = model.predict(x_val, batch_size=512, verbose=0).ravel() >= 0.5
    tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel().tolist()
    scores = dict(seed=seed, tensorflow=tf.__version__, epochs=len(history.epoch),
                  split="validation", threshold=0.5, parameters=model.count_params(),
                  accuracy=accuracy_score(y_val, pred), macro_f1=f1_score(y_val, pred, average="macro"),
                  precision=precision_score(y_val, pred), recall=recall_score(y_val, pred),
                  fpr=fp/(fp+tn), fnr=fn/(fn+tp), tn=tn, fp=fp, fn=fn, tp=tp)
    if teacher_probabilities is not None:
        scores.update(teacher=f"M1_seed{seed}", temperature=1.0, teacher_weight=0.5)
    model.save(MODELS / f"{name}_seed{seed}.keras")
    (RESULTS / f"{name}_seed{seed}.json").write_text(json.dumps(scores, indent=2))
    pd.DataFrame(history.history).to_csv(RESULTS / f"{name}_history{seed}.csv", index=False)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["inspect", "prepare", "train-m0"], default="inspect", nargs="?")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    DATA_DIR = args.data_dir
    if args.stage == "prepare":
        prepare(DATA_DIR)
    elif args.stage == "train-m0":
        from M0 import build_model
        train_classifier("M0", build_model, args.seed)
    else:
        main()
