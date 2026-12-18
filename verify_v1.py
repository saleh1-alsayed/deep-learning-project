"""Read-only Tiny-NIDS V1 verification. Output directories must be outside the project."""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
import numpy as np
import pandas as pd

SEEDS = [42, 123, 2026]
MODELS = ["M0", "M1", "M2"]
SCRIPTS = ["Tiny_NIDS.py", "M0.py", "M1.py", "M2.py", "evaluate.py"]
SIZES = {"train": (157365, 3786), "val": (33721, 811), "test": (33722, 811)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def manifest(root):
    hashes = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                hashes[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def saved(root):
    import tensorflow as tf
    import joblib
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
    results = root / "results"
    audit = json.loads((results / "split_audit.json").read_text())
    scaler = joblib.load(root / "models/scaler.joblib")
    require(len(audit["features"]) == 46 and "label" not in audit["features"], "Feature contract")
    require(list(scaler.feature_names_in_) == audit["features"] and scaler.n_samples_seen_ == 157365, "Scaler lineage")
    sets = {}
    splits = {}
    for split, (n, benign) in SIZES.items():
        with np.load(results / (split + ".npz"), allow_pickle=False) as data:
            x, y = data["x"], data["y"]
        require(x.shape == (n,46) and x.dtype == np.float32 and np.isfinite(x).all(), split+" features")
        require(y.shape == (n,) and np.array_equal(np.unique(y), [0,1]) and (y==0).sum()==benign, split+" labels")
        x[x==0] = 0  # normalize signed zero in memory for exact row comparisons
        sets[split] = {row.tobytes() for row in x}
        splits[split] = x,y
        print(split, "rows",n,"unique scaled rows",len(sets[split]))
    for a,b in itertools.combinations(sets,2):
        print("Exact shared standardized feature vectors", a,b,len(sets[a] & sets[b]))
    runs = pd.read_csv(results / "test_runs.csv").set_index(["model","seed"]).sort_index()
    require(list(runs.index)==list(itertools.product(MODELS,SEEDS)), "Wrong run keys")
    def close(actual, expected):
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
    for name,seed in runs.index:
        stem=f"{name}_seed{seed}"
        v=json.loads((results/(stem+".json")).read_text())
        history=pd.read_csv(results/f"{name}_history{seed}.csv")
        require(len(history)==v["epochs"] and np.isfinite(history[["loss","val_loss"]]).all().all(), stem+" history")
        require(v["split"]=="validation" and v["seed"]==seed and v["threshold"]==0.5,stem+" metadata")
        if name=="M2":
            require(v["teacher"]==f"M1_seed{seed}" and v["teacher_weight"]==0.5 and v["temperature"]==1,stem+" teacher")
        pair=[]
        for folder in [root/"models",root/"models/inference"]:
            path=folder/(stem+".keras")
            with ZipFile(path) as archive:
                require(archive.testzip() is None, str(path))
            m=tf.keras.models.load_model(path,compile=False)
            widths=[128,64,32,1] if name=="M1" else [32,16,1]
            require(m.input_shape==(None,46) and [layer.units for layer in m.layers]==widths,stem+" architecture")
            require([layer.activation.__name__ for layer in m.layers]==["relu"]*(len(widths)-1)+["sigmoid"],stem+" activations")
            pair.append(m)
        for w1,w2 in zip(pair[0].get_weights(),pair[1].get_weights(),strict=True):
            np.testing.assert_array_equal(w1,w2)
            require(np.isfinite(w1).all(),stem+" nonfinite weights")
        rec=runs.loc[(name,seed)]
        close(rec["size_mb"],path.stat().st_size/1e6)
        for split,m,target in [("val",pair[0],v),("test",pair[1],rec)]:
            x,y=splits[split]
            prob=m.predict(x,batch_size=512,verbose=0).ravel()
            require(np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all(),stem+" probabilities")
            pred=prob>=0.5
            tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
            measured=dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=accuracy_score(y,pred),
                          precision=precision_score(y,pred),recall=recall_score(y,pred),
                          macro_f1=f1_score(y,pred,average="macro"),fpr=fp/(fp+tn),
                          fnr=fn/(fn+tp),parameters=m.count_params())
            for key,val in measured.items():
                close(val,target[key])
        print("PASS",stem,"validation + test + export")
    summary=pd.read_csv(results/"test_summary.csv").set_index("model")
    for col in summary:
        metric,stat=col.rsplit("_",1)
        close(runs.groupby(level="model")[metric].agg(stat).loc[summary.index],summary[col])
    ablation=pd.read_csv(results/"test_ablation.csv").set_index("seed")
    f1=runs.macro_f1.unstack("model").loc[SEEDS]
    for name in MODELS:
        close(ablation.loc[SEEDS,name],f1[name])
    for name in ["M0","M1"]:
        close(ablation.loc[SEEDS,"M2_minus_"+name],f1.M2-f1[name])
    print("PASS summary and ablation")


def raw(root):
    results=root/"results"
    features=json.loads((results/"split_audit.json").read_text())["features"]
    files=sorted((root/"data").rglob("*.csv"))
    require(len(files)==169,"Raw file count")
    counts=Counter()
    bad=Counter()
    for i,path in enumerate(files,1):
        require(pd.read_csv(path,nrows=0).columns.tolist()==features+["label"],str(path)+" header")
        for frame in pd.read_csv(path,chunksize=50000,dtype={c:"float32" for c in features}):
            a=frame[features].to_numpy()
            for c,n in zip(features,(~np.isfinite(a)).sum(axis=0)):
                if n:
                    bad[c]+=int(n)
            counts.update(frame["label"].fillna("<missing>").value_counts().to_dict())
        if i%25==0:
            print("Raw CSV files checked",i,flush=True)
    actual=pd.read_csv(results/"Tiny_NIDS_label_audit.csv").set_index("label").rows.to_dict()
    require(dict(counts)==actual and len(counts)==34 and sum(counts.values())==46686579,"Raw label census")
    print("PASS 169 headers and complete label census. Nonfinite raw feature cells by column:",dict(bad))


def compare_preparation(original,copy):
    import joblib
    for split in SIZES:
        with np.load(original/f"results/{split}.npz") as a,np.load(copy/f"results/{split}.npz") as b:
            for key in ["x","y"]:
                np.testing.assert_array_equal(a[key],b[key])
    a,b=[joblib.load(p/"models/scaler.joblib") for p in (original,copy)]
    for attr in ["mean_","var_","scale_","n_samples_seen_","feature_names_in_"]:
        np.testing.assert_array_equal(getattr(a,attr),getattr(b,attr))
    for f in ["split_labels.csv","correlated_features.csv"]:
        pd.testing.assert_frame_equal(pd.read_csv(original/"results"/f),pd.read_csv(copy/"results"/f))
    for field in ["files","sampled","sample_rate","split_seed","invalid_rows","conflicting_rows","duplicate_copies","features","splits"]:
        left,right=[json.loads((p/"results/split_audit.json").read_text())[field] for p in (original,copy)]
        require(left==right,field)
    print("PASS rebuilt splits, scaler, audit and feature correlations")


def reproduce(original,work):
    copy=work/"reproduction"
    copy.mkdir(exist_ok=False)
    for f in SCRIPTS+["requirements.txt"]:
        shutil.copyfile(original/f,copy/f)
    def run(script,*args):
        print("Running",script,*args,flush=True)
        logfile=copy/("-".join([script]+[str(a) for a in args if str(a).isdecimal()])+ ".log")
        with logfile.open("w",encoding="utf-8") as log:
            subprocess.run([sys.executable,"-Bu",script,*map(str,args)],cwd=copy,stdout=log,stderr=subprocess.STDOUT,check=True)
    run("Tiny_NIDS.py","prepare","--data-dir",original/"data")
    compare_preparation(original,copy)
    for seed in SEEDS:
        for name in MODELS:
            run(name+".py","--seed",seed)
    run("evaluate.py")
    saved(copy)
    a,b=[pd.read_csv(p/"results/test_runs.csv").set_index(["model","seed"]).sort_index() for p in (original,copy)]
    print("Fresh minus original test values:")
    print((b-a).to_string())
    b.subtract(a).to_csv(work/"reproduction_delta.csv")
    pd.testing.assert_frame_equal(a.drop(columns=["latency_ms","size_mb"]),b.drop(columns=["latency_ms","size_mb"]),atol=1e-12,rtol=0)
    for name,seed in a.index:
        stem=f"{name}_seed{seed}"
        left,right=[json.loads((p/f"results/{stem}.json").read_text()) for p in (original,copy)]
        require(left==right,stem+" reproduced validation")
        histories=[pd.read_csv(p/f"results/{name}_history{seed}.csv") for p in (original,copy)]
        pd.testing.assert_frame_equal(*histories,rtol=1e-6,atol=1e-7)
    print("PASS nine reproduced training histories, validation records and test quality")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["saved","baseline","raw","reproduce","unchanged"])
    p.add_argument("project",type=Path)
    p.add_argument("work",type=Path)
    args=p.parse_args()
    root,work=args.project.resolve(strict=True),args.work.resolve(strict=True)
    require(not work.is_relative_to(root) and not root.is_relative_to(work),"Choose a separate verification directory")
    if args.stage=="saved":
        saved(root)
    elif args.stage=="baseline":
        hashes=manifest(root)
        with (work/"sha256.json").open("x") as out:
            json.dump(hashes,out,indent=2)
        print("SHA-256 files recorded:",len(hashes))
    elif args.stage=="raw":
        raw(root)
    elif args.stage=="reproduce":
        reproduce(root,work)
    else:
        before=json.loads((work/"sha256.json").read_text())
        after=manifest(root)
        changes=[k for k in before.keys()|after.keys() if before.get(k)!=after.get(k)]
        require(not changes,"Changed paths: "+str(changes))
        print("PASS all original file hashes and paths unchanged:",len(after))
