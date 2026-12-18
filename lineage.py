"""Independent raw-to-scaled replay of V1; read-only, CPU, no training."""
import hashlib
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def vectors(matrix):
    values=np.array(matrix,dtype=np.float32,copy=True,order="C")
    values[values==0]=0
    return [row.tobytes() for row in values]


def main():
    root=Path(sys.argv[1]).resolve(strict=True)
    if len(sys.argv)>2:
        archive=Path(sys.argv[2])
        with ZipFile(archive) as z:
            for entry in z.namelist():
                if not entry.endswith("/"):
                    actual=(root/entry).read_bytes()
                    if hashlib.sha256(actual).digest()!=hashlib.sha256(z.read(entry)).digest():
                        raise ValueError("Release mismatch: "+entry)
            print("Local previous release archive matched:", len(z.namelist()),"entries",flush=True)
    res=root/"results"
    audit=json.loads((res/"split_audit.json").read_text())
    rng=random.Random(42)
    pieces=[]
    for p in sorted((root/"data").rglob("*.csv")):
        pieces.append(pd.read_csv(p,skiprows=lambda n:n>0 and rng.random()>=0.005))
    sample=pd.concat(pieces,ignore_index=True)
    x=sample[audit["features"]].to_numpy(dtype="float32")
    y=(sample.label!="BenignTraffic").to_numpy(dtype="int8")
    if not np.isfinite(x).all():
        raise ValueError("The V1 sample previously contained no invalid features")
    # Independent equality test on raw float32 feature vectors, ignoring label.
    unique={}
    for i,key in enumerate(vectors(x)):
        if key in unique:
            if y[i]!=y[unique[key]]:
                raise ValueError("Conflicting raw binary labels")
        else:
            unique[key]=i
    idx=list(unique.values())
    print("Raw sampled rows:",len(y),"exact repeats:",len(y)-len(idx),"unique:",len(idx))
    del unique
    x=x[idx]
    y=y[idx]
    train,rest=train_test_split(np.arange(len(y)),test_size=0.30,stratify=y,random_state=42)
    val,test=train_test_split(rest,test_size=0.5,stratify=y[rest],random_state=42)
    groups=[set(train),set(val),set(test)]
    assert sum(map(len,groups))==len(set.union(*groups))==len(y)
    # Refit using a DataFrame in the original feature order. Float64 reductions
    # can differ at rounding level between C- and Fortran-contiguous layouts.
    df=pd.DataFrame(x,columns=audit["features"])
    scaler=StandardScaler().fit(df.iloc[train])
    stored=joblib.load(root/"models/scaler.joblib")
    for attr in ["mean_","var_","scale_"]:
        np.testing.assert_allclose(getattr(scaler,attr),getattr(stored,attr),rtol=1e-10,atol=1e-12)
    arrays={}
    for name,indices in [("train",train),("val",val),("test",test)]:
        with np.load(res/(name+".npz")) as data:
            np.testing.assert_array_equal(y[indices],data["y"])
            np.testing.assert_array_equal(stored.transform(df.iloc[indices]),data["x"])
            arrays[name]=vectors(data["x"])
    print("PASS raw features disjoint before scaling; train-only scaler reproduced; all mapped arrays match.")
    training=set(arrays["train"])
    validation=set(arrays["val"])
    print("Test rows matching training after scaling:",sum(k in training for k in arrays["test"]))
    print("Test rows matching training or validation after scaling:",sum(k in training or k in validation for k in arrays["test"]))


if __name__=="__main__":
    main()
