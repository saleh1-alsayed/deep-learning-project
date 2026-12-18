# Tiny-NIDS

Mohammed Abdulaal and Saleh Alsayed · CS4085 Deep Learning · Effat University

[Watch the video demo](Tiny-NIDS%20Vid.mp4) · [Test results](results/test_summary.csv) · [Verification evidence](verification/evidence/)

An Effat University CS4085 Deep Learning project exploring a question: can a tiny neural network detect malicious IoT traffic more accurately if it learns from a larger teacher? On one held-out CICIoT2023 split, distillation improved macro F1 for all three training seeds. The student retained the baseline's 2,049 parameters.

## Models and results

All three models accept 46 standardized traffic features and output one sigmoid score. A score of at least 0.5 predicts malicious traffic. The hidden layers use ReLU.

| Model | Hidden layers | Training target | Test macro F1¹ | False positive rate¹ | Parameters | Export size (MB) | CPU latency (ms)¹ |
|---|---|---|---:|---:|---:|---:|---:|
| M0 baseline | 32, 16 | True label | 0.9183 ± 0.0023 | 14.02% ± 2.08% | 2,049 | 0.0266 | 0.2020 ± 0.0008 |
| M1 teacher | 128, 64, 32 | True label | 0.9249 ± 0.0020 | 10.81% ± 1.05% | 16,385 | 0.0874 | 0.2153 ± 0.0012 |
| M2 student | 32, 16 | Equal weights on label and same-seed teacher probability | 0.9207 ± 0.0025 | 11.96% ± 1.62% | 2,049 | 0.0266 | 0.2007 ± 0.0015 |

¹ Mean ± sample standard deviation across seeds 42, 123 and 2026. Latency is the median of 1,000 timed single-row calls per trained model after 30 warm-ups, using preprocessed float32 inputs on an Intel Core i7-1355U CPU. Export sizes describe standalone Keras files in decimal MB.

**Quality hypothesis and ablation.** M0 is the student architecture trained without distillation. M2 improved mean macro F1 by 0.0024 and reduced false alarms, while the mean missed-attack rate rose from 0.46% to 0.50%. **Cost hypothesis.** M2 used 87.5% fewer parameters than M1 and had a smaller export and lower measured latency. M1 achieved the highest macro F1.

The measured means, standard deviations, paired seed comparisons, and individual confusion matrix counts are available in [test_summary.csv](results/test_summary.csv), [test_ablation.csv](results/test_ablation.csv), and [test_runs.csv](results/test_runs.csv).

![Confusion matrices on the held-out test split for seed 42](figures/test_confusion_seed42.png)

## Data and scope

Download the CICIoT2023 **CSV feature files** from the [University of New Brunswick dataset page](https://www.unb.ca/cic/datasets/iotdataset-2023.html). Place the extracted CSVs under a local `data/` folder beside `Tiny_NIDS.py`. The experiment used 169 files with 46,686,579 rows. BenignTraffic maps to 0 and the 33 known attack labels map to 1.

Preparation samples each row with probability 0.005 using a fixed seed and sorted file paths. Of 233,450 sampled rows, 8,642 were duplicate copies at float32 precision. The remaining 224,808 unique inputs were stratified by binary label into 157,365 training rows, 33,721 validation rows and 33,722 test rows. The scaler was fitted on training rows. All nine runs share the same split. Reproducing the exact sample requires the same CSV partitioning, filenames and row order.

Capture or session identifiers could not be verified in these CSVs. Related packet windows can occur in different splits. These results measure held-out row performance on CICIoT2023. Generalization to new captures, networks and devices requires further evaluation.

## Run on Windows with PowerShell

Open a terminal in the repository root. The original experiment used Python 3.12.10 and TensorFlow 2.22.0 on CPU. For a fresh environment:

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
```

Run the following commands in that same terminal. Inspect the source files, then prepare the split once:

```powershell
& $python Tiny_NIDS.py inspect
& $python Tiny_NIDS.py prepare
```

Train the three models for each seed. M2 loads the corresponding M1 checkpoint and learns at temperature 1. Early stopping monitors validation loss, with a maximum of 20 epochs and batch size 512.

```powershell
foreach ($seed in 42, 123, 2026) {
    foreach ($script in "M0.py", "M1.py", "M2.py") {
        & $python $script --seed $seed
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $script at seed $seed" }
    }
}
```

Evaluate all checkpoints, export the inference models, then run the student on one held-out example of each class:

```powershell
& $python evaluate.py
& $python demo_predict.py
```

The demo prints the malicious score, prediction and true class. Preparation generates the scaler and split arrays locally. Training and evaluation write to `models/`, `results/` and `figures/`. Rerunning the experiments refreshes the corresponding result files. CPU timings vary by machine.

## References and AI assistance

- Neto et al. (2023). *CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment*. [Dataset paper](https://doi.org/10.3390/s23135941).
- Hinton, Vinyals and Dean (2015). *Distilling the Knowledge in a Neural Network*. [Distillation paper](https://arxiv.org/abs/1503.02531).

ChatGPT/Codex assisted with implementation, experiment execution, analysis and preparation of this README.


## Reproducibility checks

The original V1 replay reproduced all nine sets of inference weights in the same environment. The [comparison](verification/evidence/reproduction_delta.csv) gives fresh minus original values. CPU timings vary.

After standardization, 145 test rows matched training inputs exactly and 179 matched training or validation inputs. Excluding the latter in memory changed mean macro F1 by about 0.0011 percentage points or less per model. See the [sensitivity analysis](verification/evidence/weights.txt). This check does not establish capture independence.

Run the following after preparing, training and evaluating locally in a fresh checkout. The scripts need locally generated splits and models. The raw check also needs the original CSVs. Use only trusted, locally generated model and scaler files.

~~~powershell
$root = (Get-Location).Path
$work = Join-Path $env:TEMP ("TinyNIDS-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $work | Out-Null
& $python -B verification/verify_v1.py saved $root $work
& $python -B verification/verify_v1.py raw $root $work
& $python -B verification/lineage.py $root
& $python -B verification/sensitivity.py $root
~~~

For an optional second training run in the separate temporary folder, run the following in the same terminal.

~~~powershell
& $python -B verification/verify_v1.py reproduce $root $work
~~~
