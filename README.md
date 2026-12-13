# Explainable AI for Heartbeat Classification (SHAP)

Neural Networks & Deep Learning project — ECG heartbeat classification on the
**MIT-BIH Arrhythmia Database** with **Explainable AI (SHAP)**.

This folder is the *model + XAI* part of the project. It trains a real neural
network that separates the five AAMI EC57 beat classes and then explains the
model's decisions with SHAP, both globally and for single heartbeats.

The simple rule-based web uploader (`../heartbeat-classifier-app/index.html`)
stays as the **baseline**; this is the **proposed (learned) model**.

---

## The five classes (AAMI EC57)

| Class | Meaning |
|---|---|
| **N** | Normal beat |
| **S** | Supraventricular ectopic beat |
| **V** | Ventricular ectopic beat |
| **F** | Fusion beat |
| **Q** | Unknown / paced beat |

## Results (patient-disjoint test set)

| Class | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| N — Normal | 44462 | 0.953 | 0.874 | **0.912** |
| S — Supraventricular | 1836 | 0.371 | 0.339 | **0.355** |
| V — Ventricular | 3440 | 0.509 | 0.909 | **0.652** |
| F — Fusion | 388 | 0.070 | 0.464 | **0.122** |
| Q — Unknown / paced | 3883 | 0.367 | 0.267 | **0.309** |

| Metric | Value |
|---|---|
| Accuracy | 0.8115 |
| Macro F1 | 0.4699 |
| Majority-class baseline accuracy | 0.8232 |

> The majority baseline (always predicting "Normal") already reaches 0.82
> accuracy, so accuracy alone is misleading. The meaningful numbers are the
> **macro F1** and the **per-class recall**: the model finds 91% of ventricular
> and 46% of fusion beats, which the all-Normal baseline finds 0%.

---

## How it works

### 1. Features — what SHAP explains
**15 numbers per heartbeat** (`config.py`):

* **7 timing / morphology:** `pre_rr`, `post_rr`, `rr_ratio`, `rr_std`,
  `qrs_width`, `qrs_area`, `r_amplitude`
* **8 QRS-shape samples:** ECG amplitude at `±30 / ±60 / ±90 / ±120 ms`
  around the R peak (`shape_m120 … shape_p120`)

The shape samples are what let the model tell apart beats with different QRS
morphology (normal vs ventricular vs paced).

### 2. Data split — by patient, never by beat
Beats from one patient are highly correlated, so a beat-level random split
leaks information and inflates the score. We use the classical **inter-patient
split of de Chazal et al. (IEEE TBME 2004)**: 24 records for training, 24
different records for testing. The paced records are distributed so class **Q**
exists on both sides.

### 3. Model
A small CPU PyTorch MLP:

```
15 features -> Linear(64) -> ReLU -> Dropout(0.2)
            -> Linear(32) -> ReLU -> Dropout(0.2)
            -> Linear(5)
```

* **Class imbalance** handled with **square-root inverse-frequency class
  weights** (`WEIGHT_POWER = 0.5`, `MAX_CLASS_WEIGHT = 6.0`).
* **Early stopping** on a 10% validation slice. The test set is never touched
  during training.

### 4. XAI — SHAP
SHAP (KernelSHAP) gives **every feature a contribution value** for each
prediction. It is run in the **original physical units** (seconds, mV) so the
plots read `pre_rr = 0.45 s` instead of standard deviations.

* **Global** — mean |SHAP| overall and per class
* **Per-class beeswarm** — importance **and** direction
* **Local waterfall** — one explained heartbeat per class

---

## Project layout

```
heartbeat-xai/
├── config.py                    shared settings (paths, classes, features, split)
├── step1_download_data.py       download MIT-BIH (48 records) -> data/mitdb/
├── step2_build_dataset.py       extract 15 features per beat -> data/beats.csv
├── step3_train_model.py         train the MLP + figures
├── step4_explain_with_shap.py   run SHAP + XAI figures
├── Heartbeat_XAI_SHAP.ipynb     the XAI walkthrough notebook (pre-executed)
├── requirements.txt
├── data/                        datasets, model weights, metrics, SHAP values
└── figures/                     13 report-ready PNGs
```

## How to run

```bash
pip install -r requirements.txt

python step1_download_data.py      # ~73 MB download, skipped if data present
python step2_build_dataset.py      # builds data/beats.csv (109,398 beats)
python step3_train_model.py        # trains (~1 min CPU), writes metrics + figures
python step4_explain_with_shap.py  # SHAP, writes the XAI figures
```

Then open **`Heartbeat_XAI_SHAP.ipynb`** for the guided walkthrough (already
contains the outputs: data, results tables, and all SHAP figures).

> **Shortcut:** if `data/beats.csv`, `data/mlp_model.pt` and `figures/` are
> already present, you can skip straight to opening the notebook. `step1` is
> only needed if `data/mitdb/` is missing.

## Figures produced (`figures/`)

| File | Shows |
|---|---|
| `fig_confusion_matrix.png` | where the 5 classes get confused |
| `fig_training_curve.png` | loss / accuracy per epoch |
| `fig_shap_global_importance.png` | overall + per-class feature importance |
| `fig_shap_beeswarm_<CLASS>.png` | per-class importance **and** direction |
| `fig_shap_waterfall_<CLASS>.png` | one heartbeat explained, per class |

## What the explanations tell us

* **QRS-shape samples and `qrs_area` dominate** the global ranking — matching
  cardiology: ventricular, fusion and paced beats have a *wide, abnormal* QRS,
  while normal and supraventricular beats have a *narrow* QRS.
* **V and Q** are driven by the late QRS samples (`shape_p90`, `shape_p120`) —
  the model is measuring "how wide / how big is the QRS".
* **S** is driven by RR timing (`pre_rr`, `rr_std`) — correct, because a
  supraventricular ectopic beat is *premature*.
* **F (fusion)** is the hardest class: fusion beats literally mix a normal and
  a ventricular beat, so they overlap both (recall ok, precision low).
* A **paced (Q) vs ventricular (V)** mix-up remains; telling them apart needs
  the pacing spike, which is not in this feature set.

## Honest limitations

* Heavy class imbalance (N ≈ 83%) ⇒ report **macro F1 / per-class recall**, not
  accuracy.
* Only 15 hand-crafted features per beat. Published models using wavelet and
  higher-order features score higher — this project trades some accuracy for a
  **small, fully interpretable** feature set, which is what makes the SHAP
  explanations readable.
* SHAP (KernelSHAP) is an approximation and is computationally heavier than
  gradient methods (Grad-CAM / Integrated Gradients).

## Data source

MIT-BIH Arrhythmia Database — Moody & Mark, *IEEE Eng. Med. Biol. 20(3), 2001*.
PhysioNet: https://physionet.org/content/mitdb/1.0.0/

## References

1. de Chazal P., O'Dwyer M., Reilly R. B. *Automatic classification of
   heartbeats using ECG morphology and heartbeat interval features.* IEEE TBME,
   51(7), 2004.
2. Lundberg S., Lee S.-I. *A Unified Approach to Interpreting Model
   Predictions.* NeurIPS, 2017.
3. Moody G. B., Mark R. G. *The impact of the MIT-BIH Arrhythmia Database.*
   IEEE Eng. Med. Biol., 20(3), 2001.
4. ANSI/AAMI EC57:2012 — *Testing and reporting performance results of cardiac
   rhythm and ST-segment measurement algorithms.*
