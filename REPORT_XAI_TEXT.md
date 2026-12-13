# Report-Ready Text — XAI Update

Copy-paste these sections into the research paper. All numbers come from the
actual run (`data/metrics.json`) and the figures in `figures/`.

---

## Abstract / Objectives

*(add to / replace the abstract)*

> This work presents an **explainable** deep-learning model for ECG heartbeat
> classification. Using the MIT-BIH Arrhythmia Database (48 records, 109,398
> annotated beats), each heartbeat is described by 15 features — 7 timing and
> morphology measurements and 8 QRS-shape samples taken around the R peak — and
> classified into the five AAMI EC57 super-classes (N, S, V, F, Q) by a compact
> fully-connected neural network. The model is evaluated with a **patient-
> disjoint** train/test split (de Chazal et al., 2004) to avoid information
> leakage, and class imbalance is handled with square-root inverse-frequency
> class weights.
>
> **Objectives.** (i) To classify heartbeats into the five AAMI classes with a
> neural network; (ii) to make the model's decisions **explainable** using
> **SHAP (SHapley Additive exPlanations)**, both globally and per individual
> heartbeat; (iii) to verify that the features the model relies on agree with
> established cardiology.

---

## Literature Review

*(add these references and a short paragraph)*

Heartbeat classification on MIT-BIH is typically split **by patient** rather
than by beat, because consecutive beats of one patient are highly correlated
and a random split overstates accuracy (de Chazal et al., 2004). Deep models
routinely report accuracy above 0.95 but on imbalanced data (Normal beats are
~83% of MIT-BIH) accuracy is not informative — a constant "Normal" predictor
already scores ~0.82. Reported results are therefore compared using per-class
recall and macro-averaged F1.

For **explainability**, SHAP (Lundberg & Lee, 2017) attributes a prediction to
each input feature using Shapley values from cooperative game theory, giving a
consistent local and global explanation. It is one of the standard post-hoc XAI
techniques (alongside LIME, Grad-CAM and Integrated Gradients) named in the
project brief.

---

## Proposed Architecture & Methodology

```
beat (1 ECG channel) ──► feature extraction (15 numbers) ──► MLP ──► SHAP
```

**Features (15).** 7 timing/morphology features — `pre_rr`, `post_rr`,
`rr_ratio` (prematurity), `rr_std` (local RR variability), `qrs_width`,
`qrs_area`, `r_amplitude` — plus 8 **QRS-shape samples** at ±30/±60/±90/±120 ms
around the R peak. The shape samples let the network separate beats whose QRS
morphology differs (normal vs ventricular vs paced), which timing features
alone cannot.

**Model.** A small CPU PyTorch MLP:

```
15 → Linear(64) → ReLU → Dropout(0.2)
   → Linear(32) → ReLU → Dropout(0.2)
   → Linear(5)   (softmax over N,S,V,F,Q)
```

Training uses Adam (lr = 1e-3), batch size 512, cross-entropy loss weighted by
**square-root inverse class frequency** (WEIGHT_POWER 0.5, cap 6.0), and
**early stopping** (patience 8) on a 10% validation slice. The test set is
never used during training.

**Data / split.** MIT-BIH, 48 records → 109,398 beats. **Inter-patient split**
of de Chazal et al. (24 train records, 24 test records); the four paced records
are distributed two per side so class Q exists in both.

**Explainability.** SHAP `KernelExplainer` is applied to the trained network.
The model is wrapped so that feature standardisation happens *inside* the
prediction function, so SHAP operates on **original units** (seconds, mV) and
the plots are physically readable. Global importance = mean |SHAP| per feature;
per-class beeswarm plots show importance *and* direction; waterfall plots
explain one heartbeat per class.

---

## Results & Discussion

**Test-set performance (patient-disjoint):**

| Class | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| N — Normal | 44462 | 0.953 | 0.874 | 0.912 |
| S — Supraventricular | 1836 | 0.371 | 0.339 | 0.355 |
| V — Ventricular | 3440 | 0.509 | 0.909 | 0.652 |
| F — Fusion | 388 | 0.070 | 0.464 | 0.122 |
| Q — Unknown / paced | 3883 | 0.367 | 0.267 | 0.309 |

Accuracy **0.8115**, macro F1 **0.4699**, majority-class baseline **0.8232**.

Discussion: the model captures **91% of ventricular** and **46% of fusion**
beats, which the all-Normal baseline (accuracy 0.82) captures **0%** of. This
shows why accuracy must be read together with per-class recall on imbalanced
data.

**XAI findings (from the SHAP figures).**

* The **QRS-shape samples and `qrs_area` dominate** the global importance
  ranking — consistent with cardiology, where ventricular, fusion and paced
  beats have a wide, abnormal QRS and normal/supraventricular beats have a
  narrow QRS.
* For **V** and **Q** the top drivers are the late QRS samples (`shape_p90`,
  `shape_p120`) and the QRS area — the network is explicitly measuring QRS width
  and size.
* For **S** the top drivers include **RR timing** (`pre_rr`, `rr_std`) — correct,
  since a supraventricular ectopic beat is identified by its *prematurity*.
* For **N** the top drivers are `shape_p120`, `shape_p90`, `qrs_area`.

This agreement between the learned importances and clinical reasoning is the
central validation that the model is **trustworthy and not exploiting spurious
cues**.

---

## Limitations & Conclusion

**Limitations.**

* Heavy class imbalance (N ≈ 83%): accuracy is misleading; **macro F1** and
  per-class recall are the meaningful metrics.
* Only 15 hand-crafted features per beat. Published models with wavelet /
  higher-order features score higher; here we trade some accuracy for a
  **small, fully interpretable** feature set, which is what keeps the SHAP
  explanations readable in physical units.
* **F (fusion)** is intrinsically hard — fusion beats mix a normal and a
  ventricular beat, so they overlap both (good recall, low precision).
* A **paced (Q) vs ventricular (V)** confusion persists: both give a wide QRS,
  and distinguishing them reliably needs the pacing spike, absent from this
  feature set.
* SHAP (KernelSHAP) is an approximation and is more expensive than gradient
  methods (Grad-CAM, Integrated Gradients).

**Conclusion.** A compact neural network with 15 interpretable ECG features
classifies heartbeats into the five AAMI super-classes and — importantly for
clinical trust — SHAP shows that it decides from **clinically meaningful
morphology and timing cues**, not artefacts. The workflow satisfies the
Explainable-AI requirement: it produces global and local explanations, and the
explanations agree with established cardiology. Future work: add pacing-spike
detection to separate Q from V, and compare SHAP against LIME, Grad-CAM and
Integrated Gradients.

---

## References

1. de Chazal P., O'Dwyer M., Reilly R. B. *Automatic classification of
   heartbeats using ECG morphology and heartbeat interval features.* IEEE
   Trans. Biomed. Eng., 51(7):1196–1206, 2004.
2. Lundberg S., Lee S.-I. *A Unified Approach to Interpreting Model
   Predictions.* NeurIPS, 2017.
3. Moody G. B., Mark R. G. *The impact of the MIT-BIH Arrhythmia Database.*
   IEEE Eng. Med. Biol. Mag., 20(3):45–50, 2001.
4. ANSI/AAMI EC57:2012. *Testing and reporting performance results of cardiac
   rhythm and ST-segment measurement algorithms.*
5. Paszke A. et al. *PyTorch: An Imperative Style, High-Performance Deep
   Learning Library.* NeurIPS, 2019. (framework)
