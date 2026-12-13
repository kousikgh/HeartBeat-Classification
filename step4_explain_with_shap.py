"""
STEP 4 -- Explain the trained model with SHAP (this is the XAI part).

SHAP answers two questions:
  * GLOBAL  -> which features matter most, overall and per class?
  * LOCAL   -> for one single heartbeat, why did the model pick this class?

Important detail: SHAP is run in the ORIGINAL feature units (seconds, mV),
not the standardised ones. That way a beeswarm plot reads "pre_rr = 0.45 s"
instead of "pre_rr = -1.8 standard deviations".

Outputs (figures/):
    fig_shap_global_importance.png       mean |SHAP| overall and per class
    fig_shap_beeswarm_<CLASS>.png        per-class feature impact + direction
    fig_shap_waterfall_<CLASS>.png       one explained heartbeat per class
    shap_top_features.json               the top-3 drivers per class, as text

Run:  python step4_explain_with_shap.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

SEED = 42
BACKGROUND_PER_CLASS = 40     # background rows fed to the explainer
EXPLAIN_PER_CLASS = 150       # heartbeats explained per class
NSAMPLES = 600                # KernelSHAP sampling budget


def load_model():
    """Rebuild the network from step 3 and load its weights."""
    blob = torch.load(C.MODEL_PATH, weights_only=False)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from step3_train_model import BeatMLP

    model = BeatMLP(blob["n_features"], len(blob["classes"]),
                    tuple(blob["hidden"]), blob["dropout"])
    model.load_state_dict(blob["state_dict"])
    model.eval()

    with open(C.SCALER_JSON) as fh:
        scaler = json.load(fh)
    return model, np.array(scaler["mean"]), np.array(scaler["std"])


def as_class_list(sv, n_classes):
    """Normalise SHAP output across library versions into a list per class."""
    if isinstance(sv, list):
        return sv
    arr = np.asarray(sv)
    if arr.ndim == 3:                       # (samples, features, classes)
        return [arr[:, :, i] for i in range(arr.shape[2])]
    return [arr]


def stratified_sample(df, per_class, rng):
    """Take up to `per_class` random rows of each class."""
    parts = []
    for c in C.CLASSES:
        sub = df[df["label"] == c]
        if len(sub) == 0:
            continue
        take = min(len(sub), per_class)
        parts.append(sub.sample(n=take, random_state=int(rng.integers(1 << 31))))
    if not parts:
        return df.iloc[0:0]
    return pd.concat(parts).reset_index(drop=True)


def main():
    C.ensure_dirs()
    rng = np.random.default_rng(SEED)

    for path in (C.MODEL_PATH, C.SCALER_JSON, C.BEATS_CSV):
        if not os.path.exists(path):
            print("Missing", path)
            print("Run steps 2 and 3 first.")
            return

    model, mean, std = load_model()
    df = pd.read_csv(C.BEATS_CSV, dtype={"record": str, "symbol": str, "label": str})
    test_df = df[df["record"].isin(C.TEST_RECORDS)].dropna(subset=C.FEATURE_NAMES)

    print("Test beats available:", len(test_df))

    background_df = stratified_sample(test_df, BACKGROUND_PER_CLASS, rng)
    explain_df = stratified_sample(test_df, EXPLAIN_PER_CLASS, rng)

    x_background = background_df[C.FEATURE_NAMES].to_numpy(dtype=np.float64)
    x_explain = explain_df[C.FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_explain = explain_df["label"].to_numpy()

    print("Background rows :", len(x_background))
    print("Explained beats :", len(x_explain))
    for c in C.CLASSES:
        print("    {:>2} explained: {}".format(c, int((y_explain == c).sum())))

    # The model was trained on standardised features, so the predict function
    # standardises internally and SHAP sees the original units.
    def predict_proba(x_original):
        x_original = np.asarray(x_original, dtype=np.float64)
        scaled = (x_original - mean) / std
        with torch.no_grad():
            logits = model(torch.tensor(scaled, dtype=torch.float32))
            return torch.softmax(logits, dim=1).numpy()

    print()
    print("Running SHAP (KernelExplainer) ... this is the slow part.")
    explainer = shap.KernelExplainer(predict_proba, x_background)
    l1 = "num_features({})".format(len(C.FEATURE_NAMES))
    raw = explainer.shap_values(x_explain, nsamples=NSAMPLES, l1_reg=l1)
    sv = as_class_list(raw, len(C.CLASSES))

    for i, c in enumerate(C.CLASSES):
        print("    class {}: shap_values shape {}".format(c, np.asarray(sv[i]).shape))

    expected = explainer.expected_value
    expected = np.asarray(expected).ravel()

    sv_arr = np.stack([np.asarray(sv[i]) for i in range(len(C.CLASSES))], axis=-1)
    np.savez_compressed(
        C.SHAP_VALUES_NPZ,
        shap_values=sv_arr,
        x_explain=x_explain,
        y_explain=y_explain,
        expected_value=expected,
        feature_names=np.array(C.FEATURE_NAMES),
        classes=np.array(C.CLASSES),
    )

    # ---------------- 1. global importance ---------------------------------
    mean_abs = np.abs(sv_arr).mean(axis=(0, 2))             # overall
    per_class = np.abs(sv_arr).mean(axis=0)                 # (features, classes)

    order = np.argsort(mean_abs)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    axes[0].barh([C.FEATURE_NAMES[i] for i in order], mean_abs[order], color="#2f9e8f")
    axes[0].set_xlabel("mean |SHAP value|")
    axes[0].set_title("Overall feature importance")
    axes[0].grid(axis="x", alpha=0.3)

    n_feat = len(C.FEATURE_NAMES)
    ypos = np.arange(n_feat)
    width = 0.15
    colors = ["#4c9f70", "#e2b53e", "#e07b39", "#8b7cf6", "#7d8ea8"]
    for i, c in enumerate(C.CLASSES):
        axes[1].barh(ypos + (i - 2) * width, per_class[:, i], height=width,
                     label="{} ({})".format(c, C.CLASS_NAMES[c].split(" beat")[0]),
                     color=colors[i % len(colors)])
    axes[1].set_yticks(ypos, C.FEATURE_NAMES)
    axes[1].set_xlabel("mean |SHAP value|")
    axes[1].set_title("Importance per class")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(C.FIG_DIR, "fig_shap_global_importance.png"))
    plt.close(fig)

    # ---------------- 2. per-class beeswarm --------------------------------
    for i, c in enumerate(C.CLASSES):
        plt.figure(figsize=(9, 4.6), dpi=150)
        shap.summary_plot(np.asarray(sv[i]), x_explain,
                          feature_names=C.FEATURE_NAMES, show=False,
                          plot_type="dot", max_display=len(C.FEATURE_NAMES))
        plt.title("SHAP beeswarm - class {} ({})".format(c, C.CLASS_NAMES[c]), fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(C.FIG_DIR, "fig_shap_beeswarm_{}.png".format(c)))
        plt.close("all")

    # ---------------- 3. one explained heartbeat per class -----------------
    for i, c in enumerate(C.CLASSES):
        idxs = np.where(y_explain == c)[0]
        if len(idxs) == 0:
            continue
        pick = int(idxs[0])
        explanation = shap.Explanation(
            values=np.asarray(sv[i])[pick],
            base_values=float(expected[i]),
            data=x_explain[pick],
            feature_names=C.FEATURE_NAMES,
        )
        plt.figure(figsize=(9, 4.4), dpi=150)
        shap.plots.waterfall(explanation, max_display=len(C.FEATURE_NAMES), show=False)
        plt.title("Why this beat was predicted as {} ({})".format(c, C.CLASS_NAMES[c]),
                  fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(C.FIG_DIR, "fig_shap_waterfall_{}.png".format(c)))
        plt.close("all")

    # ---------------- 4. written interpretation ---------------------------
    top = {}
    for i, c in enumerate(C.CLASSES):
        ranked = np.argsort(per_class[:, i])[::-1]
        top[c] = [
            {
                "feature": C.FEATURE_NAMES[j],
                "description": C.FEATURE_DESCRIPTIONS[C.FEATURE_NAMES[j]],
                "mean_abs_shap": round(float(per_class[j, i]), 4),
            }
            for j in ranked[:3]
        ]

    with open(os.path.join(C.DATA_DIR, "shap_top_features.json"), "w") as fh:
        json.dump(top, fh, indent=2)

    print()
    print("=" * 66)
    print("TOP DRIVERS PER CLASS (from actual SHAP values)")
    print("=" * 66)
    for c in C.CLASSES:
        print("  class {} ({})".format(c, C.CLASS_NAMES[c]))
        for k, item in enumerate(top[c], 1):
            print("     {}. {:<12} mean|SHAP|={:.4f}   {}".format(
                k, item["feature"], item["mean_abs_shap"], item["description"]))
        print()

    print("Figures written to", C.FIG_DIR)
    print("Step 4 done. open the notebook for the full walkthrough.")


if __name__ == "__main__":
    main()
