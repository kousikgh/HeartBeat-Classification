"""
STEP 3 -- Train a small neural network to classify heartbeats.

Input : data/beats.csv          (built by step 2)
Output: data/mlp_model.pt       trained model weights
        data/scaler.json        feature standardisation values
        data/metrics.json       accuracy / F1 / confusion matrix
        figures/fig_confusion_matrix.png
        figures/fig_training_curve.png

The split is by PATIENT (see config.py). Beats from the same patient never
appear in both train and test, otherwise the score would be meaningless.

Run:  python step3_train_model.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

SEED = 42
HIDDEN = (64, 32)
DROPOUT = 0.2
EPOCHS = 60
BATCH_SIZE = 512
LEARNING_RATE = 1e-3
PATIENCE = 8                 # early stopping
VAL_FRACTION = 0.10
WEIGHT_POWER = 0.5           # softens the inverse-frequency class weights
MAX_CLASS_WEIGHT = 6.0       # keeps the very rare classes from dominating


class BeatMLP(nn.Module):
    """A small fully-connected network: features -> 5 class scores."""

    def __init__(self, n_features, n_classes, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        layers = []
        prev = n_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def standardise(train_x, other_xs):
    """Fit mean/std on the training rows, then apply to every other set."""
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-8] = 1.0
    return (train_x - mean) / std, [((x - mean) / std) for x in other_xs], mean, std


def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = (len(y) / (n_classes * counts)) ** WEIGHT_POWER
    weights = np.clip(weights, 0.0, MAX_CLASS_WEIGHT)
    return torch.tensor(weights, dtype=torch.float32)


def plot_confusion(cm, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    labels = [C.CLASS_NAMES[c].split(" ")[0] for c in C.CLASSES]
    ax.set_xticks(range(len(C.CLASSES)), labels)
    ax.set_yticks(range(len(C.CLASSES)), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion matrix - patient-disjoint test set")

    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] == 0:
                continue
            share = 100.0 * cm[i, j] / total
            ax.text(j, i, "{}\n{:.2f}%".format(cm[i, j], share),
                    ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() * 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_curve(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=150)
    ax.plot(history["train_loss"], label="Train loss")
    ax.plot(history["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Training curve")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    C.ensure_dirs()
    set_seed(SEED)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

    if not os.path.exists(C.BEATS_CSV):
        print("Missing", C.BEATS_CSV, "- run step2_build_dataset.py first.")
        return

    df = pd.read_csv(C.BEATS_CSV, dtype={"record": str, "symbol": str, "label": str})
    print("Loaded {} beats from {} records".format(len(df), df["record"].nunique()))

    train_df = df[df["record"].isin(C.TRAIN_RECORDS)].reset_index(drop=True)
    test_df = df[df["record"].isin(C.TEST_RECORDS)].reset_index(drop=True)

    if len(train_df) == 0 or len(test_df) == 0:
        print("Train or test split is empty. Check TRAIN_RECORDS / TEST_RECORDS in config.py.")
        return

    print("Train beats: {} from {} records".format(len(train_df), train_df["record"].nunique()))
    print("Test  beats: {} from {} records".format(len(test_df), test_df["record"].nunique()))

    # Drop rows with a missing feature or a class the split does not contain.
    train_df = train_df.dropna(subset=C.FEATURE_NAMES).reset_index(drop=True)
    test_df = test_df.dropna(subset=C.FEATURE_NAMES).reset_index(drop=True)

    n_classes = len(C.CLASSES)
    label_to_idx = {c: i for i, c in enumerate(C.CLASSES)}

    train_df = train_df[train_df["label"].isin(C.CLASSES)].reset_index(drop=True)
    test_df = test_df[test_df["label"].isin(C.CLASSES)].reset_index(drop=True)
    y_train_all = train_df["label"].map(label_to_idx).to_numpy()
    y_test = test_df["label"].map(label_to_idx).to_numpy()

    # --- held-out validation slice, used only for early stopping -----------
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(train_df))
    n_val = max(1, int(len(train_df) * VAL_FRACTION))
    val_idx, fit_idx = idx[:n_val], idx[n_val:]

    x_all = train_df[C.FEATURE_NAMES].to_numpy(dtype=np.float64)
    x_fit, x_val = x_all[fit_idx], x_all[val_idx]
    y_fit, y_val = y_train_all[fit_idx], y_train_all[val_idx]
    x_test = test_df[C.FEATURE_NAMES].to_numpy(dtype=np.float64)

    x_fit_s, (x_val_s, x_test_s), mean, std = standardise(x_fit, [x_val, x_test])

    print()
    print("Training class counts (after split):")
    for i, c in enumerate(C.CLASSES):
        print("    {:>2} {:<28} {:>7}".format(c, C.CLASS_NAMES[c], int((y_fit == i).sum())))

    weights = class_weights(y_fit, n_classes)
    print("Class weights:", {c: round(float(w), 2) for c, w in zip(C.CLASSES, weights)})

    model = BeatMLP(len(C.FEATURE_NAMES), n_classes)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    x_fit_t = torch.tensor(x_fit_s, dtype=torch.float32)
    y_fit_t = torch.tensor(y_fit, dtype=torch.long)
    x_val_t = torch.tensor(x_val_s, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    epochs_without_gain = 0

    n = len(x_fit_t)
    print()
    print("Epochs: {}  batch size: {}  parameters: {}".format(
        EPOCHS, BATCH_SIZE, sum(p.numel() for p in model.parameters())))

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n)
        running = 0.0
        for start in range(0, n, BATCH_SIZE):
            batch = perm[start:start + BATCH_SIZE]
            optimiser.zero_grad()
            out = model(x_fit_t[batch])
            loss = loss_fn(out, y_fit_t[batch])
            loss.backward()
            optimiser.step()
            running += float(loss.item()) * len(batch)

        train_loss = running / n
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_val_t), y_val_t).item())

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        marker = ""
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_gain = 0
            marker = "  <- best"
        else:
            epochs_without_gain += 1

        print("  epoch {:>3}  train_loss={:.4f}  val_loss={:.4f}{}".format(
            epoch, train_loss, val_loss, marker))

        if epochs_without_gain >= PATIENCE:
            print("  early stopping at epoch {}".format(epoch))
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # --- evaluation on the patient-disjoint test set ----------------------
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x_test_s, dtype=torch.float32))
        y_pred = logits.argmax(dim=1).numpy()

    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_test, y_pred):
        cm[t, p] += 1

    accuracy = float((y_pred == y_test).mean())

    per_class = {}
    f1s = []
    for i, c in enumerate(C.CLASSES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_class[c] = {
            "name": C.CLASS_NAMES[c],
            "support": support,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    macro_f1 = float(np.mean(f1s))
    majority = float(np.bincount(y_test, minlength=n_classes).max() / len(y_test))

    print()
    print("=" * 62)
    print("RESULTS on the patient-disjoint test set")
    print("=" * 62)
    print("  Accuracy        : {:.4f}".format(accuracy))
    print("  Macro F1        : {:.4f}".format(macro_f1))
    print("  Majority-class  : {:.4f}  (what guessing the commonest beat scores)".format(majority))
    print()
    print("  {:<4} {:<30} {:>8} {:>9} {:>9} {:>7}".format(
        "cls", "name", "support", "prec", "recall", "f1"))
    for c in C.CLASSES:
        m = per_class[c]
        print("  {:<4} {:<30} {:>8} {:>9.3f} {:>9.3f} {:>7.3f}".format(
            c, m["name"], m["support"], m["precision"], m["recall"], m["f1"]))

    # --- save everything step 4 needs -------------------------------------
    torch.save({
        "state_dict": model.state_dict(),
        "n_features": len(C.FEATURE_NAMES),
        "hidden": list(HIDDEN),
        "dropout": DROPOUT,
        "classes": C.CLASSES,
        "feature_names": C.FEATURE_NAMES,
    }, C.MODEL_PATH)

    with open(C.SCALER_JSON, "w") as fh:
        json.dump({"mean": mean.tolist(), "std": std.tolist(),
                   "features": C.FEATURE_NAMES, "classes": C.CLASSES}, fh, indent=2)

    metrics = {
        "n_train_beats": int(len(fit_idx)),
        "n_val_beats": int(len(val_idx)),
        "n_test_beats": int(len(y_test)),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "majority_class_accuracy": round(majority, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_order": C.CLASSES,
    }
    with open(C.METRICS_JSON, "w") as fh:
        json.dump(metrics, fh, indent=2)

    plot_confusion(cm, os.path.join(C.FIG_DIR, "fig_confusion_matrix.png"))
    plot_curve(history, os.path.join(C.FIG_DIR, "fig_training_curve.png"))

    print()
    print("Saved model   ->", C.MODEL_PATH)
    print("Saved metrics ->", C.METRICS_JSON)
    print("Saved figures ->", C.FIG_DIR)
    print()
    print("Step 3 done. Next:  python step4_explain_with_shap.py")


if __name__ == "__main__":
    main()
