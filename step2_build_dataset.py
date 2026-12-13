"""
STEP 2 -- Turn the raw MIT-BIH signal into a table of labelled heartbeats.

For every annotated beat we measure 7 numbers (the "features") and store the
AAMI class it belongs to. The result is data/beats.csv with one row per beat.

Features per beat:
    pre_rr, post_rr, rr_ratio, rr_std   -> timing / rhythm
    qrs_width, qrs_area, r_amplitude    -> shape / morphology

Run:  python step2_build_dataset.py
"""

import os
import sys

import numpy as np
import pandas as pd
import wfdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

# Window used to look at the QRS complex, centred on the R peak.
QRS_HALF_WINDOW_S = 0.12
# A sample counts as "part of the QRS" once it rises above this fraction of
# the peak deviation from the local baseline.
QRS_THRESHOLD_FRAC = 0.15
# Safety clamp so a noisy stretch can never produce a silly width.
QRS_MAX_WIDTH_S = 0.20
# Number of RR intervals on each side used for the "local" statistics.
LOCAL_RR_HALF = 5


def qrs_shape(signal, fs, r):
    """Return (width_s, area_mVs, amplitude_mV, baseline_mV) for beat `r`."""
    half = int(round(QRS_HALF_WINDOW_S * fs))
    lo = max(0, r - half)
    hi = min(len(signal), r + half + 1)
    seg = np.asarray(signal[lo:hi], dtype=np.float64)
    if seg.size < 3:
        return 0.0, 0.0, 0.0, 0.0

    baseline = np.median(seg)
    dev = np.abs(seg - baseline)
    peak_idx = int(dev.argmax())
    peak = float(dev[peak_idx])
    if peak <= 0:
        return 0.0, 0.0, float(seg[peak_idx] - baseline), float(baseline)

    thresh = QRS_THRESHOLD_FRAC * peak
    max_samples = int(round(QRS_MAX_WIDTH_S * fs))

    left = peak_idx
    while left > 0 and dev[left - 1] > thresh and (peak_idx - left) < max_samples:
        left -= 1

    right = peak_idx
    while right < dev.size - 1 and dev[right + 1] > thresh and (right - peak_idx) < max_samples:
        right += 1

    width_s = (right - left + 1) / fs
    area_mVs = float(dev[left:right + 1].sum()) / fs
    amplitude_mV = float(seg[peak_idx] - baseline)
    return width_s, area_mVs, amplitude_mV, float(baseline)


def morph_samples(signal, fs, r, baseline):
    """ECG amplitude at fixed offsets from the R peak, baseline removed."""
    last = len(signal) - 1
    out = []
    for offset_ms in C.MORPH_OFFSETS_MS:
        idx = r + int(round(offset_ms / 1000.0 * fs))
        idx = min(max(idx, 0), last)
        out.append(float(signal[idx] - baseline))
    return out


def features_for_record(record_name):
    """Return a list of dicts, one per usable beat, for a single record."""
    path = os.path.join(C.MITDB_DIR, record_name)
    rec = wfdb.rdrecord(path, channels=[0])
    ann = wfdb.rdann(path, "atr")

    signal = np.asarray(rec.p_signal[:, 0], dtype=np.float64)
    fs = float(rec.fs)

    # Keep only annotation symbols that are real heartbeats in one of the
    # five AAMI classes. Symbols such as '+' or '~' are rhythm markers.
    peaks, symbols, labels = [], [], []
    for sample, symbol in zip(ann.sample, ann.symbol):
        aami = C.SYMBOL_TO_AAMI.get(symbol)
        if aami is None:
            continue
        peaks.append(int(sample))
        symbols.append(symbol)
        labels.append(aami)

    n = len(peaks)
    if n < 2 * LOCAL_RR_HALF + 3:
        return []

    # rr[j] is the interval between beat j and beat j+1.
    rr = np.array([(peaks[j + 1] - peaks[j]) / fs for j in range(n - 1)], dtype=np.float64)

    rows = []
    for i in range(1, n - 1):          # need a previous and a next beat
        lo = max(0, i - 1 - LOCAL_RR_HALF)
        hi = min(len(rr), i + LOCAL_RR_HALF)
        local = rr[lo:hi]
        local_median = float(np.median(local)) if local.size else float(rr[i - 1])
        local_std = float(np.std(local)) if local.size else 0.0

        pre_rr = float(rr[i - 1])
        post_rr = float(rr[i])
        width, area, amp, baseline = qrs_shape(signal, fs, peaks[i])

        row = {
            "record": record_name,
            "beat_index": i,
            "sample": peaks[i],
            "symbol": symbols[i],
            "label": labels[i],
            "pre_rr": pre_rr,
            "post_rr": post_rr,
            "rr_ratio": pre_rr / local_median if local_median > 0 else 1.0,
            "rr_std": local_std,
            "qrs_width": width,
            "qrs_area": area,
            "r_amplitude": amp,
        }
        for name, value in zip(C.MORPH_NAMES, morph_samples(signal, fs, peaks[i], baseline)):
            row[name] = value
        rows.append(row)
    return rows


def main():
    C.ensure_dirs()

    if not os.path.isdir(C.MITDB_DIR):
        print("No data found. Run step1_download_data.py first.")
        return

    records = sorted(f[:-4] for f in os.listdir(C.MITDB_DIR) if f.endswith(".dat"))
    if not records:
        print("No .dat files in", C.MITDB_DIR, "- run step1_download_data.py first.")
        return

    print("Extracting beat features from {} records ...".format(len(records)))
    all_rows = []
    stats = []

    for k, name in enumerate(records, 1):
        try:
            rows = features_for_record(name)
        except Exception as exc:                      # keep going if one record is odd
            print("  [{:>2}/{}] {}  SKIPPED ({})".format(k, len(records), name, exc))
            continue

        all_rows.extend(rows)
        counts = {c: 0 for c in C.CLASSES}
        for r in rows:
            counts[r["label"]] += 1
        stats.append(dict(record=name, total=len(rows), **counts))
        print("  [{:>2}/{}] {:>5} beats   N={:<5} S={:<4} V={:<4} F={:<4} Q={}".format(
            k, len(records), len(rows),
            counts["N"], counts["S"], counts["V"], counts["F"], counts["Q"]))

    df = pd.DataFrame(all_rows)
    df.to_csv(C.BEATS_CSV, index=False)
    pd.DataFrame(stats).to_csv(C.RECORD_STATS_CSV, index=False)

    print()
    print("Saved {} beats from {} records -> {}".format(len(df), df["record"].nunique(), C.BEATS_CSV))
    print()
    print("Overall class distribution:")
    for c in C.CLASSES:
        n = int((df["label"] == c).sum())
        pct = 100.0 * n / len(df) if len(df) else 0.0
        print("    {:>2} {:<28} {:>7}  ({:5.2f}%)".format(c, C.CLASS_NAMES[c], n, pct))

    print()
    print("Per-split distribution (this is what the model will see):")
    for split_name, recs in (("TRAIN", C.TRAIN_RECORDS), ("TEST", C.TEST_RECORDS)):
        sub = df[df["record"].isin(recs)]
        line = "    {:<5} {:>6} beats   ".format(split_name, len(sub))
        for c in C.CLASSES:
            line += "{}={}  ".format(c, int((sub["label"] == c).sum()))
        print(line)

    print()
    print("Step 2 done. Next:  python step3_train_model.py")


if __name__ == "__main__":
    main()
