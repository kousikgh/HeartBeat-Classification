"""
generate_samples.py
-------------------
Creates the sample CSV files used by the Heartbeat Classifier web app.

Run it any time you want to regenerate / change the sample data:

    python generate_samples.py

It writes these files into the ./samples folder:

  1. sample_ecg_500_beats.csv      -> 500 beats (92% normal, 6% PAC, 2% PVC)
                                      columns: time_s, amplitude
  2. sample_ecg_all_normal.csv     -> 250 beats, all normal rhythm
  3. sample_rr_intervals.csv       -> 150 beats already reduced to RR intervals
                                      columns: beat, rr_interval_s
  4. sample_ecg_frequent_pvc.csv   -> 400 beats, ~30% irregular (heavy ventricular)
  5. sample_ecg_frequent_pac.csv   -> 300 beats, ~15% irregular (supraventricular only)
"""

import csv
import math
import os
import random

FS = 250.0          # sampling rate of the generated ECG signal (Hz)
MU = 0.83           # mean RR interval in seconds (~72 bpm)
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def gauss(t, center, amp, sigma):
    return amp * math.exp(-0.5 * ((t - center) / sigma) ** 2)


def make_beat_types(n_normal, n_pac, n_pvc, rng):
    """Return a shuffled list of beat labels with no two premature beats adjacent."""
    types = ["N"] * n_normal + ["PAC"] * n_pac + ["PVC"] * n_pvc
    for _ in range(20000):
        rng.shuffle(types)
        ok = True
        for i in range(len(types) - 1):
            if types[i] in ("PAC", "PVC") and types[i + 1] in ("PAC", "PVC"):
                ok = False
                break
        if ok:
            return types
    return types


def make_beat_types_dense(n_normal, n_pac, n_pvc, rng):
    """Like make_beat_types, but works at a high premature-beat density.

    Premature labels are dropped into the gaps between normal beats (at most
    one per gap), which guarantees no two premature beats are ever adjacent.
    """
    n_prem = n_pac + n_pvc
    if n_prem == 0:
        return ["N"] * n_normal
    if n_prem > n_normal + 1:
        raise ValueError("not enough normal beats to separate the premature ones")

    slots = list(range(n_normal + 1))
    rng.shuffle(slots)
    chosen = sorted(slots[:n_prem])

    labels = ["PAC"] * n_pac + ["PVC"] * n_pvc
    rng.shuffle(labels)

    beats = ["N"] * n_normal
    for idx, lab in sorted(zip(chosen, labels), reverse=True):
        beats.insert(idx, lab)
    return beats


def rr_from_types(types, rng):
    """Build the RR interval (seconds) that precedes each beat."""
    n = len(types)
    rr = [MU + rng.gauss(0, 0.03) for _ in range(n)]
    i = 0
    while i < n:
        if types[i] in ("PAC", "PVC"):
            if types[i] == "PVC":
                short = MU * 0.52 * rng.uniform(0.96, 1.04)
                rr[i] = short
                if i + 1 < n:
                    rr[i + 1] = 2 * MU - short              # complete pause
            else:
                short = MU * 0.60 * rng.uniform(0.96, 1.04)
                rr[i] = short
                if i + 1 < n:
                    rr[i + 1] = 2 * MU - short - 0.20       # incomplete pause
            i += 2
        else:
            i += 1
    return rr


def synthesize(rr, types, rng):
    """Turn RR intervals + beat labels into a synthetic ECG waveform."""
    times = []
    t = 1.0
    for r in rr:
        t += r
        times.append(t)

    total = times[-1] + 2.0
    n = int(total * FS)
    sig = [0.0] * n

    def put(center, amp, sigma):
        lo = max(0, int((center - 5 * sigma) * FS))
        hi = min(n, int((center + 5 * sigma) * FS) + 1)
        for idx in range(lo, hi):
            sig[idx] += gauss(idx / FS, center, amp, sigma)

    for bt, ty in zip(times, types):
        if ty == "PVC":
            put(bt, 1.40, 0.030)          # wide QRS
            put(bt + 0.34, -0.28, 0.070)  # discordant T wave
        else:
            put(bt - 0.16, 0.12, 0.030)   # P wave
            put(bt, 1.00, 0.012)          # narrow QRS
            put(bt + 0.30, 0.22, 0.060)   # T wave

    # gentle baseline wander + measurement noise
    for i in range(n):
        sig[i] += 0.04 * math.sin(2 * math.pi * 0.25 * i / FS)
        sig[i] += rng.gauss(0, 0.006)

    return sig


def write_ecg_csv(path, sig):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "amplitude"])
        for i, v in enumerate(sig):
            w.writerow(["{:.4f}".format(i / FS), "{:.5f}".format(v)])


def write_rr_csv(path, rr, rng):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["beat", "rr_interval_s"])
        for i, v in enumerate(rr):
            w.writerow([i + 1, "{:.4f}".format(v)])


# ----------------------------------------------------------------------------
# build the three sample files
# ----------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1) 500 beats: 460 normal, 30 PAC, 10 PVC
    rng = random.Random(7)
    types = make_beat_types(460, 30, 10, rng)
    rr = rr_from_types(types, rng)
    sig = synthesize(rr, types, rng)
    write_ecg_csv(os.path.join(OUT_DIR, "sample_ecg_500_beats.csv"), sig)
    print("samples/sample_ecg_500_beats.csv  -> {} beats ({} N, {} PAC, {} PVC)".format(
        len(types), types.count("N"), types.count("PAC"), types.count("PVC")))

    # 2) 250 beats, all normal
    rng2 = random.Random(11)
    types2 = ["N"] * 250
    rr2 = rr_from_types(types2, rng2)
    sig2 = synthesize(rr2, types2, rng2)
    write_ecg_csv(os.path.join(OUT_DIR, "sample_ecg_all_normal.csv"), sig2)
    print("samples/sample_ecg_all_normal.csv -> {} beats (all normal)".format(len(types2)))

    # 3) 150 beats reduced to RR intervals only
    rng3 = random.Random(23)
    types3 = make_beat_types(142, 6, 2, rng3)
    rr3 = rr_from_types(types3, rng3)
    write_rr_csv(os.path.join(OUT_DIR, "sample_rr_intervals.csv"), rr3, rng3)
    print("samples/sample_rr_intervals.csv  -> {} beats ({} N, {} PAC, {} PVC)".format(
        len(types3), types3.count("N"), types3.count("PAC"), types3.count("PVC")))

    # 4) 400 beats with a heavy ventricular load -> red "many irregular beats" banner
    rng4 = random.Random(31)
    types4 = make_beat_types_dense(280, 60, 60, rng4)
    rr4 = rr_from_types(types4, rng4)
    sig4 = synthesize(rr4, types4, rng4)
    write_ecg_csv(os.path.join(OUT_DIR, "sample_ecg_frequent_pvc.csv"), sig4)
    print("samples/sample_ecg_frequent_pvc.csv -> {} beats ({} N, {} PAC, {} PVC)".format(
        len(types4), types4.count("N"), types4.count("PAC"), types4.count("PVC")))

    # 5) 300 beats, many supraventricular beats but no ventricular ones
    rng5 = random.Random(41)
    types5 = make_beat_types_dense(255, 45, 0, rng5)
    rr5 = rr_from_types(types5, rng5)
    sig5 = synthesize(rr5, types5, rng5)
    write_ecg_csv(os.path.join(OUT_DIR, "sample_ecg_frequent_pac.csv"), sig5)
    print("samples/sample_ecg_frequent_pac.csv -> {} beats ({} N, {} PAC, {} PVC)".format(
        len(types5), types5.count("N"), types5.count("PAC"), types5.count("PVC")))


if __name__ == "__main__":
    main()