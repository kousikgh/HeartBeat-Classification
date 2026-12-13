"""
STEP 1 -- Download the MIT-BIH Arrhythmia Database.

Downloads one 73 MB zip from PhysioNet and unpacks it into data/mitdb/.
The folder then contains 48 records; each record is a .dat (signal),
.hea (header) and .atr (beat annotations) file.

Safe to run twice: it skips the download if the data is already there.

Run:  python step1_download_data.py
"""

import os
import sys
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C


def human(nbytes):
    return "{:.1f} MB".format(nbytes / 1024 / 1024)


def report(block_num, block_size, total_size):
    """Progress printer used by urlretrieve."""
    done = block_num * block_size
    if total_size > 0:
        pct = min(100.0, done * 100.0 / total_size)
        sys.stdout.write("\r  downloading ... {:5.1f}%  ({})".format(pct, human(min(done, total_size))))
    else:
        sys.stdout.write("\r  downloading ... {}".format(human(done)))
    sys.stdout.flush()


def main():
    C.ensure_dirs()

    zip_path = os.path.join(C.DATA_DIR, "mitdb.zip")
    expected = os.path.join(C.MITDB_DIR, "100.dat")

    if os.path.exists(expected):
        n = len([f for f in os.listdir(C.MITDB_DIR) if f.endswith(".dat")])
        print("Data already present: {} records in {}".format(n, C.MITDB_DIR))
        print("Delete that folder if you want to download again.")
        return

    print("Downloading the MIT-BIH Arrhythmia Database")
    print("  from:", C.DATASET_URL)
    urllib.request.urlretrieve(C.DATASET_URL, zip_path, reporthook=report)
    print()
    print("  saved:", zip_path, "(" + human(os.path.getsize(zip_path)) + ")")

    print("Extracting ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(C.DATA_DIR)

    # The zip contains a single top-level folder with a long name.
    extracted = [
        d for d in os.listdir(C.DATA_DIR)
        if os.path.isdir(os.path.join(C.DATA_DIR, d)) and d != "mitdb"
    ]
    if extracted and not os.path.exists(expected):
        inner = os.path.join(C.DATA_DIR, extracted[0])
        os.rename(inner, C.MITDB_DIR)

    records = sorted(f[:-4] for f in os.listdir(C.MITDB_DIR) if f.endswith(".dat"))
    print("  records found:", len(records))
    print("  first 10:", ", ".join(records[:10]))
    print()
    print("Step 1 done. Next:  python step2_build_dataset.py")


if __name__ == "__main__":
    main()
