"""
download_data.py — Download and extract EuroSAT dataset

EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use
and Land Cover Classification (Helber et al., 2019)
https://github.com/phelber/EuroSAT

Usage:
    python download_data.py
"""

import os
import urllib.request
import zipfile

DATA_DIR = "./data"
URL      = "https://madm.dfki.de/files/sentinel/EuroSAT.zip"
ZIP_PATH = os.path.join(DATA_DIR, "EuroSAT.zip")

os.makedirs(DATA_DIR, exist_ok=True)

def download_with_progress(url, dest):
    print(f"Downloading EuroSAT (~90MB) from:\n  {url}")
    def reporthook(block, block_size, total):
        downloaded = block * block_size
        if total > 0:
            pct = min(downloaded * 100 / total, 100)
            mb  = downloaded / 1e6
            print(f"\r  {pct:.1f}%  ({mb:.1f} MB)", end="", flush=True)
    urllib.request.urlretrieve(url, dest, reporthook)
    print()

if not os.path.exists(os.path.join(DATA_DIR, "EuroSAT")):
    if not os.path.exists(ZIP_PATH):
        download_with_progress(URL, ZIP_PATH)
    print("Extracting ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(DATA_DIR)
    os.remove(ZIP_PATH)
    print(f"Done. Dataset ready at {DATA_DIR}/EuroSAT/")
else:
    print("EuroSAT already downloaded.")
