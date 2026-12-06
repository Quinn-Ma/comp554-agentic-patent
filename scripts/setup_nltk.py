#!/usr/bin/env python3
"""Downloads the NLTK data the scoring agent needs into ./nltk_data (run once)."""
from pathlib import Path

import nltk

DATA_DIR = Path(__file__).resolve().parent.parent / "nltk_data"
PACKAGES = ["wordnet", "wordnet_ic", "averaged_perceptron_tagger_eng"]

for name in PACKAGES:
    if not nltk.download(name, download_dir=str(DATA_DIR), quiet=True):
        raise SystemExit(f"could not download NLTK package {name}")
print(f"NLTK data ready in {DATA_DIR}")
