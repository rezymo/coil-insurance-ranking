"""Load the public COIL 2000 benchmark."""

import hashlib
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def benchmark():
    """Load the official split and reserve validation rows inside training.

    Returns:
        Train, validation and test frames followed by a data audit.
    """
    path = Path("data/raw/coil.zip")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        url = "https://archive.ics.uci.edu/static/public/125/insurance+company+benchmark+coil+2000.zip"
        with urlopen(url, timeout=90) as response:
            blob = response.read()
    else:
        blob = path.read_bytes()
    if (
        hashlib.sha256(blob).hexdigest()
        != "f5b5b1be439e0d8a058628d5a06e2851300dfa5be5fae968403907fb2e770720"
    ):
        raise ValueError("Unexpected archive. Check the UCI version before use.")
    if not path.exists():
        path.write_bytes(blob)
    with ZipFile(path) as archive:
        names = [
            line.split()[1]
            for line in archive.read("dictionary.txt").decode("latin1").splitlines()
            if line.split() and line.split()[0].isdigit()
        ][:86]
        assert names[-1] == "CARAVAN"
        names[-1] = "target"
        train = pd.read_csv(
            archive.open("ticdata2000.txt"), sep="\t", names=names, dtype="int16"
        )
        test = pd.read_csv(
            archive.open("ticeval2000.txt"), sep="\t", names=names[:-1], dtype="int16"
        )
        test["target"] = pd.read_csv(archive.open("tictgts2000.txt"), header=None)[0]
    assert train.shape == (5822, 86) and test.shape == (4000, 86)
    audit = {
        "Training rows": len(train),
        "Repeated training profiles incl. label": train.duplicated().sum(),
        "Missing training cells": train.isna().sum().sum(),
    }
    for frame in (train, test):
        policies = frame.iloc[:, 64:85]
        frame["product_count"] = (policies > 0).sum(axis=1)
        frame["policy_count"] = policies.sum(axis=1)
        # Two nominal area codes have no natural order.
        frame.drop(columns=["MOSTYPE", "MOSHOOFD"], inplace=True)
    fit, val = train_test_split(
        train, test_size=0.25, random_state=42, stratify=train.target
    )
    return fit, val, test, audit
