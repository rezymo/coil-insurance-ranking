"""Read the benchmark or build local features from session logs."""

import ast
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


def offer_summary(value):
    """Summarise a list once without retaining company codes.

    Args:
        value: A string containing a list of offer dictionaries.

    Returns:
        Number of valid offers, minimum, relative range, gap to second
        price, cheapest position and share of offers below list price.
    """
    try:
        items = ast.literal_eval(value)
        if not isinstance(items, list):
            raise ValueError
        quotes = []
        for item in items:
            price = float(item["cuttedPrice"])
            listed = float(item["offeredPrice"])
            position = float(item["row"])
            if (
                price > 0
                and listed > 0
                and position >= 0
                and np.isfinite(price + listed + position)
            ):
                quotes.append((price, position, price < listed))
    except (ValueError, SyntaxError, KeyError, TypeError, OverflowError):
        quotes = []
    if not quotes:
        return (0,) + (np.nan,) * 5
    quotes.sort()
    low = quotes[0][0]
    gap = quotes[1][0] / low - 1 if len(quotes) > 1 else np.nan
    return (
        len(quotes),
        low,
        quotes[-1][0] / low - 1,
        gap,
        quotes[0][1],
        sum(q[2] for q in quotes) / len(quotes),
    )


def sessions(folder):
    """Build session features and split at whole-day boundaries.

    Args:
        folder: Local directory containing the two confidential CSVs.

    Returns:
        Three chronological samples and aggregate quality checks.
    """
    fields = "created_at expire_date car_construct_year car_type car_brand coverage_value seen_content label".split()
    raw = pd.read_csv(folder / "user_compare_info.csv", usecols=fields)
    audit = {
        "Source rows": len(raw),
        "Repeated rows on allowed fields incl. label": raw.duplicated().sum(),
    }
    stamp = pd.to_datetime(raw.created_at, format="%Y/%m/%d, %H:%M")
    day = stamp.dt.normalize()
    expiry = pd.to_datetime(raw.expire_date, format="%Y/%m/%d", errors="coerce")
    codes, values = pd.factorize(raw.seen_content)
    cache = np.asarray(
        [offer_summary(value) for value in values] + [(0,) + (np.nan,) * 5],
        dtype="float32",
    )
    frame = pd.DataFrame(
        cache[codes],
        columns=[
            "offers",
            "lowest_price",
            "relative_range",
            "second_gap",
            "lowest_position",
            "reduced_share",
        ],
    )
    audit["No usable offers"] = (frame.offers == 0).sum()
    audit["Missing or invalid expiry"] = expiry.isna().sum()
    frame["days_to_expiry"] = (expiry - day).dt.days
    frame["year_code"] = raw.car_construct_year
    frame["coverage"] = raw.coverage_value
    frame["hour"] = stamp.dt.hour
    frame["weekday"] = stamp.dt.weekday
    days = np.sort(day.unique())
    train = day < days[-14]
    val = (day >= days[-14]) & (day < days[-7])
    for col in ["car_type", "car_brand"]:
        counts = raw.loc[train, col].value_counts(normalize=True)
        frame[col + "_frequency"] = raw[col].map(counts).fillna(0)
    frame["target"] = raw.label
    frame["day"] = day
    assert frame.target.isin([0, 1]).all() and len(days) > 14
    return frame[train], frame[val], frame[~(train | val)], audit


def groups(folder):
    """Compare aggregate outcomes using equal weight for each observed day.

    Args:
        folder: Local directory with daily arm totals.

    Returns:
        Pooled and day-standardised outcomes by arm.
    """
    data = pd.read_csv(
        folder / "ab_test_results.csv",
        usecols=[
            "RequestDate",
            "AB_group",
            "input_count",
            "output_count",
            "total_benefit",
        ],
    )
    assert (pd.crosstab(data.RequestDate, data.AB_group) == 1).all().all()
    assert (
        data.input_count.gt(0).all()
        and data.output_count.between(0, data.input_count).all()
    )
    data["rate"] = 100 * data.output_count / data.input_count
    data["unit"] = data.total_benefit / data.input_count
    arms = data.groupby("AB_group")
    totals = arms[["input_count", "output_count", "total_benefit"]].sum()
    return pd.DataFrame(
        {
            "Inputs": totals.input_count,
            "Pooled conversion (%)": 100 * totals.output_count / totals.input_count,
            "Mean daily conversion (%)": arms.rate.mean(),
            "Pooled benefit/input": totals.total_benefit / totals.input_count,
            "Mean daily benefit/input": arms.unit.mean(),
        }
    )
