"""Compare ranking rules at the same review budget."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectPercentile, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def candidates():
    """Construct independent pipelines for validation.

    Returns:
        Named models, including a nested univariate selection step.
    """
    return {
        "Prior": DummyClassifier(strategy="prior"),
        "Logistic": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=0.1),
        ),
        "Half features": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            VarianceThreshold(),
            SelectPercentile(f_classif, percentile=50),
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=0.1),
        ),
        "Forest": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestClassifier(
                n_estimators=100,
                min_samples_leaf=15,
                max_depth=12,
                n_jobs=2,
                random_state=42,
            ),
        ),
        "Boosting": HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=12,
            learning_rate=0.06,
            l2_regularization=2,
            early_stopping=False,
            random_state=42,
        ),
    }


def shortlist(probabilities):
    """Choose one eighth of records with random but repeatable tie breaks.

    Args:
        probabilities: Positive class scores.

    Returns:
        Boolean review mask with exactly floor(n / 8) selections.
    """
    tie = np.random.default_rng(42).random(len(probabilities))
    order = np.lexsort((tie, -np.asarray(probabilities)))
    mask = np.zeros(len(order), dtype=bool)
    mask[order[: len(order) // 8]] = True
    return mask


def metrics(y, p):
    """Score ranking, probability quality and review yield.

    Args:
        y: Binary labels.
        p: Predicted probabilities.

    Returns:
        Comparable metrics for one sample.
    """
    y = np.asarray(y)
    picked = shortlist(p)
    return {
        "AP": average_precision_score(y, p),
        "ROC AUC": roc_auc_score(y, p),
        "Brier": brier_score_loss(y, p),
        "Hits": int(y[picked].sum()),
        "Precision (%)": 100 * y[picked].mean(),
        "Recall (%)": 100 * y[picked].sum() / y.sum(),
        "Lift": y[picked].mean() / y.mean(),
    }


def fit_candidates(train, val, columns):
    """Select the highest validation AP, before touching test outcomes.

    Args:
        train: Training frame.
        val: Validation frame.
        columns: Input names without labels or dates.

    Returns:
        Fitted pipelines, ordered scores and the selected model name.
    """
    models = candidates()
    scores = {}
    for name, model in models.items():
        model.fit(train[columns], train.target)
        scores[name] = metrics(val.target, model.predict_proba(val[columns])[:, 1])
    table = pd.DataFrame(scores).T.sort_values("AP", ascending=False)
    return models, table, table.index[0]


def uncertainty(test, p):
    """Resample test rows or whole days with the fitted model held fixed.

    Args:
        test: Labelled evaluation frame.
        p: Fixed probabilities in row order.

    Returns:
        Percentile interval for shortlist precision minus population share.
    """
    rng = np.random.default_rng(21)
    days = list(test.groupby("day").indices.values()) if "day" in test else []
    y = test.target.to_numpy()
    gaps = []
    for repeat in range(500):
        if days:
            rows = np.concatenate(
                [days[i] for i in rng.integers(len(days), size=len(days))]
            )
        else:
            rows = rng.integers(len(y), size=len(y))
        gaps.append(100 * (y[rows][shortlist(p[rows])].mean() - y[rows].mean()))
    return np.percentile(gaps, [2.5, 97.5])
