import json
from dataclasses import dataclass
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import static_defines as sd
from evaluation import (
    bootstrap_f1,
    compute_classification_metrics,
    plot_pr_curve,
    plot_roc_curve,
    print_classification_metrics,
)
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.model_selection import train_test_split


plt.rcParams["figure.figsize"] = [10, 5]


def _normalize_target(series: pd.Series) -> pd.Series:
    """Ensure binary ADHD target is encoded as 0/1 (handles cached CSVs using 1/2)."""
    normalized = series.copy()
    unique = set(normalized.dropna().unique())
    if unique == {1, 2}:
        normalized = normalized - 1
    return normalized.astype(int)


@dataclass
class ModelEvaluationResult:
    model_global: object
    model_local: object
    model: ExplainableBoostingClassifier
    train: pd.DataFrame
    test: pd.DataFrame
    predictions: np.ndarray
    y_test: pd.Series
    y_train: pd.Series
    metrics: object
    roc_auc: float
    pr_auc: float
    bootstrap_stats: Optional[np.ndarray] = None


def treat_data(
    file,
    nan=-1,
    save=False,
    name=None,
    re=True,
    seed=7,
    test_size=0.33,
    bin=False,
):
    """Treat missing data and divide database into train and test sets."""
    if not name:
        if bin:
            name = sd.TREATED + "data_tratados_" + str(abs(nan)) + "_bin.csv"
        else:
            name = sd.TREATED + "data_tratados_" + str(abs(nan)) + ".csv"
    else:
        name = sd.TREATED + name

    ordinals = []
    for item in sd.ORDINALS:
        ordinals = [*ordinals, *file.filter(regex=item).columns]
    ordinals = file.nunique().where(file.nunique() < 11).dropna().copy().index
    ordinals = [c for c in ordinals if c != "TDAH"]

    treated_database = file.copy()
    if nan == 0:
        for item in ordinals:
            if item in treated_database.columns:
                treated_database[item] += 1
    treated_database = treated_database.fillna(nan)

    adhd = _normalize_target(treated_database["TDAH"])
    if save:
        treated_database.to_csv(name)
    treated_database = treated_database.drop("TDAH", axis=1)

    if not re:
        return treated_database, adhd

    data_train, data_test, adhd_train, adhd_test = train_test_split(
        treated_database.astype("float64"),
        adhd,
        test_size=test_size,
        random_state=seed,
    )
    return data_train, data_test, adhd_train, adhd_test


def binarize_values(dataframe, drop="QSD.severidade"):
    """
    Binarize Likert-style columns (scores >= 1 become present).
    Preserves continuous columns with more than 10 unique values.
    """
    df = dataframe.drop(list(dataframe.filter(regex=drop)), axis=1).copy()

    valor0 = df.min().where(df.min() == 0).dropna().copy()
    valor1 = df.min().where(df.min() > 0).dropna().copy()
    nunique_less10 = df.nunique().where(df.nunique() < 11).dropna().copy()
    nunique_more10 = df.nunique().where(df.nunique() > 11).dropna().copy()

    colunas1 = valor1.index.intersection(nunique_less10.index)
    colunas0 = valor0.index.intersection(nunique_less10.index).append(colunas1)

    df[colunas1] = df[colunas1] - 1
    df[colunas0] = df[colunas0].where(((df[colunas0] < 1) | (pd.isna(df[colunas0]))), 1)

    return df.drop(nunique_more10.index, axis=1)


def binarization_summary(dataframe) -> dict:
    """Summarize binarized columns for R2-C1 output."""
    binarized = binarize_values(dataframe)
    feature_cols = [c for c in binarized.columns if c != "TDAH"]
    counts = {}
    for col in feature_cols:
        vc = binarized[col].value_counts(dropna=False).to_dict()
        counts[col] = {str(k): int(v) for k, v in vc.items()}
    return {
        "n_columns_binarized": len(feature_cols),
        "value_counts_per_column": counts,
    }


def preprocessing_summary(dataframe) -> dict:
    """Summarize dataset before imputation for R2-C1 output."""
    feature_cols = [c for c in dataframe.columns if c != "TDAH"]
    n_cells = dataframe[feature_cols].size
    n_missing = int(dataframe[feature_cols].isna().sum().sum())
    return {
        "n_rows": int(len(dataframe)),
        "n_features": len(feature_cols),
        "pct_missing": round(100.0 * n_missing / n_cells, 2) if n_cells else 0.0,
        "adhd_prevalence": round(float(dataframe["TDAH"].mean()), 4),
    }


def _create_model(model_str: str) -> ExplainableBoostingClassifier:
    if model_str != "EBM":
        raise ValueError(f"Unsupported model {model_str!r}. Only 'EBM' is implemented.")
    return ExplainableBoostingClassifier()


def evaluate_model(
    data,
    nan,
    model_str,
    classification_str,
    target="TDAH",
    save=False,
    seed=7,
    test_size=0.33,
    bin=False,
    name=None,
    roc_save_path=None,
    pr_save_path=None,
    bootstrap_iterations=0,
    bootstrap_seed=None,
):
    """
    Train EBM, evaluate metrics, and optionally save ROC/PR curves.

    Returns ModelEvaluationResult.
    """
    train, test, train_adhd, test_adhd = treat_data(
        data, nan, save=save, seed=seed, test_size=test_size, bin=bin, name=name
    )

    model = _create_model(model_str)
    model.fit(train, train_adhd)
    predictions = model.predict(test)

    metrics = compute_classification_metrics(test_adhd, predictions)
    print(model_str + classification_str + " are:")
    print_classification_metrics(metrics)

    roc_auc = plot_roc_curve(model, test, test_adhd, save_path=roc_save_path)
    pr_auc = plot_pr_curve(model, test, test_adhd, save_path=pr_save_path)

    bootstrap_stats = None
    if bootstrap_iterations > 0:
        bootstrap_stats = bootstrap_f1(
            predictions, test_adhd, n_iterations=bootstrap_iterations, seed=bootstrap_seed
        )

    model_global = model.explain_global()
    model_local = model.explain_local(test, test_adhd)

    return ModelEvaluationResult(
        model_global=model_global,
        model_local=model_local,
        model=model,
        train=train,
        test=test,
        predictions=predictions,
        y_test=test_adhd,
        y_train=train_adhd,
        metrics=metrics,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        bootstrap_stats=bootstrap_stats,
    )


def evaluate_models(
    treated_data,
    target="TDAH",
    model="EBM",
    save=False,
    name=None,
    binarize=False,
    n_iterations=500,
    seed=7,
    test_size=0.33,
    output_writer=None,
):
    """
    Run evaluation for NaN=0 and NaN=-1 imputation strategies.

    Returns (result_nan0, result_nan_neg1) as ModelEvaluationResult tuples.
    """
    if binarize:
        copy_treated_data = binarize_values(treated_data).copy()
    else:
        copy_treated_data = treated_data.copy()

    def _paths(nan_val):
        if output_writer is None:
            return None, None
        from output_paths import imputation_subdir

        sub = imputation_subdir(output_writer.run_id, nan_val)
        return sub / "roc_curve.png", sub / "pr_curve.png"

    roc0, pr0 = _paths(0)
    result0 = evaluate_model(
        copy_treated_data,
        0,
        model,
        " with 0 as Nan ",
        save=save,
        bin=binarize,
        name=name,
        seed=seed,
        test_size=test_size,
        roc_save_path=str(roc0) if roc0 else None,
        pr_save_path=str(pr0) if pr0 else None,
        bootstrap_iterations=n_iterations,
        bootstrap_seed=seed,
    )
    if output_writer is not None:
        output_writer.register("R2-C3", "R2-C3/nan0/roc_curve.png")
        output_writer.register("R2-C3", "R2-C3/nan0/pr_curve.png")
    print("-" * 71)

    roc1, pr1 = _paths(-1)
    result1 = evaluate_model(
        copy_treated_data,
        -1,
        model,
        " with -1 as Nan ",
        save=save,
        bin=binarize,
        name=name,
        seed=seed,
        test_size=test_size,
        roc_save_path=str(roc1) if roc1 else None,
        pr_save_path=str(pr1) if pr1 else None,
        bootstrap_iterations=n_iterations,
        bootstrap_seed=seed,
    )
    if output_writer is not None:
        output_writer.register("R2-C3", "R2-C3/nan-1/roc_curve.png")
        output_writer.register("R2-C3", "R2-C3/nan-1/pr_curve.png")
    print("-" * 71)

    return result0, result1


# Backward-compatible bootstrap alias
def bootstrap(predictions, test_adhd, n_iterations=100, nan=0, OHE=True):
    return bootstrap_f1(predictions, test_adhd, n_iterations=n_iterations)


# Backward-compatible OHEDatabase import path
from preprocessing import OHEDatabase  # noqa: E402, F401
