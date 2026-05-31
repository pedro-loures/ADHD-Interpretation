import pandas as pd
import numpy as np


def select_especialist_questinaires(treated_nitida_socials):
    """Filter questionaires that require a specialist to apply."""
    ksads = treated_nitida_socials.filter(regex="KSADS").columns
    cars = treated_nitida_socials.filter(regex="CARS").columns
    return treated_nitida_socials.drop(ksads, axis=1).drop(cars, axis=1)


def _local_contribution_matrix(model, train_df, y_train=None):
    """Build per-sample contribution matrix using the current interpret local API."""
    if hasattr(model, "predict_and_contrib"):
        _, contributions = model.predict_and_contrib(train_df)
        return pd.DataFrame(contributions, columns=list(model.term_names_))

    if y_train is None:
        y_train = np.zeros(len(train_df))

    local_exp = model.explain_local(train_df, y_train)
    first = local_exp.data(0)
    names = first["names"]
    rows = []
    for i in range(len(train_df)):
        scores = local_exp.data(i)["scores"]
        rows.append(scores)
    return pd.DataFrame(rows, columns=names)


def select_most_important_attributes(model, train_df, feature_names, std_threshold=2, y_train=None):
    """
    Select important attributes based on EBM local contribution magnitudes.

    Uses std_threshold standard deviations above the mean absolute contribution.
    Interaction terms (containing ' x ') expand to their constituent main effects.
    """
    df_interpretations = _local_contribution_matrix(model, train_df, y_train=y_train)
    if feature_names and len(feature_names) == df_interpretations.shape[1]:
        df_interpretations.columns = feature_names

    mean_abs = df_interpretations.abs().mean()
    threshold = std_threshold * df_interpretations.abs().std()
    columns_selection = mean_abs.where(mean_abs > threshold).dropna().sort_values().index.tolist()

    expanded = []
    for feature in columns_selection:
        if " x " in feature:
            feature0, feature1 = feature.split(" x ")
            expanded.extend([feature0.strip(), feature1.strip()])
        else:
            expanded.append(feature)

    return list(dict.fromkeys(expanded))


def select_most_important_atributes(no_ksads_binarized, standart_deviation=2):
    """Backward-compatible wrapper for legacy notebook tuple format."""
    model = no_ksads_binarized[2]
    feature_names = no_ksads_binarized[1].feature_names
    train_df = no_ksads_binarized[3]
    return select_most_important_attributes(
        model, train_df, feature_names, std_threshold=standart_deviation
    )


def extract_feature_importance(model, model_global=None) -> pd.DataFrame:
    """Extract all main effects and interactions with EBM global importance scores."""
    if hasattr(model, "term_names_") and hasattr(model, "term_scores_"):
        names = list(model.term_names_)
        scores = list(model.term_scores_)
    elif model_global is not None:
        data = model_global.data()
        names = data.get("names", [])
        scores = data.get("scores", [])
    else:
        names, scores = [], []

    rows = []
    for name, score in zip(names, scores):
        score_arr = np.asarray(score)
        importance = float(np.max(np.abs(score_arr))) if score_arr.size else 0.0
        rows.append(
            {
                "feature": str(name),
                "importance": importance,
                "is_interaction": " x " in str(name),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def extract_top_interactions(model, model_global=None, top_n=10) -> pd.DataFrame:
    """Return top-N EBM interaction terms ranked by global importance."""
    importance = extract_feature_importance(model, model_global=model_global)
    interactions = importance[importance["is_interaction"]].head(top_n).reset_index(drop=True)
    return interactions
