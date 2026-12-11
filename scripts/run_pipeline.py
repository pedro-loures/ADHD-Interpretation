#!/usr/bin/env python3
"""Run the core ADHD-Interpretation pipeline (same steps as interpretation_application.ipynb)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import feature_selection as fs
import treatment
import treatment_and_evaluation as te


def main() -> None:
    features_exclude, treated_nitida = treatment.treat_commas()
    treated_nitida_socials = treatment.exclude_columns(features_exclude, treated_nitida)
    treated_nitida_socials = fs.select_especialist_questinaires(treated_nitida_socials)
    model_nan_0, model_nan_1 = te.evaluate_models(treated_nitida_socials)
    print(f"Rows: {len(treated_nitida_socials)}, features: {treated_nitida_socials.shape[1]}")
    print("EBM global explanations available via model_nan_0[0], model_nan_1[0]")
    try:
        important = fs.select_most_important_atributes(model_nan_0, standart_deviation=0.5)
        print(f"Top important attributes ({len(important)}):", important[:10])
    except AttributeError:
        print(
            "Note: select_most_important_atributes needs predict_and_contrib "
            "(older interpret); evaluate_models completed successfully."
        )


if __name__ == "__main__":
    main()
