"""
Full questionnaire pipeline for ADHD EBM classification.

Environment variables (optional):
  NITIDA_PATH       - path to nitida24dez2020_preprocessed.xlsx
  DATAPATH          - directory containing the NITIDA xlsx (default: shared drive path)
  SNAP_ADHD_PATH    - path to ADHD_SNAP.xlsx (SNAP-only notebook)
  TREATED_NITIDA_PATH - path to nitida_treated.csv (SNAP-only notebook)

Outputs are written to results/reviewer_outputs/{run_id}/R2-C1|R2-C2|R2-C3/
"""

import argparse
import json
from pathlib import Path

import feature_selection as fs
import pandas as pd
import preprocessing
import treatment_and_evaluation as te
from evaluation import confusion_matrix_dataframe
from output_paths import ReviewerOutputWriter, default_run_id, imputation_subdir


def _rel(run_dir: Path, path: Path) -> str:
    return str(path.relative_to(run_dir)).replace("\\", "/")


def _save_imputation_run(writer: ReviewerOutputWriter, nan_val: int, result: te.ModelEvaluationResult):
    sub = imputation_subdir(writer.run_id, nan_val)
    folder_name = sub.name

    metrics_path = sub / "metrics.json"
    metrics_payload = result.metrics.to_dict()
    metrics_payload["roc_auc"] = result.roc_auc
    metrics_payload["pr_auc"] = result.pr_auc
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    cm_path = sub / "confusion_matrix.csv"
    confusion_matrix_dataframe(result.metrics).to_csv(cm_path)

    if result.bootstrap_stats is not None:
        boot_path = sub / "bootstrap_f1.csv"
        pd.DataFrame({"f1": result.bootstrap_stats}).to_csv(boot_path, index=False)
        writer.register("R2-C3", f"R2-C3/{folder_name}/bootstrap_f1.csv")

    writer.register("R2-C3", f"R2-C3/{folder_name}/metrics.json")
    writer.register("R2-C3", f"R2-C3/{folder_name}/confusion_matrix.csv")
    writer.register("R2-C3", f"R2-C3/{folder_name}/roc_curve.png")
    writer.register("R2-C3", f"R2-C3/{folder_name}/pr_curve.png")

    return metrics_payload


def run_full_pipeline(
    binarize=False,
    imputation_values=None,
    seed=7,
    test_size=0.33,
    bootstrap_iterations=500,
    save_outputs=True,
    run_id=None,
    treated_csv=None,
):
    imputation_values = imputation_values or [0, -1]
    run_id = run_id or default_run_id(seed)

    params = {
        "binarize": binarize,
        "imputation_values": imputation_values,
        "seed": seed,
        "test_size": test_size,
        "bootstrap_iterations": bootstrap_iterations,
        "treated_csv": treated_csv,
    }

    writer = ReviewerOutputWriter(run_id, params) if save_outputs else None

    if treated_csv:
        treated = pd.read_csv(treated_csv)
        treated = fs.select_especialist_questinaires(treated)
    else:
        treated = preprocessing.run_preprocessing()

    # R2-C1: preprocessing summary
    if writer:
        r2c1 = writer.path("R2-C1", "preprocessing_summary.json")
        with r2c1.open("w", encoding="utf-8") as f:
            json.dump(te.preprocessing_summary(treated), f, indent=2)
        writer.register("R2-C1", "R2-C1/preprocessing_summary.json")

        if binarize:
            r2c1_bin = writer.path("R2-C1", "binarization_summary.json")
            with r2c1_bin.open("w", encoding="utf-8") as f:
                json.dump(te.binarization_summary(treated), f, indent=2)
            writer.register("R2-C1", "R2-C1/binarization_summary.json")

    result0, result1 = te.evaluate_models(
        treated,
        binarize=binarize,
        n_iterations=bootstrap_iterations,
        seed=seed,
        test_size=test_size,
        output_writer=writer,
    )

    metrics_by_nan = {}
    if writer:
        metrics_by_nan["nan0"] = _save_imputation_run(writer, 0, result0)
        metrics_by_nan["nan-1"] = _save_imputation_run(writer, -1, result1)

        comparison_path = writer.path("R2-C1", "imputation_comparison.json")
        with comparison_path.open("w", encoding="utf-8") as f:
            json.dump(metrics_by_nan, f, indent=2)
        writer.register("R2-C1", "R2-C1/imputation_comparison.json")

        comparison_r2c3 = writer.path("R2-C3", "metrics_comparison.json")
        with comparison_r2c3.open("w", encoding="utf-8") as f:
            json.dump(metrics_by_nan, f, indent=2)
        writer.register("R2-C3", "R2-C3/metrics_comparison.json")

        sample_path = writer.path("R2-C1", "treated_sample_nan0.csv")
        sample_cols = [c for c in treated.columns if c != "TDAH"][:10]
        treated[["TDAH", *sample_cols]].head(20).to_csv(sample_path, index=False)
        writer.register("R2-C1", "R2-C1/treated_sample_nan0.csv")

    # R2-C2: feature importance on primary run (NaN=0)
    feature_names = list(result0.train.columns)
    importance_df = fs.extract_feature_importance(result0.model, model_global=result0.model_global)
    interactions_df = fs.extract_top_interactions(
        result0.model, model_global=result0.model_global, top_n=10
    )
    selected = fs.select_most_important_attributes(
        result0.model,
        result0.train,
        feature_names,
        std_threshold=2,
        y_train=result0.y_train,
    )

    if writer:
        imp_path = writer.path("R2-C2", "feature_importance.csv")
        importance_df.to_csv(imp_path, index=False)
        writer.register("R2-C2", "R2-C2/feature_importance.csv")

        int_path = writer.path("R2-C2", "top_interactions.csv")
        interactions_df.to_csv(int_path, index=False)
        writer.register("R2-C2", "R2-C2/top_interactions.csv")

        sel_path = writer.path("R2-C2", "selected_features.csv")
        pd.DataFrame({"feature": selected}).to_csv(sel_path, index=False)
        writer.register("R2-C2", "R2-C2/selected_features.csv")

    manifest_path = writer.finalize() if writer else None

    return {
        "run_id": run_id,
        "run_dir": str(writer.run_dir) if writer else None,
        "manifest_path": str(manifest_path) if manifest_path else None,
        "result_nan0": result0,
        "result_nan_neg1": result1,
        "selected_features": selected,
        "top_interactions": interactions_df,
        "metrics_comparison": metrics_by_nan if writer else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Run full ADHD EBM pipeline")
    parser.add_argument("--binarize", action="store_true", help="Apply binarization before modeling")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--test-size", type=float, default=0.33)
    parser.add_argument("--bootstrap-iterations", type=int, default=500)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--no-save", action="store_true", help="Skip writing reviewer output artifacts")
    parser.add_argument(
        "--treated-csv",
        type=str,
        default=None,
        help="Skip raw NITIDA preprocessing; load an already-treated CSV with a TDAH column",
    )
    args = parser.parse_args()

    results = run_full_pipeline(
        binarize=args.binarize,
        seed=args.seed,
        test_size=args.test_size,
        bootstrap_iterations=args.bootstrap_iterations,
        save_outputs=not args.no_save,
        run_id=args.run_id,
        treated_csv=args.treated_csv,
    )

    print(f"\nPipeline complete. run_id={results['run_id']}")
    if results["manifest_path"]:
        print(f"Manifest: {results['manifest_path']}")
    m0 = results["result_nan0"].metrics
    print(f"NaN=0  F1={m0.f1:.2f} specificity={m0.specificity:.2f} ROC-AUC={results['result_nan0'].roc_auc:.3f}")
    m1 = results["result_nan_neg1"].metrics
    print(f"NaN=-1 F1={m1.f1:.2f} specificity={m1.specificity:.2f} ROC-AUC={results['result_nan_neg1'].roc_auc:.3f}")


if __name__ == "__main__":
    main()
