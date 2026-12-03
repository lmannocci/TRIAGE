import glob
import os
import re
from typing import Dict, Optional

import numpy as np
import pandas as pd

from utils.checkpoint.checkpoint import Checkpoint
from utils.common_variables import av_datasets, dtype
from utils.directory_manager.directory_manager import DirectoryManager
from utils.log_manager.log_manager import LogManager


absolute_path = os.path.dirname(__file__)
results_path = os.path.join(absolute_path, f"..{os.sep}results{os.sep}")


class LatexTableGenerator:
    """Create manuscript-ready LaTeX tables and figures from evaluation results."""

    METRIC_ORDER = [
        "accuracy",
        "f1-score_macro",
        "precision_0",
        "recall_0",
        "f1-score_0",
        "precision_1",
        "recall_1",
        "f1-score_1",
    ]

    METRIC_LABELS = {
        "accuracy": r"\textbf{acc.}",
        "f1-score_macro": r"\textbf{F1\(_M\)}",
        "precision_0": r"\textbf{P\(_0\)}",
        "recall_0": r"\textbf{R\(_0\)}",
        "f1-score_0": r"\textbf{F1\(_0\)}",
        "precision_1": r"\textbf{P\(_1\)}",
        "recall_1": r"\textbf{R\(_1\)}",
        "f1-score_1": r"\textbf{F1\(_1\)}",
    }

    BASELINE_ORDER = ["instance_matched", "matched_coverage"]
    BASELINE_LABELS = {
        "instance_matched": r"\textit{instance-matched}",
        "matched_coverage": r"\textit{matched-coverage}",
    }
    DATASET_LABELS = {
        "pima": r"\pima",
        "diabetes": r"\diabetes",
        "stroke": r"\stroke",
        "liver": r"\liver",
        "covid": r"\covid",
    }
    DATASET_OVERVIEW_ORDER = ["covid", "diabetes", "liver", "pima", "stroke"]
    SYNTHESIZER_TABLE_ORDER = ["pima", "diabetes", "stroke", "liver", "covid"]
    BLACKBOX_MODEL_ORDER = ["random_forest", "ebm", "catboost", "xgboost"]
    BLACKBOX_MODEL_LABELS = {
        "random_forest": r"\rf",
        "ebm": r"\ebm",
        "catboost": r"\cb",
        "xgboost": r"\xgb",
    }
    BLACKBOX_METRIC_ORDER = [
        "precision_0",
        "recall_0",
        "f1-score_0",
        "precision_1",
        "recall_1",
        "f1-score_1",
        "f1-score_macro",
        "accuracy",
    ]
    BLACKBOX_METRIC_LABELS = [
        r"$p_0$",
        r"$r_0$",
        r"$f1_0$",
        r"$p_1$",
        r"$r_1$",
        r"$f1_1$",
        r"$f1_M$",
        r"$acc$",
    ]
    ENHANCER_CONFIGURATION_ORDER = [
        ("medrag", "mixtral", True),
        ("medrag", "mixtral", False),
        ("medrag", "llama2", True),
        ("medrag", "llama2", False),
        ("huggingface", "meditron", False),
    ]
    ENHANCER_AVERAGE_CONFIGURATION_ORDER = [
        ("medrag", "llama2", False),
        ("medrag", "llama2", True),
        ("huggingface", "meditron", False),
        ("medrag", "mixtral", True),
        ("medrag", "mixtral", False),
    ]
    ENHANCER_LABELS = {
        ("medrag", "mixtral", True): r"\mixtralrag",
        ("medrag", "mixtral", False): r"\mixtralllm",
        ("medrag", "llama2", True): r"\llamarag",
        ("medrag", "llama2", False): r"\llamallm",
        ("huggingface", "meditron", False): r"\meditronllm",
    }
    ENHANCER_METRIC_ORDER = ["error_rate", *BLACKBOX_METRIC_ORDER]
    ENHANCER_METRIC_LABELS = [
        r"\textbf{$\epsilon$}",
        *[rf"\textbf{{{label}}}" for label in BLACKBOX_METRIC_LABELS],
    ]
    FAITHFULNESS_MODEL_ORDER = ["random_forest", "xgboost", "catboost", "ebm"]
    FAITHFULNESS_EXPLAINER_ORDER = ["lime", "shap", "dalex", "ebm"]
    FAITHFULNESS_EXPLAINER_LABELS = {
        "lime": r"\lime",
        "shap": r"\shap",
        "dalex": r"\dalex",
        "ebm": r"\ebm",
    }

    def __init__(self, ch: Checkpoint, lm: LogManager):
        """
        Initialize the generator and resolve result directories.

        Args:
            ch: Checkpoint helper used to read CSV reports.
            lm: Log manager used for repository-consistent logging.
        """
        self.ch = ch
        self.lm = lm
        self.dm = DirectoryManager(lm, results_path)

    def generate_selector_percentage_change_table(
        self,
        configuration_filters: Optional[Dict[str, object]] = None,
    ) -> str:
        """
        Generate the Table 15-style percentage-change table with paired 95% CIs.

        Args:
            configuration_filters: Optional exact-match metadata filters used to
                select one TRIAGE configuration when the source CSV contains
                multiple configurations.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        paired_df = self._load_paired_comparison_dataframe(configuration_filters)
        table = self._build_change_table(
            paired_df=paired_df,
            value_column="percentage_change",
            ci_lower_column="percentage_ci_lower",
            ci_upper_column="percentage_ci_upper",
            caption=(
                r"Percentage change in \method predictive performance with paired "
                r"bootstrap 95\% confidence intervals with respect to two black-box baselines. "
                r"The \textit{instance-matched} baseline evaluates the black-box on exactly "
                r"the same test instances retained by \method. The \textit{matched-coverage} "
                r"baseline retains the highest-confidence black-box instances until reaching "
                r"the same coverage as \method. Positive values indicate higher performance "
                r"for \method. The win rate is the percentage of datasets with a positive "
                r"point estimate."
            ),
            label="tab:selector_baseline_comparison",
        )
        return self._save_latex_table(
            table,
            "selector_percentage_change_paired_bootstrap_table.tex",
        )

    def generate_selector_absolute_change_table(
        self,
        configuration_filters: Optional[Dict[str, object]] = None,
    ) -> str:
        """
        Generate an appendix table of absolute TRIAGE-minus-black-box changes with CIs.

        Args:
            configuration_filters: Optional exact-match metadata filters used to
                select one TRIAGE configuration when the source CSV contains
                multiple configurations.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        paired_df = self._load_paired_comparison_dataframe(configuration_filters)
        table = self._build_change_table(
            paired_df=paired_df,
            value_column="absolute_difference",
            ci_lower_column="absolute_ci_lower",
            ci_upper_column="absolute_ci_upper",
            caption=(
                r"Absolute change in \method predictive performance (\method minus the "
                r"corresponding black-box baseline), with paired bootstrap 95\% confidence "
                r"intervals. Positive values indicate higher performance for \method."
            ),
            label="tab:selector_baseline_absolute_change",
        )
        return self._save_latex_table(
            table,
            "selector_absolute_change_paired_bootstrap_table.tex",
        )

    def generate_selector_retained_instance_counts_table(
        self,
        configuration_filters: Optional[Dict[str, object]] = None,
    ) -> str:
        """
        Generate a table of retained true-label class counts for both baselines.

        Args:
            configuration_filters: Optional exact-match metadata filters used to
                select one TRIAGE configuration when the source CSV contains
                multiple configurations.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        counts_path = f"{self.dm.selector_path}selector_retained_instance_counts.csv"
        counts_df = self.ch.read_dataframe(counts_path, dtype=dtype)
        counts_df = self._filter_to_single_configuration(counts_df, configuration_filters)
        table = self._build_retained_counts_table(counts_df)
        return self._save_latex_table(table, "selector_retained_instance_counts_table.tex")

    def generate_selector_fixed_coverage_risk_table(
        self,
        target_coverages: Optional[list[float]] = None,
    ) -> str:
        """Generate a target-coverage selective-risk comparison table.

        The method formats the saved fixed-RBO target-coverage comparison only;
        it does not rerun the selector or recompute any metric.

        Args:
            target_coverages: Optional coverage levels to include. When omitted,
                includes all levels from ``0.1`` to ``1.0`` in steps of ``0.1``.

        Returns:
            str: Absolute path of the generated LaTeX table file.

        Raises:
            FileNotFoundError: If the target-coverage comparison CSV is absent.
            ValueError: If requested targets are invalid or the CSV has missing
                or duplicate dataset-target rows.
        """
        comparison_path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_target_coverage_risk_comparison.csv"
        )
        if not os.path.exists(comparison_path):
            raise FileNotFoundError(
                "Missing target-coverage risk comparison CSV: "
                f"{comparison_path}. Run run_target_coverage_risk_comparison() first."
            )

        comparison_df = self.ch.read_dataframe(comparison_path, dtype=dtype)
        targets = self._resolve_fixed_coverage_table_targets(target_coverages)
        table = self._build_selector_fixed_coverage_risk_table(
            comparison_df=comparison_df,
            target_coverages=targets,
        )
        return self._save_latex_table(
            table,
            "selector_fixed_coverage_risk_table.tex",
        )

    def generate_datasets_overview_table(self) -> str:
        """
        Generate the manuscript table describing the current preprocessed datasets.

        The method derives the total sample count, input-feature count, class
        proportions, and experimental test-split size from the files currently
        used by the project. The Diabetes test size is read from its sampled
        test-index file, which is the split used in the experiments.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        rows = []
        for dataset_prefix in self.DATASET_OVERVIEW_ORDER:
            data_path = f"{self.dm.data_path}{dataset_prefix}_preprocessed.csv"
            dataset_df = self.ch.read_dataframe(data_path, dtype=dtype)
            if "Outcome" not in dataset_df.columns:
                raise ValueError(
                    f"Preprocessed dataset {dataset_prefix} is missing the Outcome column."
                )

            test_index_filename = (
                "sampled_test_idx.csv" if dataset_prefix == "diabetes" else "test_idx.csv"
            )
            test_index_path = (
                f"{self.dm.results_path}{dataset_prefix}{os.sep}{test_index_filename}"
            )
            test_index_df = self.ch.read_dataframe(test_index_path, dtype=dtype)
            input_columns = [
                column for column in dataset_df.columns
                if column not in {"Outcome", "original_index"}
            ]
            class_distribution = dataset_df["Outcome"].value_counts(normalize=True)
            rows.append({
                "dataset_prefix": dataset_prefix,
                "n_rows": len(dataset_df),
                "n_test": len(test_index_df),
                "n_columns": len(input_columns),
                "class_0": class_distribution.get(0, 0.0),
                "class_1": class_distribution.get(1, 0.0),
            })

        table = self._build_datasets_overview_table(pd.DataFrame(rows))
        return self._save_latex_table(table, "datasets_overview_table.tex")

    def generate_synthesizer_quality_table(self) -> str:
        """
        Generate the CTGAN quality and synthetic-neighborhood analysis table.

        The table is assembled from each dataset's active CTGAN directory. Its
        configuration is read from the directory name, synthesizer quality
        metrics from ``resemblance_metrics.csv``, and neighborhood statistics
        from ``analysis/neighbors_summary.csv``. All sources must refer to the
        same active synthetic-sample count.

        Returns:
            str: Absolute path of the generated LaTeX table file.

        Raises:
            FileNotFoundError: If an active run lacks a required metrics file.
            ValueError: If more than one active run is found or a metrics file
                does not match the active synthesizer configuration.
        """
        rows = []
        for dataset_prefix in self.SYNTHESIZER_TABLE_ORDER:
            synthesizer_path, configuration = self._active_synthesizer_run(dataset_prefix)
            resemblance_df = self._load_active_resemblance_metrics(
                dataset_prefix,
                synthesizer_path,
                configuration,
            )
            neighbors_df = self._load_active_neighbors_summary(
                dataset_prefix,
                synthesizer_path,
            )
            resemblance_row = resemblance_df.iloc[0]
            neighbors_row = neighbors_df.iloc[0]
            rows.append({
                "dataset_prefix": dataset_prefix,
                "epochs": configuration["epochs"],
                "n_samples_synthesizer": configuration["n_samples_synthesizer"],
                "validity": resemblance_row["diagnostic_score"],
                "realism": resemblance_row["quality_score"],
                "novelty": resemblance_row["new_row_synthesis_score"],
                "feature_distribution": resemblance_row["quality_column_shapes_score"],
                "feature_relationship": resemblance_row["quality_column_pair_trends_score"],
                "reuse_ratio": neighbors_row["reuse_ratio_unique_over_selected"],
                "similarity_mean": neighbors_row["similarity_mean"],
                "similarity_std": neighbors_row["similarity_std"],
            })

        table = self._build_synthesizer_quality_table(pd.DataFrame(rows))
        return self._save_latex_table(table, "synthesizer_quality_table.tex")

    def generate_blackbox_performance_bootstrap_ci_table(self) -> str:
        """
        Generate the black-box predictive-performance table with bootstrap 95% CIs.

        The table contains the current global black-box bootstrap report. Point
        estimates are bolded when they are the best value for their dataset and
        metric, while the associated confidence intervals remain unbolded.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        bootstrap_df = self._load_blackbox_report_dataframe(include_confidence_intervals=True)
        table = self._build_blackbox_performance_table(
            bootstrap_df,
            include_confidence_intervals=True,
        )
        return self._save_latex_table(
            table,
            "blackbox_predictive_performance_bootstrap_ci_table.tex",
        )

    def generate_blackbox_average_performance_table(self) -> str:
        """
        Generate the table of mean black-box predictive performance across datasets.

        Each metric is averaged with equal weight across the five dataset-level
        point estimates. The best average for each metric is highlighted in bold.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        reports_df = self._load_blackbox_report_dataframe(include_confidence_intervals=False)
        table = self._build_blackbox_average_performance_table(reports_df)
        return self._save_latex_table(
            table,
            "blackbox_average_predictive_performance_table.tex",
        )

    def generate_blackbox_cross_validation_table(self) -> str:
        """
        Generate the black-box stratified cross-validation performance table.

        Each cell reports the mean and standard deviation across the validation
        folds of the best hyperparameter configuration selected by GridSearchCV.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        cv_df = self._load_blackbox_cv_validation_dataframe()
        table = self._build_blackbox_cross_validation_table(cv_df)
        return self._save_latex_table(table, "blackbox_cross_validation_table.tex")

    def generate_enhancer_performance_bootstrap_ci_table(self) -> str:
        """
        Generate the enhancer performance table with bootstrap 95% CIs.

        The table includes the five manuscript enhancer configurations for each
        dataset. The lowest discard ratio and highest predictive point estimates
        are highlighted in bold within each dataset.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        bootstrap_df = self._load_enhancer_report_dataframe(include_confidence_intervals=True)
        table = self._build_enhancer_performance_bootstrap_ci_table(bootstrap_df)
        return self._save_latex_table(
            table,
            "enhancer_predictive_performance_bootstrap_ci_table.tex",
        )

    def generate_enhancer_average_performance_table(self) -> str:
        """
        Generate the table of mean enhancer predictive performance across datasets.

        Each metric is averaged with equal weight across the five dataset-level
        point estimates. The lowest mean discard ratio and the highest mean
        predictive metrics are highlighted in bold.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        reports_df = self._load_enhancer_report_dataframe(include_confidence_intervals=False)
        table = self._build_enhancer_average_performance_table(reports_df)
        return self._save_latex_table(
            table,
            "enhancer_average_predictive_performance_table.tex",
        )

    def generate_faithfulness_results_table(self) -> str:
        """
        Generate the detailed local-explainer faithfulness table.

        Each populated cell reports the faithfulness mean and standard deviation
        for one dataset, black-box model, and compatible local explainer. The
        best mean faithfulness value within each dataset is highlighted in bold.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        faithfulness_df = self._load_faithfulness_dataframe()
        table = self._build_faithfulness_results_table(faithfulness_df)
        return self._save_latex_table(table, "faithfulness_results_table.tex")

    def generate_faithfulness_average_table(self) -> str:
        """
        Generate mean faithfulness scores across datasets for each model/explainer.

        The method averages dataset-level faithfulness means with equal weight
        across datasets. Incompatible model/explainer combinations are rendered
        as double dashes.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        faithfulness_df = self._load_faithfulness_dataframe()
        table = self._build_faithfulness_average_table(faithfulness_df)
        return self._save_latex_table(table, "faithfulness_average_table.tex")

    def generate_rbo_top3_enhancer_agreement_table(self) -> str:
        """
        Generate the detailed RBO@3 enhancer-agreement table.

        The table compares the five manuscript enhancer configurations against
        the final reference model--explainer pair (CatBoost plus SHAP). Each
        dataset row includes the random-ranking RBO@3 baseline and the observed
        agreement statistics for all, correct, and wrong prediction agreements.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        agreement_df = self._load_rbo_top3_enhancer_agreement_dataframe()
        random_df = self._load_random_rbo_top3_baseline_dataframe()
        table = self._build_rbo_top3_enhancer_agreement_table(
            agreement_df,
            random_df,
        )
        return self._save_latex_table(
            table,
            "rbo_top3_enhancer_agreement_table.tex",
        )

    def generate_rbo_top3_enhancer_agreement_average_table(self) -> str:
        """
        Generate the cross-dataset average RBO@3 enhancer-agreement table.

        Dataset-level RBO@3 means are averaged with equal dataset weight for
        each enhancer configuration and agreement subset.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        agreement_df = self._load_rbo_top3_enhancer_agreement_dataframe()
        table = self._build_rbo_top3_enhancer_agreement_average_table(agreement_df)
        return self._save_latex_table(
            table,
            "rbo_top3_enhancer_agreement_average_table.tex",
        )

    def generate_selector_abstention_bootstrap_ci_table(self) -> str:
        """
        Generate the selector coverage and abstention table with bootstrap CIs.

        The bootstrap report is expected to contain one current selector row
        per dataset.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        selector_df = self._load_selector_bootstrap_ci_dataframe()
        table = self._build_selector_abstention_bootstrap_ci_table(selector_df)
        return self._save_latex_table(
            table,
            "selector_abstention_bootstrap_ci_table.tex",
        )

    def generate_selector_performance_bootstrap_ci_table(self) -> str:
        """
        Generate the TRIAGE predictive-performance table with bootstrap CIs.

        The bootstrap report is expected to contain one current selector row
        per dataset.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        selector_df = self._load_selector_bootstrap_ci_dataframe()
        table = self._build_selector_performance_bootstrap_ci_table(selector_df)
        return self._save_latex_table(
            table,
            "selector_performance_bootstrap_ci_table.tex",
        )

    def generate_selector_instance_matched_blackbox_bootstrap_ci_table(self) -> str:
        """
        Generate the instance-matched black-box performance table with CIs.

        The black-box baseline is evaluated on exactly the test instances
        retained by the selector, so its coverage and class support match
        TRIAGE by construction.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        baseline_df = self._load_selector_blackbox_baseline_bootstrap_ci_dataframe()
        table = self._build_selector_blackbox_baseline_bootstrap_ci_table(
            baseline_df=baseline_df,
            baseline_type="accepted_subset",
            caption=(
                "Predictive performance of the \\textit{instance-matched} black-box "
                "baseline with 95\\% bootstrap confidence intervals reported "
                "in brackets. For each dataset, the black-box is evaluated on "
                "exactly the same subset of test instances for which \\method "
                "does not abstain."
            ),
            label="tab:selector_instance_matched_bb_ci",
        )
        return self._save_latex_table(
            table,
            "selector_instance_matched_blackbox_bootstrap_ci_table.tex",
        )

    def generate_selector_matched_coverage_blackbox_bootstrap_ci_table(self) -> str:
        """
        Generate the confidence-only matched-coverage baseline table with CIs.

        This baseline retains the highest-confidence black-box predictions
        until it reaches the selector coverage for each dataset.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        baseline_df = self._load_selector_blackbox_baseline_bootstrap_ci_dataframe()
        table = self._build_selector_blackbox_baseline_bootstrap_ci_table(
            baseline_df=baseline_df,
            baseline_type="matched_coverage",
            caption=(
                "Predictive performance of the \\textit{matched-coverage} black-box "
                "baseline with 95\\% bootstrap confidence intervals "
                "reported in brackets. For each dataset, the baseline retains "
                "the test instances with the highest black-box confidence $c_B$ "
                "until reaching the same coverage as \\method."
            ),
            label="tab:selector_matched_coverage_bb_ci",
        )
        return self._save_latex_table(
            table,
            "selector_matched_coverage_blackbox_bootstrap_ci_table.tex",
        )

    def generate_selector_ablation_table(self) -> str:
        """
        Generate the selector-criteria ablation table across all datasets.

        The table combines macro-F1, class-1 F1, coverage, and explanation
        usage from the already consolidated ablation-summary report.

        Returns:
            str: Absolute path of the generated LaTeX table file.
        """
        ablation_df = self._load_selector_ablation_summary_dataframe()
        table = self._build_selector_ablation_table(ablation_df)
        return self._save_latex_table(table, "selector_ablation_table.tex")

    def generate_selector_threshold_heatmaps_figures(self) -> str:
        """
        Generate LaTeX code for the selector threshold-heatmap figures.

        The generated fragment contains separate coverage and selective-risk
        figures. Each figure contains three dataset heatmaps on its first row
        and a centered pair on its second row. The heatmap images remain in the
        selector sensitivity-analysis results directory; the generated snippet
        references their manuscript-relative ``images/risk_heatmaps`` paths.

        Returns:
            str: Absolute path of the generated LaTeX figure snippet.

        Raises:
            FileNotFoundError: If a required heatmap image has not been
                generated by the selector sensitivity analysis.
        """
        image_filenames = [
            "selector_sensitivity_model_enhancer_coverage_heatmap_legend.png",
            "selector_sensitivity_model_enhancer_delta_selective_risk_heatmap_legend.png",
        ]
        for dataset in av_datasets:
            image_filenames.extend([
                f"{dataset}_selector_sensitivity_model_enhancer_coverage_heatmap.png",
                f"{dataset}_selector_sensitivity_model_enhancer_delta_selective_risk_heatmap.png",
            ])

        for filename in image_filenames:
            source_path = f"{self.dm.selector_sensitivity_analysis_heatmap_path}{filename}"
            if not os.path.exists(source_path):
                raise FileNotFoundError(
                    "Missing selector threshold-heatmap image: "
                    f"{source_path}. Run plot_model_enhancer_threshold_heatmaps() first."
                )

        image_path = "images/risk_heatmaps"
        coverage_figure = self._build_selector_threshold_heatmap_figure(
            image_path=image_path,
            metric_label="coverage",
            output_suffix="coverage_heatmap",
            legend_filename="selector_sensitivity_model_enhancer_coverage_heatmap_legend.png",
            figure_label="fig:selector_threshold_coverage_heatmaps",
            caption=(
                r"Threshold-grid sensitivity analysis of \method coverage with the "
                r"explanation-agreement threshold fixed at \(\tau_{\mathrm{exp}}=0.7\). "
                r"Each heatmap varies the black-box confidence threshold \(\tau_B\) "
                r"and enhancer neighborhood consistency threshold \(\tau_R\)."
            ),
        )
        risk_figure = self._build_selector_threshold_heatmap_figure(
            image_path=image_path,
            metric_label="selective risk",
            output_suffix="delta_selective_risk_heatmap",
            legend_filename="selector_sensitivity_model_enhancer_delta_selective_risk_heatmap_legend.png",
            figure_label="fig:selector_threshold_selective_risk_heatmaps",
            caption=(
                r"Threshold-grid sensitivity analysis of the selective-risk difference "
                r"between \method and the matched-coverage black-box baseline, with "
                r"\(\tau_{\mathrm{exp}}=0.7\). Negative values favor \method; "
                r"selective risk is \(1-\mathrm{accuracy}\) on retained instances."
            ),
        )
        return self._save_latex_figure(
            f"{coverage_figure}\n\n{risk_figure}",
            "selector_threshold_heatmaps_figures.tex",
        )

    def generate_selector_target_coverage_risk_figure(self) -> str:
        """
        Generate LaTeX code for the target-coverage selective-risk figure.

        The generated one-column figure places the shared legend above five
        dataset-specific panels. The panels remain in the selector
        sensitivity-analysis results directory; the LaTeX fragment references
        their manuscript-relative ``images/target_coverage_comparison`` paths.

        Returns:
            str: Absolute path of the generated LaTeX figure snippet.

        Raises:
            FileNotFoundError: If a required target-coverage comparison image
                has not been generated.
        """
        image_filenames = [
            "selector_target_coverage_risk_comparison_legend.png",
            *[
                f"{dataset}_target_coverage_risk_comparison.png"
                for dataset in av_datasets
            ],
        ]
        for filename in image_filenames:
            source_path = (
                f"{self.dm.selector_sensitivity_analysis_target_coverage_comparison_path}"
                f"{filename}"
            )
            if not os.path.exists(source_path):
                raise FileNotFoundError(
                    "Missing target-coverage selective-risk image: "
                    f"{source_path}. Run plot_target_coverage_risk_comparison() first."
                )

        figure = self._build_selector_target_coverage_risk_figure(
            image_path="images/target_coverage_comparison",
        )
        return self._save_latex_figure(
            figure,
            "selector_target_coverage_risk_comparison_figure.tex",
        )

    def generate_synthetic_neighbor_similarity_log_transformed_figure(self) -> str:
        """Generate LaTeX code for log-expanded neighbor-similarity plots.

        The generated one-column figure places the shared dataset-colour
        legend above five title-free dataset panels. It references the
        log-expanded view based on ``-log10(1 - cosine_similarity)`` while
        retaining x-axis tick labels in the original cosine-similarity scale.

        Returns:
            str: Absolute path of the generated LaTeX figure snippet.

        Raises:
            FileNotFoundError: If the log-expanded panels or shared legend
                have not been generated.
        """
        image_filenames = [
            "synthetic_neighbor_similarity_distribution_legend.png",
            *[
                f"{dataset}_synthetic_neighbor_similarity_distribution_"
                "log_transformed.png"
                for dataset in av_datasets
            ],
        ]
        for filename in image_filenames:
            source_path = f"{self.dm.synthetic_neighbors_analysis_path}{filename}"
            if not os.path.exists(source_path):
                raise FileNotFoundError(
                    "Missing log-expanded synthetic-neighbor similarity image: "
                    f"{source_path}. Run "
                    "GlobalEvaluator.plot_synthetic_neighbor_similarity_distributions(" 
                    "transformation='log_expanded') first."
                )

        figure = self._build_synthetic_neighbor_similarity_log_transformed_figure(
            image_path="images/synthetic_neighbors",
        )
        return self._save_latex_figure(
            figure,
            "synthetic_neighbor_similarity_log_transformed_figure.tex",
        )

    def _build_synthetic_neighbor_similarity_log_transformed_figure(
        self,
        image_path: str,
    ) -> str:
        """Build the five-panel log-expanded similarity distribution figure.

        Args:
            image_path: Manuscript-relative directory containing the title-free
                distribution panels and their shared legend.

        Returns:
            str: Complete LaTeX ``figure`` environment.
        """
        lines = [
            r"\begin{figure}[!t]",
            r"    \centering",
            r"    % Shared legend (top)",
            rf"    \includegraphics[width=0.85\columnwidth]{{{image_path}/synthetic_neighbor_similarity_distribution_legend.png}}",
            "",
        ]
        for dataset in av_datasets:
            dataset_label = self.DATASET_LABELS[dataset]
            lines.extend([
                r"    \begin{subfigure}[b]{\columnwidth}",
                r"        \centering",
                rf"        \includegraphics[width=0.85\columnwidth]{{{image_path}/{dataset}_synthetic_neighbor_similarity_distribution_log_transformed.png}}",
                rf"        \caption{{{dataset_label}.}}",
                rf"        \label{{fig:synthetic_neighbor_similarity_log_{dataset}}}",
                r"    \end{subfigure}",
                "",
            ])
        lines.extend([
            r"    \caption{",
            r"        Log-expanded distributions of cosine similarity between each selector-evaluable test instance and its selected synthetic neighbors.",
            r"        The horizontal coordinate applies \(-\log_{10}(1-\mathrm{similarity})\) to expand differences near perfect similarity, while the displayed tick labels retain the original cosine-similarity scale.",
            r"    }",
            r"    \label{fig:synthetic_neighbor_similarity_log_transformed}",
            r"\end{figure}",
        ])
        return "\n".join(lines)

    def _build_selector_target_coverage_risk_figure(self, image_path: str) -> str:
        """
        Build the stacked one-column target-coverage comparison figure.

        Args:
            image_path: Manuscript-relative directory containing the target
                coverage comparison panels and shared legend.

        Returns:
            str: Complete LaTeX ``figure`` environment.
        """
        lines = [
            r"\begin{figure}[!t]",
            r"    \centering",
            r"    % Shared legend (top)",
            rf"    \includegraphics[width=0.85\columnwidth]{{{image_path}/selector_target_coverage_risk_comparison_legend.png}}",
            "",
        ]
        for dataset in av_datasets:
            dataset_label = self.DATASET_LABELS[dataset]
            lines.extend([
                r"    \begin{subfigure}[b]{\columnwidth}",
                r"        \centering",
                rf"        \includegraphics[width=0.85\columnwidth]{{{image_path}/{dataset}_target_coverage_risk_comparison.png}}",
                rf"        \caption{{{dataset_label}.}}",
                rf"        \label{{fig:selector_target_coverage_risk_{dataset}}}",
                r"    \end{subfigure}",
                "",
            ])
        lines.extend([
            r"    \caption{",
            r"        Selective-risk comparison between \method and the \textit{matched-coverage} black-box baseline at predefined target coverage levels.",
            r"        For each target and dataset, the configuration with actual coverage closest to the target is selected from the threshold grid with \(\tau_{\mathrm{exp}}=0.7\), independently of predictive performance and true labels.",
            r"        Targets whose closest actual coverage differs by more than 0.05 are omitted; solid segments connect consecutive available targets, while dashed segments span unavailable levels.",
            r"    }",
            r"    \label{fig:selector_target_coverage_risk}",
            r"\end{figure}",
        ])
        return "\n".join(lines)

    def generate_selector_component_risk_coverage_figure(self) -> str:
        """
        Generate LaTeX code for the standalone component risk-coverage figure.

        The generated one-column figure places the shared legend above the
        five title-free dataset panels. The panels remain in the selector
        sensitivity-analysis results directory; the LaTeX fragment references
        their manuscript-relative ``images/component_risk_coverage`` paths.

        Returns:
            str: Absolute path of the generated LaTeX figure snippet.

        Raises:
            FileNotFoundError: If a required component risk-coverage image has
                not been generated.
        """
        image_filenames = [
            "selector_component_risk_coverage_legend.png",
            *[f"{dataset}_component_risk_coverage.png" for dataset in av_datasets],
        ]
        for filename in image_filenames:
            source_path = (
                f"{self.dm.selector_sensitivity_analysis_component_risk_coverage_path}"
                f"{filename}"
            )
            if not os.path.exists(source_path):
                raise FileNotFoundError(
                    "Missing component risk-coverage image: "
                    f"{source_path}. Run plot_component_risk_coverage_curves() first."
                )

        figure = self._build_selector_component_risk_coverage_figure(
            image_path="images/component_risk_coverage",
        )
        return self._save_latex_figure(
            figure,
            "selector_component_risk_coverage_figure.tex",
        )

    def _build_selector_component_risk_coverage_figure(self, image_path: str) -> str:
        """
        Build the stacked one-column component risk-coverage figure.

        Args:
            image_path: Manuscript-relative directory containing the component
                risk-coverage panels and shared legend.

        Returns:
            str: Complete LaTeX ``figure`` environment.
        """
        lines = [
            r"\begin{figure}[!t]",
            r"    \centering",
            r"    % Shared legend (top)",
            rf"    \includegraphics[width=0.85\columnwidth]{{{image_path}/selector_component_risk_coverage_legend.png}}",
            "",
        ]
        for dataset in av_datasets:
            dataset_label = self.DATASET_LABELS[dataset]
            lines.extend([
                r"    \begin{subfigure}[b]{\columnwidth}",
                r"        \centering",
                rf"        \includegraphics[width=0.85\columnwidth]{{{image_path}/{dataset}_component_risk_coverage.png}}",
                rf"        \caption{{{dataset_label}.}}",
                rf"        \label{{fig:selector_component_risk_coverage_{dataset}}}",
                r"    \end{subfigure}",
                "",
            ])
        lines.extend([
            r"    \caption{",
            r"        Conventional risk-coverage curves for the standalone black-box and enhancer components on the selector-evaluable test population.",
            r"        Test instances are retained in decreasing order of black-box confidence or enhancer neighborhood consistency, respectively.",
            r"        Equal scores are resolved deterministically using the original instance index and source order, independently of true labels and prediction correctness.",
            r"    }",
            r"    \label{fig:selector_component_risk_coverage}",
            r"\end{figure}",
        ])
        return "\n".join(lines)

    def generate_selector_component_aurc_figure(self) -> str:
        """
        Generate LaTeX code for the standalone component AURC bar plot.

        The generated fragment places the separate shared legend above the
        grouped AURC bar chart. Both images remain in the selector
        sensitivity-analysis results directory; the fragment references their
        manuscript-relative ``images/component_risk_coverage`` paths.

        Returns:
            str: Absolute path of the generated LaTeX figure snippet.

        Raises:
            FileNotFoundError: If the component AURC plot or its legend has
                not been generated.
        """
        image_filenames = [
            "selector_component_risk_coverage_aurc_legend.png",
            "selector_component_risk_coverage_aurc.png",
        ]
        for filename in image_filenames:
            source_path = (
                f"{self.dm.selector_sensitivity_analysis_component_risk_coverage_path}"
                f"{filename}"
            )
            if not os.path.exists(source_path):
                raise FileNotFoundError(
                    "Missing component AURC image: "
                    f"{source_path}. Run plot_component_risk_coverage_aurc() first."
                )

        image_path = "images/component_risk_coverage"
        figure = "\n".join([
            r"\begin{figure}[!t]",
            r"    \centering",
            r"    % Shared legend (top)",
            rf"    \includegraphics[width=0.65\columnwidth]{{{image_path}/selector_component_risk_coverage_aurc_legend.png}}",
            r"    \\[0.1cm]",
            rf"    \includegraphics[width=\columnwidth]{{{image_path}/selector_component_risk_coverage_aurc.png}}",
            r"    \caption{",
            r"        Area under the risk-coverage curve (AURC) for the standalone black-box and enhancer components across datasets.",
            r"        AURC is the mean selective risk over unit-spaced retained-prefix coverages; lower values indicate a more favorable risk-coverage profile.",
            r"    }",
            r"    \label{fig:selector_component_aurc}",
            r"\end{figure}",
        ])
        return self._save_latex_figure(
            figure,
            "selector_component_aurc_figure.tex",
        )

    def generate_selector_diagonal_threshold_figure(self) -> str:
        """
        Generate LaTeX code for the diagonal-threshold coverage/risk figure.

        The generated two-column figure places coverage plots in the left
        column and selective-risk plots in the right column, with one dataset
        per row. The panels remain in the selector sensitivity-analysis
        results directory; the fragment references their manuscript-relative
        ``images/diagonal_threshold`` paths.

        Returns:
            str: Absolute path of the generated LaTeX figure snippet.

        Raises:
            FileNotFoundError: If a required diagonal-threshold image has not
                been generated.
        """
        metric_names = ["coverage", "selective_risk"]
        image_filenames = [
            *[
                f"selector_diagonal_threshold_{metric_name}_legend.png"
                for metric_name in metric_names
            ],
            *[
                f"{dataset}_diagonal_threshold_{metric_name}.png"
                for dataset in av_datasets
                for metric_name in metric_names
            ],
        ]
        for filename in image_filenames:
            source_path = (
                f"{self.dm.selector_sensitivity_analysis_diagonal_threshold_path}"
                f"{filename}"
            )
            if not os.path.exists(source_path):
                raise FileNotFoundError(
                    "Missing diagonal-threshold image: "
                    f"{source_path}. Run plot_diagonal_threshold_analysis() first."
                )

        figure = self._build_selector_diagonal_threshold_figure(
            image_path="images/diagonal_threshold",
        )
        return self._save_latex_figure(
            figure,
            "selector_diagonal_threshold_figure.tex",
        )

    def _build_selector_diagonal_threshold_figure(self, image_path: str) -> str:
        """
        Build the two-column, five-row diagonal-threshold figure.

        Args:
            image_path: Manuscript-relative directory containing the diagonal
                threshold panels and their two shared legends.

        Returns:
            str: Complete LaTeX ``figure*`` environment.
        """
        lines = [
            r"\begin{figure*}[!t]",
            r"    \centering",
            r"    % Shared legends (top)",
            r"    \begin{minipage}{0.48\textwidth}",
            r"        \centering",
            rf"        \includegraphics[width=0.75\linewidth]{{{image_path}/selector_diagonal_threshold_coverage_legend.png}}",
            r"    \end{minipage}",
            r"    \begin{minipage}{0.48\textwidth}",
            r"        \centering",
            rf"        \includegraphics[width=0.75\linewidth]{{{image_path}/selector_diagonal_threshold_selective_risk_legend.png}}",
            r"    \end{minipage}",
            r"    \\[0.1cm]",
            "",
        ]
        for dataset in av_datasets:
            dataset_label = self.DATASET_LABELS[dataset]
            lines.extend([
                r"    \begin{minipage}{0.48\textwidth}",
                r"        \centering",
                rf"        \includegraphics[width=0.96\linewidth]{{{image_path}/{dataset}_diagonal_threshold_coverage.png}}",
                rf"        \subcaption{{{dataset_label}: coverage.}}",
                rf"        \label{{fig:selector_diagonal_coverage_{dataset}}}",
                r"    \end{minipage}",
                r"    \begin{minipage}{0.48\textwidth}",
                r"        \centering",
                rf"        \includegraphics[width=0.96\linewidth]{{{image_path}/{dataset}_diagonal_threshold_selective_risk.png}}",
                rf"        \subcaption{{{dataset_label}: selective risk.}}",
                rf"        \label{{fig:selector_diagonal_selective_risk_{dataset}}}",
                r"    \end{minipage}",
                r"    \\[0.1cm]",
                "",
            ])
        lines.extend([
            r"    \caption{",
            r"        Coverage (left) and selective risk (right) along the common-confidence threshold path \(\tau_B=\tau_R\), with \(\tau_{\mathrm{exp}}=0.7\).",
            r"        Coverage is shown for \method only because the matched-coverage black-box baseline has identical coverage by construction; selective risk is shown for both methods.",
            r"        Operating points are connected in increasing common-threshold order, and the reference configuration \((0.7, 0.7, 0.7)\) is highlighted.",
            r"    }",
            r"    \label{fig:selector_diagonal_threshold}",
            r"\end{figure*}",
        ])
        return "\n".join(lines)

    def _build_selector_threshold_heatmap_figure(
        self,
        image_path: str,
        metric_label: str,
        output_suffix: str,
        legend_filename: str,
        figure_label: str,
        caption: str,
    ) -> str:
        """
        Build one compact 3-plus-2 dataset heatmap figure environment.

        Args:
            image_path: Manuscript-relative directory containing the heatmaps.
            metric_label: Human-readable metric label used in subcaptions.
            output_suffix: Filename suffix identifying the metric heatmaps.
            legend_filename: Shared horizontal colorbar filename.
            figure_label: LaTeX label assigned to the completed figure.
            caption: Full LaTeX caption for the completed figure.

        Returns:
            str: Complete ``figure*`` LaTeX environment.
        """
        first_row_datasets = av_datasets[:3]
        second_row_datasets = av_datasets[3:]
        lines = [
            r"\begin{figure*}[!t]",
            r"    \centering",
            "",
            rf"    \includegraphics[width=0.48\linewidth]{{{image_path}/{legend_filename}}}",
            r"    \\[-0.1cm]",
            "",
        ]
        for dataset in first_row_datasets:
            lines.extend(self._selector_threshold_heatmap_panel_lines(
                dataset=dataset,
                image_path=image_path,
                metric_label=metric_label,
                output_suffix=output_suffix,
                width=r"0.31\textwidth",
            ))
        lines.extend([
            r"    \\[0.1cm]",
            r"    \begin{minipage}{0.66\textwidth}",
            r"        \centering",
        ])
        for dataset in second_row_datasets:
            lines.extend(self._selector_threshold_heatmap_panel_lines(
                dataset=dataset,
                image_path=image_path,
                metric_label=metric_label,
                output_suffix=output_suffix,
                width=r"0.47\linewidth",
                indentation="        ",
            ))
        lines.extend([
            r"    \end{minipage}",
            "",
            r"    \caption{" + caption + r"}",
            rf"    \label{{{figure_label}}}",
            r"\end{figure*}",
        ])
        return "\n".join(lines)

    def _selector_threshold_heatmap_panel_lines(
        self,
        dataset: str,
        image_path: str,
        metric_label: str,
        output_suffix: str,
        width: str,
        indentation: str = "    ",
    ) -> list[str]:
        """
        Build LaTeX lines for one dataset-specific threshold heatmap panel.

        Args:
            dataset: Dataset identifier used in the filename and subcaption.
            image_path: Manuscript-relative directory containing the heatmaps.
            metric_label: Human-readable metric label used in the subcaption.
            output_suffix: Filename suffix identifying the metric heatmap.
            width: LaTeX width allocated to the panel minipage.
            indentation: Leading whitespace applied to each generated line.

        Returns:
            list[str]: LaTeX minipage lines for the requested heatmap panel.
        """
        dataset_label = self.DATASET_LABELS[dataset]
        filename = f"{dataset}_selector_sensitivity_model_enhancer_{output_suffix}.png"
        return [
            rf"{indentation}\begin{{minipage}}{{{width}}}",
            rf"{indentation}    \centering",
            rf"{indentation}    \includegraphics[width=0.98\linewidth]{{{image_path}/{filename}}}",
            rf"{indentation}    \subcaption{{{dataset_label}: {metric_label}.}}",
            rf"{indentation}    \label{{fig:selector_heatmap_{dataset}_{output_suffix}}}",
            rf"{indentation}\end{{minipage}}",
        ]

    def _load_selector_ablation_summary_dataframe(self) -> pd.DataFrame:
        """
        Load and validate the consolidated selector ablation summary.

        Returns:
            pandas.DataFrame: One row per dataset and ablation configuration.

        Raises:
            ValueError: If required fields are missing or an expected
                dataset/configuration summary is absent or duplicated.
        """
        path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_ablation_summary.csv"
        )
        ablation_df = self.ch.read_dataframe(path, dtype=dtype)
        required_columns = {
            "dataset_prefix", "configuration", "selector_f1_macro",
            "selector_f1_1", "coverage", "explainer_only_pct",
            "enhancer_only_pct", "both_pct", "abstain_pct",
        }
        missing = required_columns - set(ablation_df.columns)
        if missing:
            raise ValueError(
                "Selector ablation summary is missing columns required for LaTeX export: "
                f"{sorted(missing)}."
            )

        configuration_order = self._selector_ablation_configuration_order()
        for dataset_prefix in av_datasets:
            for configuration in configuration_order:
                n_rows = len(ablation_df.loc[
                    ablation_df["dataset_prefix"].eq(dataset_prefix)
                    & ablation_df["configuration"].eq(configuration)
                ])
                if n_rows != 1:
                    raise ValueError(
                        "Expected exactly one selector ablation summary row for "
                        f"dataset={dataset_prefix}, configuration={configuration}; "
                        f"found {n_rows}."
                    )
        return ablation_df

    @staticmethod
    def _selector_ablation_configuration_order() -> tuple[str, ...]:
        """
        Return the display order of selector reliability-signal ablations.

        Returns:
            tuple[str, ...]: Summary configuration labels ordered from the full
            method to all reliability signals disabled.
        """
        return (
            "Full",
            "Model + Enhancer",
            "Model + Explanation",
            "Enhancer + Explanation",
            "Model only",
            "Enhancer only",
            "Explanation only",
            "No reliability signals",
        )

    def _load_selector_bootstrap_ci_dataframe(self) -> pd.DataFrame:
        """
        Load the selector bootstrap report, one current row per dataset.

        Returns:
            pandas.DataFrame: One validated selector bootstrap row per dataset.

        Raises:
            ValueError: If required fields are missing or a dataset does not
                have exactly one selector bootstrap row.
        """
        selector_df = self.ch.read_dataframe(
            f"{self.dm.global_evaluator_path}classification_bootstrap_ci.csv",
            dtype=dtype,
        )
        selector_df = selector_df.loc[
            selector_df["system_type"].eq("selector")
        ].copy()
        required_columns = {
            "dataset", "n_samples_synthesizer", "coverage", "coverage_ci_lower",
            "coverage_ci_upper", "abstain_rate", "abstain_rate_ci_lower",
            "abstain_rate_ci_upper", "abstain_rate_0", "abstain_rate_0_ci_lower",
            "abstain_rate_0_ci_upper", "abstain_rate_1", "abstain_rate_1_ci_lower",
            "abstain_rate_1_ci_upper", *self.METRIC_ORDER,
        }
        required_columns.update(
            {
                f"{metric}_ci_{bound}"
                for metric in self.METRIC_ORDER
                for bound in ("lower", "upper")
            }
        )
        missing = required_columns - set(selector_df.columns)
        if missing:
            raise ValueError(
                "Selector bootstrap report is missing columns required for LaTeX export: "
                f"{sorted(missing)}."
            )

        for dataset_prefix in av_datasets:
            dataset_rows = selector_df.loc[
                selector_df["dataset"].eq(dataset_prefix)
            ]
            if len(dataset_rows) != 1:
                raise ValueError(
                    "Expected exactly one selector bootstrap row for "
                    f"dataset={dataset_prefix}; found {len(dataset_rows)}."
                )
        return selector_df

    def _load_selector_blackbox_baseline_bootstrap_ci_dataframe(self) -> pd.DataFrame:
        """
        Load and validate bootstrap results for selector black-box baselines.

        Returns:
            pandas.DataFrame: One row per dataset for each of the
            ``accepted_subset`` and ``matched_coverage`` baseline types.

        Raises:
            ValueError: If report fields are missing or a dataset/baseline
                combination is absent or duplicated.
        """
        baseline_df = self.ch.read_dataframe(
            f"{self.dm.selector_path}selector_blackbox_baseline_bootstrap_ci.csv",
            dtype=dtype,
        )
        required_columns = {
            "dataset", "system_type", "baseline_type", *self.METRIC_ORDER,
        }
        required_columns.update(
            {
                f"{metric}_ci_{bound}"
                for metric in self.METRIC_ORDER
                for bound in ("lower", "upper")
            }
        )
        missing = required_columns - set(baseline_df.columns)
        if missing:
            raise ValueError(
                "Selector black-box baseline bootstrap report is missing "
                f"columns required for LaTeX export: {sorted(missing)}."
            )

        baseline_df = baseline_df.loc[
            baseline_df["system_type"].eq("selector_blackbox_baseline")
        ].copy()
        baseline_types = ("accepted_subset", "matched_coverage")
        for dataset_prefix in av_datasets:
            for baseline_type in baseline_types:
                n_rows = len(baseline_df.loc[
                    baseline_df["dataset"].eq(dataset_prefix)
                    & baseline_df["baseline_type"].eq(baseline_type)
                ])
                if n_rows != 1:
                    raise ValueError(
                        "Expected exactly one selector black-box baseline "
                        "bootstrap row for "
                        f"dataset={dataset_prefix}, baseline_type={baseline_type}; "
                        f"found {n_rows}."
                    )
        return baseline_df

    def _load_rbo_top3_enhancer_agreement_dataframe(self) -> pd.DataFrame:
        """
        Load RBO@3 agreement statistics for the final CatBoost--SHAP setup.

        Returns:
            pandas.DataFrame: One row per dataset, enhancer configuration, and
            agreement subset.

        Raises:
            ValueError: If the aggregate report misses required columns or does
                not contain exactly one expected row per comparison.
        """
        agreement_df = self.ch.read_dataframe(
            f"{self.dm.global_evaluator_path}aggregated_explanation_df.csv",
            dtype=dtype,
        )
        required_columns = {
            "dataset_prefix", "model_name", "explainer_name", "enhancer_name",
            "llm_name", "rag", "metric", "computation_type", "mean", "std",
        }
        missing = required_columns - set(agreement_df.columns)
        if missing:
            raise ValueError(
                "Aggregated explanation report is missing RBO table columns: "
                f"{sorted(missing)}."
            )

        subset_names = ("agree", "both_correct", "both_wrong")
        agreement_df = agreement_df.loc[
            agreement_df["model_name"].eq("catboost")
            & agreement_df["explainer_name"].eq("shap")
            & agreement_df["metric"].eq("rbo_3")
            & agreement_df["computation_type"].isin(subset_names)
        ].copy()
        self._validate_rbo_top3_enhancer_agreement_rows(agreement_df, subset_names)
        return agreement_df

    def _load_random_rbo_top3_baseline_dataframe(self) -> pd.DataFrame:
        """
        Load the simulated random-ranking RBO@3 reference for each dataset.

        Returns:
            pandas.DataFrame: One random-ranking RBO@3 baseline row per dataset.

        Raises:
            ValueError: If the simulation summary lacks a required field or
                does not contain exactly one RBO@3 row per dataset.
        """
        random_df = self.ch.read_dataframe(
            f"{self.dm.global_evaluator_path}explanation_topk_sensitivity"
            f"{os.sep}random_rbo_baseline_summary.csv",
            dtype=dtype,
        )
        required_columns = {
            "dataset_prefix", "top_k", "metric_exp_ranking",
            "random_rbo_mean", "random_rbo_std",
        }
        missing = required_columns - set(random_df.columns)
        if missing:
            raise ValueError(
                "Random RBO baseline report is missing columns required for LaTeX export: "
                f"{sorted(missing)}."
            )
        random_df = random_df.loc[
            pd.to_numeric(random_df["top_k"], errors="coerce").eq(3)
            & random_df["metric_exp_ranking"].eq("rbo")
        ].copy()
        for dataset_prefix in av_datasets:
            n_rows = len(random_df.loc[
                random_df["dataset_prefix"].eq(dataset_prefix)
            ])
            if n_rows != 1:
                raise ValueError(
                    "Expected exactly one random RBO@3 row for "
                    f"dataset={dataset_prefix}; found {n_rows}."
                )
        return random_df

    def _validate_rbo_top3_enhancer_agreement_rows(
        self,
        agreement_df: pd.DataFrame,
        subset_names: tuple[str, ...],
    ) -> None:
        """
        Validate every expected final-configuration RBO@3 aggregate row.

        Args:
            agreement_df: Filtered RBO@3 aggregate report dataframe.
            subset_names: Agreement-subset identifiers required in the table.

        Returns:
            None.

        Raises:
            ValueError: If an expected dataset/configuration/subset row is
                absent or duplicated.
        """
        for dataset_prefix in av_datasets:
            dataset_df = agreement_df.loc[
                agreement_df["dataset_prefix"].eq(dataset_prefix)
            ]
            for configuration in self.ENHANCER_CONFIGURATION_ORDER:
                configuration_df = dataset_df.loc[
                    self._enhancer_configuration_mask(dataset_df, configuration)
                ]
                for subset_name in subset_names:
                    n_rows = len(configuration_df.loc[
                        configuration_df["computation_type"].eq(subset_name)
                    ])
                    if n_rows != 1:
                        raise ValueError(
                            "Expected exactly one RBO@3 agreement row for "
                            f"dataset={dataset_prefix}, configuration={configuration}, "
                            f"subset={subset_name}; found {n_rows}."
                        )

    def _load_paired_comparison_dataframe(
        self,
        configuration_filters: Optional[Dict[str, object]],
    ) -> pd.DataFrame:
        """
        Load and select one configuration from the paired-bootstrap comparison CSV.

        Args:
            configuration_filters: Optional exact-match metadata filters used to
                select a TRIAGE configuration.

        Returns:
            pandas.DataFrame: Paired-bootstrap rows for one TRIAGE configuration.
        """
        path = f"{self.dm.selector_path}selector_paired_bootstrap_comparisons.csv"
        paired_df = self.ch.read_dataframe(path, dtype=dtype)
        paired_df = self._filter_to_single_configuration(paired_df, configuration_filters)
        required_columns = {
            "dataset_prefix", "baseline", "metric", "percentage_change",
            "percentage_ci_lower", "percentage_ci_upper", "absolute_difference",
            "absolute_ci_lower", "absolute_ci_upper", "point_estimate_matches_existing",
        }
        missing = required_columns - set(paired_df.columns)
        if missing:
            raise ValueError(
                "Paired bootstrap CSV is missing columns required for LaTeX export: "
                f"{sorted(missing)}."
            )
        point_estimate_matches = paired_df["point_estimate_matches_existing"].astype(str).str.lower()
        if not point_estimate_matches.isin(["true", "1", "yes"]).all():
            raise ValueError(
                "Paired bootstrap point estimates do not all reproduce the existing "
                "selector reports. Resolve those discrepancies before generating LaTeX tables."
            )
        return paired_df

    def _load_blackbox_report_dataframe(
        self,
        include_confidence_intervals: bool,
    ) -> pd.DataFrame:
        """
        Load and validate the global black-box report used by a LaTeX table.

        Args:
            include_confidence_intervals: Whether to load the bootstrap-CI CSV
                instead of the point-estimate classification-report CSV.

        Returns:
            pandas.DataFrame: One validated black-box report row per dataset
            and model.

        Raises:
            ValueError: If required report fields or expected model rows are
                missing or duplicated.
        """
        filename = (
            "classification_bootstrap_ci.csv"
            if include_confidence_intervals else "classification_reports.csv"
        )
        report_df = self.ch.read_dataframe(
            f"{self.dm.global_evaluator_path}{filename}",
            dtype=dtype,
        )
        report_df = report_df.loc[report_df["system_type"].eq("blackbox")].copy()
        required_columns = {
            "dataset",
            "model_name",
            *self.BLACKBOX_METRIC_ORDER,
        }
        if include_confidence_intervals:
            required_columns.update(
                {
                    f"{metric}_ci_lower"
                    for metric in self.BLACKBOX_METRIC_ORDER
                }
            )
            required_columns.update(
                {
                    f"{metric}_ci_upper"
                    for metric in self.BLACKBOX_METRIC_ORDER
                }
            )
        missing = required_columns - set(report_df.columns)
        if missing:
            raise ValueError(
                "Black-box report is missing columns required for LaTeX export: "
                f"{sorted(missing)}."
            )
        self._validate_blackbox_report_rows(report_df)
        return report_df

    def _load_enhancer_report_dataframe(
        self,
        include_confidence_intervals: bool,
    ) -> pd.DataFrame:
        """
        Load and validate the global enhancer report used by a LaTeX table.

        Args:
            include_confidence_intervals: Whether to load the bootstrap-CI CSV
                instead of the point-estimate classification-report CSV.

        Returns:
            pandas.DataFrame: One validated enhancer row per dataset and
            manuscript configuration.

        Raises:
            ValueError: If required report fields or expected configuration rows
                are missing or duplicated.
        """
        filename = (
            "classification_bootstrap_ci.csv"
            if include_confidence_intervals else "classification_reports.csv"
        )
        report_df = self.ch.read_dataframe(
            f"{self.dm.global_evaluator_path}{filename}",
            dtype=dtype,
        )
        report_df = report_df.loc[report_df["system_type"].eq("enhancer")].copy()
        required_columns = {
            "dataset", "enhancer_name", "llm_name", "rag",
            *self.ENHANCER_METRIC_ORDER,
        }
        if include_confidence_intervals:
            predictive_metrics = self.ENHANCER_METRIC_ORDER[1:]
            required_columns.update(
                {f"{metric}_ci_lower" for metric in predictive_metrics}
            )
            required_columns.update(
                {f"{metric}_ci_upper" for metric in predictive_metrics}
            )
        missing = required_columns - set(report_df.columns)
        if missing:
            raise ValueError(
                "Enhancer report is missing columns required for LaTeX export: "
                f"{sorted(missing)}."
            )
        self._validate_enhancer_report_rows(report_df)
        return report_df

    def _load_blackbox_cv_validation_dataframe(self) -> pd.DataFrame:
        """
        Load and validate global black-box cross-validation summary metrics.

        Returns:
            pandas.DataFrame: One cross-validation summary row per dataset and
            black-box model.

        Raises:
            ValueError: If required metrics are absent or expected rows are
                missing or duplicated.
        """
        cv_df = self.ch.read_dataframe(
            f"{self.dm.global_evaluator_path}blackbox_cv_validation_metrics.csv",
            dtype=dtype,
        )
        metric_names = (
            "precision_0", "recall_0", "f1_0", "precision_1", "recall_1",
            "f1_1", "precision_macro", "recall_macro", "f1_macro", "accuracy",
        )
        required_columns = {"dataset_prefix", "model_name", "model_prefix"}
        required_columns.update(
            {
                f"{metric}_{statistic}"
                for metric in metric_names
                for statistic in ("mean", "std")
            }
        )
        missing = required_columns - set(cv_df.columns)
        if missing:
            raise ValueError(
                "Black-box cross-validation report is missing columns required for "
                f"LaTeX export: {sorted(missing)}."
            )
        for dataset_prefix in self.SYNTHESIZER_TABLE_ORDER:
            for model_name in self.BLACKBOX_MODEL_ORDER:
                n_rows = len(cv_df.loc[
                    cv_df["dataset_prefix"].eq(dataset_prefix)
                    & cv_df["model_name"].eq(model_name)
                    & cv_df["model_prefix"].eq("balanced")
                ])
                if n_rows != 1:
                    raise ValueError(
                        "Expected exactly one cross-validation row for "
                        f"dataset={dataset_prefix}, model={model_name}, "
                        f"model_prefix=balanced; found {n_rows}."
                    )
        return cv_df

    def _load_faithfulness_dataframe(self) -> pd.DataFrame:
        """
        Load and validate aggregated local-explainer faithfulness results.

        Returns:
            pandas.DataFrame: One validated row per applicable
            dataset/model/explainer combination.

        Raises:
            ValueError: If required faithfulness fields are absent or expected
                applicable rows are missing or duplicated.
        """
        faithfulness_df = self.ch.read_dataframe(
            f"{self.dm.global_evaluator_path}aggregated_metrics.csv",
            dtype=dtype,
        )
        required_columns = {
            "dataset_prefix", "model_name", "explainer_name",
            "faithfulness_mean", "faithfulness_std",
        }
        missing = required_columns - set(faithfulness_df.columns)
        if missing:
            raise ValueError(
                "Aggregated faithfulness report is missing columns required for "
                f"LaTeX export: {sorted(missing)}."
            )
        self._validate_faithfulness_rows(faithfulness_df)
        return faithfulness_df

    def _filter_to_single_configuration(
        self,
        df: pd.DataFrame,
        configuration_filters: Optional[Dict[str, object]],
    ) -> pd.DataFrame:
        """
        Select exactly one TRIAGE configuration before rendering a cross-dataset table.

        Args:
            df: Source report dataframe.
            configuration_filters: Optional exact-match filters. When omitted,
                the dataframe must already contain exactly one metadata configuration.

        Returns:
            pandas.DataFrame: Rows belonging to one selected configuration.

        Raises:
            ValueError: If a requested filter column is unavailable, no rows match,
                or more than one configuration remains.
        """
        out_df = df.copy()
        if configuration_filters:
            for column, value in configuration_filters.items():
                if column not in out_df.columns:
                    raise ValueError(f"LaTeX configuration filter column is missing: {column}")
                out_df = out_df.loc[
                    out_df[column].astype(str).str.lower().eq(str(value).lower())
                ].copy()

        if out_df.empty:
            raise ValueError("No rows remain after applying LaTeX table configuration filters.")

        configuration_columns = [
            "model_name", "model_prefix", "explainer_name", "enhancer_name", "llm_name",
            "rag", "retriever_name", "corpus_name", "return_options", "rag_K_documents",
            "selector_name", "top_k", "metric_exp_ranking", "synthesizer_name",
            "n_neighbors", "metric_neighbors", "aggregation_method",
            "th_model_conf", "th_enhancer_conf", "th_rbo",
        ]
        available_columns = [column for column in configuration_columns if column in out_df.columns]
        n_configurations = len(out_df[available_columns].drop_duplicates()) if available_columns else 1
        if n_configurations != 1:
            raise ValueError(
                "LaTeX table generation found multiple TRIAGE configurations. "
                "Pass configuration_filters to select exactly one."
            )
        return out_df

    def _build_change_table(
        self,
        paired_df: pd.DataFrame,
        value_column: str,
        ci_lower_column: str,
        ci_upper_column: str,
        caption: str,
        label: str,
    ) -> str:
        """
        Build a Table 15-style LaTeX table for percentage or absolute changes.

        Args:
            paired_df: Selected paired-bootstrap comparison rows.
            value_column: Point-estimate column to render.
            ci_lower_column: Lower confidence-interval column to render.
            ci_upper_column: Upper confidence-interval column to render.
            caption: LaTeX table caption.
            label: LaTeX table label.

        Returns:
            str: Complete LaTeX table-star environment.
        """
        self._validate_paired_rows(paired_df)
        header = " & ".join([
            r"\textbf{dataset}",
            r"\textbf{baseline}",
            *[self.METRIC_LABELS[metric] for metric in self.METRIC_ORDER],
        ])
        lines = [
            r"\begin{table*}[!htbp]",
            f"    \\caption{{{caption}}}",
            f"    \\label{{{label}}}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{3pt}",
            r"    \scalebox{0.58}{",
            r"    \begin{tabular}{llrrrrrrrr}",
            r"        \toprule",
            f"        {header} \\\\",
            r"        \midrule",
        ]

        present_datasets = [dataset for dataset in av_datasets if dataset in set(paired_df["dataset_prefix"])]
        for dataset_index, dataset_prefix in enumerate(present_datasets):
            dataset_df = paired_df.loc[paired_df["dataset_prefix"].eq(dataset_prefix)]
            for baseline_index, baseline in enumerate(self.BASELINE_ORDER):
                baseline_df = dataset_df.loc[dataset_df["baseline"].eq(baseline)]
                values = []
                for metric in self.METRIC_ORDER:
                    row = baseline_df.loc[baseline_df["metric"].eq(metric)].iloc[0]
                    values.append(
                        self._format_confidence_interval_cell(
                            row[value_column],
                            row[ci_lower_column],
                            row[ci_upper_column],
                        )
                    )
                first_column = (
                    rf"\multirow{{2}}{{*}}{{{self._dataset_label(dataset_prefix)}}}"
                    if baseline_index == 0 else ""
                )
                lines.append(
                    "        " + " & ".join([
                        first_column,
                        self.BASELINE_LABELS[baseline],
                        *values,
                    ]) + r" \\"
                )
            if dataset_index < len(present_datasets) - 1:
                lines.append(r"        \midrule")

        lines.append(r"        \midrule")
        for baseline in self.BASELINE_ORDER:
            win_rate_cells = []
            for metric in self.METRIC_ORDER:
                metric_values = pd.to_numeric(
                    paired_df.loc[
                        (paired_df["baseline"].eq(baseline)) & (paired_df["metric"].eq(metric)),
                        value_column,
                    ],
                    errors="coerce",
                ).dropna()
                win_rate = 100.0 * (metric_values > 0).mean() if len(metric_values) else np.nan
                win_rate_cells.append(self._format_percentage(win_rate, decimals=0, is_proportion=False))
            first_column = r"\multirow{2}{*}{\textbf{win rate}}" if baseline == self.BASELINE_ORDER[0] else ""
            lines.append(
                "        " + " & ".join([
                    first_column,
                    self.BASELINE_LABELS[baseline],
                    *win_rate_cells,
                ]) + r" \\"
            )

        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table*}",
        ])
        return "\n".join(lines) + "\n"

    def _validate_paired_rows(self, paired_df: pd.DataFrame) -> None:
        """
        Validate that every dataset, baseline, and metric has exactly one report row.

        Args:
            paired_df: Selected paired-bootstrap comparison rows.

        Returns:
            None.

        Raises:
            ValueError: If a required dataset/baseline/metric combination is absent
                or duplicated.
        """
        for dataset_prefix in av_datasets:
            for baseline in self.BASELINE_ORDER:
                for metric in self.METRIC_ORDER:
                    n_rows = len(paired_df.loc[
                        (paired_df["dataset_prefix"].eq(dataset_prefix))
                        & (paired_df["baseline"].eq(baseline))
                        & (paired_df["metric"].eq(metric))
                    ])
                    if n_rows != 1:
                        raise ValueError(
                            "Expected exactly one paired-bootstrap row for "
                            f"dataset={dataset_prefix}, baseline={baseline}, metric={metric}; "
                            f"found {n_rows}."
                        )

    def _build_retained_counts_table(self, counts_df: pd.DataFrame) -> str:
        """
        Build a grouped LaTeX table of retained true-label class counts.

        Args:
            counts_df: Retained-instance count rows for one TRIAGE configuration.

        Returns:
            str: Complete LaTeX table environment.
        """
        required_columns = {
            "dataset_prefix", "strategy", "n_test_total", "n_retained",
            "coverage_within_evaluable", "n_retained_true_class_0",
            "n_retained_true_class_1",
        }
        missing = required_columns - set(counts_df.columns)
        if missing:
            raise ValueError(
                "Retained-instance CSV is missing columns required for LaTeX export: "
                f"{sorted(missing)}."
            )

        strategy_map = {
            "BB_instance_matched": "instance_matched",
            "BB_matched_coverage": "matched_coverage",
        }
        lines = [
            r"\begin{table}[pos=H]",
            r"    \revtab",
            r"    \caption{",
            r"        \rev{Retained-instance counts and true-label class composition",
            r"        for the two black-box baselines.",
            r"        The \textit{instance-matched} baseline retains exactly the",
            r"        same instances as \method, while the \textit{matched-coverage}",
            r"        baseline retains the same number of instances selected",
            r"        according to black-box confidence.}",
            r"    }",
            r"    \label{tab:selector_retained_instance_counts}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{4pt}",
            r"    \begin{tabular}{lrrrrrrr}",
            r"        \toprule",
            r"        \multirow{2}{*}{\textbf{dataset}}",
            r"        & \multirow{2}{*}{\textbf{test}}",
            r"        & \multirow{2}{*}{\textbf{retained}}",
            r"        & \multirow{2}{*}{\textbf{coverage}}",
            r"        & \multicolumn{2}{c}{\textit{instance-matched}}",
            r"        & \multicolumn{2}{c}{\textit{matched-coverage}} \\",
            r"        \cmidrule(lr){5-6}",
            r"        \cmidrule(lr){7-8}",
            r"        & & & & \textbf{class 0} & \textbf{class 1} & \textbf{class 0} & \textbf{class 1} \\",
            r"        \midrule",
        ]
        present_datasets = [dataset for dataset in av_datasets if dataset in set(counts_df["dataset_prefix"])]
        for dataset_index, dataset_prefix in enumerate(present_datasets):
            dataset_df = counts_df.loc[counts_df["dataset_prefix"].eq(dataset_prefix)]
            baseline_rows = {}
            for strategy, baseline in strategy_map.items():
                rows = dataset_df.loc[dataset_df["strategy"].eq(strategy)]
                if len(rows) != 1:
                    raise ValueError(
                        "Expected exactly one retained-count row for "
                        f"dataset={dataset_prefix}, strategy={strategy}; found {len(rows)}."
                    )
                baseline_rows[baseline] = rows.iloc[0]

            instance_matched = baseline_rows["instance_matched"]
            matched_coverage = baseline_rows["matched_coverage"]
            common_columns = ["n_test_total", "n_retained", "coverage_within_evaluable"]
            inconsistent_columns = [
                column for column in common_columns
                if not np.isclose(
                    float(instance_matched[column]),
                    float(matched_coverage[column]),
                )
            ]
            if inconsistent_columns:
                raise ValueError(
                    "Retained-count baselines must share test count, retained count, and coverage "
                    f"for dataset={dataset_prefix}; mismatched columns: {inconsistent_columns}."
                )

            lines.append(
                "        " + " & ".join([
                    self._dataset_label(dataset_prefix),
                    self._format_integer(instance_matched["n_test_total"]),
                    self._format_integer(instance_matched["n_retained"]),
                    self._format_percentage(
                        instance_matched["coverage_within_evaluable"],
                        decimals=1,
                        is_proportion=True,
                    ),
                    self._format_integer(instance_matched["n_retained_true_class_0"]),
                    self._format_integer(instance_matched["n_retained_true_class_1"]),
                    self._format_integer(matched_coverage["n_retained_true_class_0"]),
                    self._format_integer(matched_coverage["n_retained_true_class_1"]),
                ]) + r" \\"
            )
            if dataset_index < len(present_datasets) - 1:
                lines.append(r"        \midrule")
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"\end{table}",
        ])
        return "\n".join(lines) + "\n"

    @staticmethod
    def _resolve_fixed_coverage_table_targets(
        target_coverages: Optional[list[float]],
    ) -> list[float]:
        """Validate and normalize requested table coverage levels.

        Args:
            target_coverages: Optional coverage levels supplied by the caller.

        Returns:
            list[float]: Sorted unique coverage levels in ``(0, 1]``.

        Raises:
            ValueError: If the requested levels are empty, non-finite, or lie
                outside the valid coverage interval.
        """
        values = (
            np.round(np.arange(0.1, 1.01, 0.1), 1)
            if target_coverages is None
            else np.asarray(target_coverages, dtype=float)
        )
        if (
            values.size == 0
            or not np.isfinite(values).all()
            or np.any(values <= 0.0)
            or np.any(values > 1.0)
        ):
            raise ValueError(
                "target_coverages must contain finite values in (0, 1]."
            )
        return sorted(np.unique(np.round(values, 10)).tolist())

    def _build_selector_fixed_coverage_risk_table(
        self,
        comparison_df: pd.DataFrame,
        target_coverages: list[float],
    ) -> str:
        """Build the grouped fixed-coverage selective-risk LaTeX table.

        Args:
            comparison_df: Saved target-coverage comparison dataframe.
            target_coverages: Validated target coverage levels to include.

        Returns:
            str: Complete LaTeX table environment.

        Raises:
            ValueError: If required columns are missing or a requested dataset
                and target combination is not represented exactly once.
        """
        required_columns = {
            "dataset_prefix",
            "target_coverage",
            "actual_coverage",
            "is_available",
            "selective_risk",
            "bb_selective_risk",
        }
        missing_columns = required_columns.difference(comparison_df.columns)
        if missing_columns:
            raise ValueError(
                "Target-coverage comparison CSV is missing columns required "
                f"for LaTeX export: {sorted(missing_columns)}."
            )

        table_df = comparison_df.copy()
        for column in [
            "target_coverage",
            "actual_coverage",
            "selective_risk",
            "bb_selective_risk",
        ]:
            table_df[column] = pd.to_numeric(table_df[column], errors="coerce")
        table_df["_is_available"] = (
            table_df["is_available"].astype(str).str.strip().str.lower().isin(
                {"true", "1", "yes"}
            )
        )

        dataset_order = [dataset for dataset in av_datasets]
        column_specification = "l" + "rrr" * len(dataset_order)
        header_datasets = " & ".join(
            rf"\multicolumn{{3}}{{c}}{{\textbf{{{self._dataset_label(dataset)}}}}}"
            for dataset in dataset_order
        )
        subheader = " & ".join(
            r"\textbf{$C$} & \textbf{\method} & \textbf{matched-coverage BB}"
            for _ in dataset_order
        )
        lines = [
            r"\begin{table*}[!htbp]",
            r"    \caption{Selective-risk comparison between \method and the \textit{matched-coverage} black-box baseline at predefined target coverages. For each dataset and target coverage, the reported configuration is selected from the 121 fixed-\(\tau_{\mathrm{exp}}=0.7\) threshold configurations by minimizing the difference between target and actual coverage \(C\), independently of predictive performance or true labels. Equal coverage differences are resolved deterministically by threshold proximity to the reference configuration \((0.7, 0.7)\). Values are reported only when \(|C-\text{target coverage}| \leq 0.05\); otherwise, -- is shown. Bold values indicate the lower selective risk.}",
            r"    \label{tab:selector_fixed_coverage_risk}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{3pt}",
            r"    \scalebox{0.72}{",
            rf"    \begin{{tabular}}{{{column_specification}}}",
            r"        \toprule",
            r"        \multirow{2}{*}{\textbf{target coverage}} & " + header_datasets + r" \\",
        ]
        for dataset_position in range(len(dataset_order)):
            left = 2 + dataset_position * 3
            right = left + 2
            lines.append(rf"        \cmidrule(lr){{{left}-{right}}}")
        lines.extend([
            r"        & " + subheader + r" \\",
            r"        \midrule",
        ])

        for target_coverage in target_coverages:
            cells = [f"{target_coverage:.1f}"]
            for dataset in dataset_order:
                rows = table_df.loc[
                    table_df["dataset_prefix"].eq(dataset)
                    & np.isclose(table_df["target_coverage"], target_coverage)
                ]
                if len(rows) != 1:
                    raise ValueError(
                        "Expected exactly one target-coverage comparison row for "
                        f"dataset={dataset}, target_coverage={target_coverage}; "
                        f"found {len(rows)}."
                    )
                row = rows.iloc[0]
                if not row["_is_available"]:
                    cells.extend(["--", "--", "--"])
                    continue

                triage_risk = row["selective_risk"]
                blackbox_risk = row["bb_selective_risk"]
                triage_value = self._format_decimal(triage_risk, decimals=3)
                blackbox_value = self._format_decimal(blackbox_risk, decimals=3)
                if pd.notna(triage_risk) and pd.notna(blackbox_risk):
                    if triage_risk < blackbox_risk or triage_risk == blackbox_risk:
                        triage_value = rf"\textbf{{{triage_value}}}"
                    if blackbox_risk < triage_risk or triage_risk == blackbox_risk:
                        blackbox_value = rf"\textbf{{{blackbox_value}}}"
                cells.extend([
                    self._format_decimal(row["actual_coverage"], decimals=3),
                    triage_value,
                    blackbox_value,
                ])
            lines.append("        " + " & ".join(cells) + r" \\")

        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table*}",
        ])
        return "\n".join(lines) + "\n"

    def _build_datasets_overview_table(self, overview_df: pd.DataFrame) -> str:
        """
        Build the LaTeX dataset-overview table from derived dataset statistics.

        Args:
            overview_df: One summary row per dataset, containing sample counts,
                feature counts, test-split sizes, and class proportions.

        Returns:
            str: Complete LaTeX table environment.
        """
        required_columns = {
            "dataset_prefix", "n_rows", "n_test", "n_columns", "class_0", "class_1",
        }
        missing = required_columns - set(overview_df.columns)
        if missing:
            raise ValueError(
                "Dataset-overview dataframe is missing columns required for LaTeX export: "
                f"{sorted(missing)}."
            )

        lines = [
            r"\begin{table}[!htbp]",
            r"    \caption{Overview of the datasets used in the experimental evaluation after preprocessing. For each dataset, the table reports the total number of samples (\textit{nRows}), the size of the test split used in the experiments (\textit{nTest}), the number of input features (\textit{nColumns}), and the class distribution for the negative class (\textit{class 0}) and the positive class (\textit{class 1}). Across all datasets, \textit{class 1} consistently denotes the presence of the target disease or medical condition.}",
            r"    \label{tab:datasets_overview}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{5pt}",
            r"    \scalebox{0.90}{",
            r"    \begin{tabular}{lrrrrr}",
            r"        \toprule",
            "        \\textbf{dataset} & \\textbf{nRows} & \\textbf{nTest} & \\textbf{nColumns} & \\textbf{class 0} & \\textbf{class 1} \\\\",
            r"        \midrule",
        ]
        for dataset_prefix in self.DATASET_OVERVIEW_ORDER:
            dataset_rows = overview_df.loc[
                overview_df["dataset_prefix"].eq(dataset_prefix)
            ]
            if len(dataset_rows) != 1:
                raise ValueError(
                    "Expected exactly one dataset-overview row for "
                    f"dataset={dataset_prefix}; found {len(dataset_rows)}."
                )
            row = dataset_rows.iloc[0]
            lines.append(
                "        " + " & ".join([
                    self._dataset_label(dataset_prefix),
                    rf"\num{{{self._format_integer(row['n_rows'])}}}",
                    rf"\num{{{self._format_integer(row['n_test'])}}}",
                    rf"\num{{{self._format_integer(row['n_columns'])}}}",
                    f"{pd.to_numeric(row['class_0'], errors='coerce'):.3f}",
                    f"{pd.to_numeric(row['class_1'], errors='coerce'):.3f}",
                ]) + " \\\\"
            )
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table}",
        ])
        return "\n".join(lines) + "\n"

    def _active_synthesizer_run(self, dataset_prefix: str) -> tuple[str, Dict[str, object]]:
        """
        Locate and parse the single active CTGAN run directory for a dataset.

        Args:
            dataset_prefix: Dataset identifier whose CTGAN run is required.

        Returns:
            tuple[str, dict]: Active synthesizer directory and its parsed name,
            epochs, and synthetic-sample count.

        Raises:
            FileNotFoundError: If no active CTGAN directory exists.
            ValueError: If multiple active CTGAN directories exist or the
                directory name cannot be parsed.
        """
        pattern = (
            f"{self.dm.results_path}{dataset_prefix}{os.sep}"
            "synth_ctgan_epochs_*_samples_*"
        )
        candidate_paths = [
            path for path in glob.glob(pattern)
            if os.path.isdir(path) and not os.path.basename(path).startswith("OLD")
        ]
        if not candidate_paths:
            raise FileNotFoundError(
                f"No active CTGAN run directory found for dataset={dataset_prefix}."
            )
        if len(candidate_paths) != 1:
            raise ValueError(
                f"Expected one active CTGAN run for dataset={dataset_prefix}; "
                f"found {sorted(candidate_paths)}."
            )

        synthesizer_path = candidate_paths[0]
        match = re.fullmatch(
            r"synth_(?P<synthesizer_name>.+)_epochs_(?P<epochs>\d+)_samples_(?P<n_samples>\d+)",
            os.path.basename(synthesizer_path),
        )
        if match is None:
            raise ValueError(
                f"Cannot parse CTGAN configuration from {os.path.basename(synthesizer_path)}."
            )
        return synthesizer_path, {
            "synthesizer_name": match.group("synthesizer_name"),
            "epochs": int(match.group("epochs")),
            "n_samples_synthesizer": int(match.group("n_samples")),
        }

    def _load_active_resemblance_metrics(
        self,
        dataset_prefix: str,
        synthesizer_path: str,
        configuration: Dict[str, object],
    ) -> pd.DataFrame:
        """
        Load quality metrics and verify that they match the active CTGAN run.

        Args:
            dataset_prefix: Dataset identifier used for row validation.
            synthesizer_path: Active CTGAN output directory.
            configuration: Parsed active synthesizer configuration.

        Returns:
            pandas.DataFrame: The single validated resemblance-metrics row.

        Raises:
            FileNotFoundError: If the active run has no resemblance metrics.
            ValueError: If required fields are absent or do not match the
                active CTGAN configuration.
        """
        metrics_path = f"{synthesizer_path}{os.sep}resemblance_metrics.csv"
        if not os.path.exists(metrics_path):
            raise FileNotFoundError(
                "Missing resemblance_metrics.csv for the active CTGAN run: "
                f"{metrics_path}. Recompute synthesizer metrics before exporting the table."
            )
        metrics_df = self.ch.read_dataframe(metrics_path, dtype=dtype)
        required_columns = {
            "dataset_prefix", "synthesizer_name", "epochs", "n_samples_synthesizer",
            "diagnostic_score", "quality_score", "new_row_synthesis_score",
            "quality_column_shapes_score", "quality_column_pair_trends_score",
        }
        missing = required_columns - set(metrics_df.columns)
        if missing:
            raise ValueError(
                f"Resemblance metrics for {dataset_prefix} are missing columns: {sorted(missing)}."
            )

        matching_rows = metrics_df.loc[
            metrics_df["dataset_prefix"].eq(dataset_prefix)
            & metrics_df["synthesizer_name"].eq(configuration["synthesizer_name"])
            & pd.to_numeric(metrics_df["epochs"], errors="coerce").eq(configuration["epochs"])
            & pd.to_numeric(
                metrics_df["n_samples_synthesizer"], errors="coerce"
            ).eq(configuration["n_samples_synthesizer"])
        ]
        if len(matching_rows) != 1:
            raise ValueError(
                "Expected one resemblance-metrics row matching the active CTGAN run for "
                f"dataset={dataset_prefix}; found {len(matching_rows)}."
            )
        return matching_rows

    def _load_active_neighbors_summary(
        self,
        dataset_prefix: str,
        synthesizer_path: str,
    ) -> pd.DataFrame:
        """
        Load the single neighborhood-analysis summary from an active CTGAN run.

        Args:
            dataset_prefix: Dataset identifier used for row validation.
            synthesizer_path: Active CTGAN output directory.

        Returns:
            pandas.DataFrame: The single validated neighborhood-summary row.

        Raises:
            FileNotFoundError: If no active neighborhood summary exists.
            ValueError: If multiple summaries exist or required fields are absent.
        """
        summary_paths = glob.glob(
            f"{synthesizer_path}{os.sep}neighbors_*{os.sep}analysis{os.sep}"
            "neighbors_summary.csv"
        )
        if not summary_paths:
            raise FileNotFoundError(
                f"No neighborhood summary found for active CTGAN run: {synthesizer_path}."
            )
        if len(summary_paths) != 1:
            raise ValueError(
                "Expected one neighborhood summary for "
                f"dataset={dataset_prefix}; found {sorted(summary_paths)}."
            )

        summary_df = self.ch.read_dataframe(summary_paths[0], dtype=dtype)
        required_columns = {
            "dataset_prefix", "reuse_ratio_unique_over_selected",
            "similarity_mean", "similarity_std",
        }
        missing = required_columns - set(summary_df.columns)
        if missing:
            raise ValueError(
                f"Neighborhood summary for {dataset_prefix} is missing columns: {sorted(missing)}."
            )
        matching_rows = summary_df.loc[summary_df["dataset_prefix"].eq(dataset_prefix)]
        if len(matching_rows) != 1:
            raise ValueError(
                "Expected one neighborhood-summary row for "
                f"dataset={dataset_prefix}; found {len(matching_rows)}."
            )
        return matching_rows

    def _build_synthesizer_quality_table(self, quality_df: pd.DataFrame) -> str:
        """
        Build the LaTeX CTGAN quality and neighborhood-analysis table.

        Args:
            quality_df: One validated row per dataset containing CTGAN settings,
                synthesizer quality scores, and neighborhood statistics.

        Returns:
            str: Complete LaTeX table-star environment.

        Raises:
            ValueError: If a required summary field or dataset row is missing.
        """
        required_columns = {
            "dataset_prefix", "epochs", "n_samples_synthesizer", "validity",
            "realism", "novelty", "feature_distribution", "feature_relationship",
            "reuse_ratio", "similarity_mean", "similarity_std",
        }
        missing = required_columns - set(quality_df.columns)
        if missing:
            raise ValueError(
                "Synthesizer-quality dataframe is missing columns required for LaTeX export: "
                f"{sorted(missing)}."
            )

        lines = [
            r"\begin{table*}[!htbp]",
            r"    \centering",
            r"    \caption{Synthetic-data generation, quality assessment, and neighborhood analysis for the enhancer's neighborhood consistency estimation strategy adopted in \method. The first group of columns reports the CTGAN generation configuration, including the number of training epochs and the number of generated synthetic samples $n_{\mathrm{synth}}$. The synthesizer evaluation columns assess the structural validity, statistical realism, novelty, preservation of feature distributions, and preservation of feature relationships between the real and synthetic data. The neighborhood-evaluation columns characterize the synthetic neighborhoods used to compute the enhancer neighborhood consistency $c_i^{R}$, reporting both the diversity of the selected synthetic neighbors and the similarity statistics between the original test instances and their corresponding synthetic neighborhoods.}",
            r"    \label{tab:synth_quality}",
            r"    \setlength{\tabcolsep}{4pt}",
            r"    \scalebox{0.9}{",
            r"    \begin{tabular}{lrrrrrrrrrr}",
            r"        \toprule",
            r"        & \multicolumn{2}{c}{\textit{implementation}} & \multicolumn{5}{c}{\textit{synthesizer evaluation}} & \multicolumn{3}{c}{\textit{neighborhood evaluation}} \\",
            r"        \cmidrule(lr){2-3}",
            r"        \cmidrule(lr){4-8}",
            r"        \cmidrule(lr){9-11}",
            r"        \textbf{dataset} & \textbf{epochs} & \textbf{$n_{\mathrm{synth}}$} & \textbf{validity} & \textbf{realism} & \textbf{novelty} & \textbf{feature dist.} & \textbf{feature rel.} & \textbf{reuse ratio} & \textbf{sim. mean} & \textbf{sim. std} \\",
            r"        \midrule",
        ]
        for dataset_prefix in self.SYNTHESIZER_TABLE_ORDER:
            dataset_rows = quality_df.loc[
                quality_df["dataset_prefix"].eq(dataset_prefix)
            ]
            if len(dataset_rows) != 1:
                raise ValueError(
                    "Expected exactly one synthesizer-quality row for "
                    f"dataset={dataset_prefix}; found {len(dataset_rows)}."
                )
            row = dataset_rows.iloc[0]
            lines.append(
                "        " + " & ".join([
                    self._dataset_label(dataset_prefix),
                    rf"\num{{{self._format_integer(row['epochs'])}}}",
                    rf"\num{{{self._format_integer(row['n_samples_synthesizer'])}}}",
                    *[
                        self._format_decimal(row[column], decimals=3)
                        for column in [
                            "validity", "realism", "novelty", "feature_distribution",
                            "feature_relationship", "reuse_ratio", "similarity_mean",
                            "similarity_std",
                        ]
                    ],
                ]) + r" \\"
            )
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table*}",
        ])
        return "\n".join(lines) + "\n"

    def _validate_blackbox_report_rows(self, report_df: pd.DataFrame) -> None:
        """
        Verify that the black-box report has one row for each dataset/model pair.

        Args:
            report_df: Filtered global black-box report dataframe.

        Returns:
            None.

        Raises:
            ValueError: If an expected dataset/model row is absent or duplicated.
        """
        for dataset_prefix in self.SYNTHESIZER_TABLE_ORDER:
            for model_name in self.BLACKBOX_MODEL_ORDER:
                n_rows = len(report_df.loc[
                    report_df["dataset"].eq(dataset_prefix)
                    & report_df["model_name"].eq(model_name)
                ])
                if n_rows != 1:
                    raise ValueError(
                        "Expected exactly one black-box report row for "
                        f"dataset={dataset_prefix}, model={model_name}; found {n_rows}."
                    )

    def _validate_enhancer_report_rows(self, report_df: pd.DataFrame) -> None:
        """
        Verify one enhancer row for each dataset and manuscript configuration.

        Args:
            report_df: Filtered global enhancer report dataframe.

        Returns:
            None.

        Raises:
            ValueError: If an expected dataset/configuration row is absent or
                duplicated.
        """
        for dataset_prefix in self.SYNTHESIZER_TABLE_ORDER:
            for configuration in self.ENHANCER_CONFIGURATION_ORDER:
                n_rows = len(report_df.loc[
                    report_df["dataset"].eq(dataset_prefix)
                    & self._enhancer_configuration_mask(report_df, configuration)
                ])
                if n_rows != 1:
                    raise ValueError(
                        "Expected exactly one enhancer report row for "
                        f"dataset={dataset_prefix}, configuration={configuration}; "
                        f"found {n_rows}."
                    )

    def _validate_faithfulness_rows(self, faithfulness_df: pd.DataFrame) -> None:
        """
        Verify expected local-explainer faithfulness rows and incompatibilities.

        Args:
            faithfulness_df: Aggregated faithfulness report dataframe.

        Returns:
            None.

        Raises:
            ValueError: If a required row is absent or duplicated, or an
                incompatible model/explainer combination appears.
        """
        for dataset_prefix in self.SYNTHESIZER_TABLE_ORDER:
            for model_name in self.FAITHFULNESS_MODEL_ORDER:
                expected_explainers = (
                    ["ebm"] if model_name == "ebm" else ["lime", "shap", "dalex"]
                )
                for explainer_name in self.FAITHFULNESS_EXPLAINER_ORDER:
                    n_rows = len(faithfulness_df.loc[
                        faithfulness_df["dataset_prefix"].eq(dataset_prefix)
                        & faithfulness_df["model_name"].eq(model_name)
                        & faithfulness_df["explainer_name"].eq(explainer_name)
                    ])
                    if explainer_name in expected_explainers and n_rows != 1:
                        raise ValueError(
                            "Expected exactly one faithfulness row for "
                            f"dataset={dataset_prefix}, model={model_name}, "
                            f"explainer={explainer_name}; found {n_rows}."
                        )
                    if explainer_name not in expected_explainers and n_rows != 0:
                        raise ValueError(
                            "Found an incompatible faithfulness row for "
                            f"dataset={dataset_prefix}, model={model_name}, "
                            f"explainer={explainer_name}."
                        )

    def _build_faithfulness_results_table(self, faithfulness_df: pd.DataFrame) -> str:
        """
        Build the detailed LaTeX faithfulness table with mean and standard deviation.

        Args:
            faithfulness_df: Validated aggregated faithfulness report dataframe.

        Returns:
            str: Complete LaTeX table environment.
        """
        self._validate_faithfulness_rows(faithfulness_df)
        header = " & ".join([
            r"\textbf{dataset}",
            r"\textbf{model}",
            *[
                rf"\textbf{{{self.FAITHFULNESS_EXPLAINER_LABELS[explainer]}}}"
                for explainer in self.FAITHFULNESS_EXPLAINER_ORDER
            ],
        ])
        lines = [
            r"\begin{table}[!htbp]",
            r"    \caption{Faithfulness scores of the local explainers across datasets and black-box models. For each dataset and classifier, the table reports the mean faithfulness score and standard deviation obtained by each explainer. Faithfulness values are bounded in the range \([-1,1]\), where higher values indicate stronger alignment between the importance assigned by the explainer and the actual impact of the corresponding features on the black-box prediction under perturbation. The best faithfulness result within each dataset is highlighted in bold.}",
            r"    \label{tab:faithfulness_results_explainers_columns}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{5pt}",
            r"    \scalebox{0.65}{",
            r"    \begin{tabular}{cccccc}",
            r"        \toprule",
            "        " + header + r" \\",
            r"        \midrule",
        ]
        for dataset_index, dataset_prefix in enumerate(self.SYNTHESIZER_TABLE_ORDER):
            dataset_df = faithfulness_df.loc[
                faithfulness_df["dataset_prefix"].eq(dataset_prefix)
            ]
            best_faithfulness = pd.to_numeric(
                dataset_df["faithfulness_mean"],
                errors="coerce",
            ).max()
            for model_index, model_name in enumerate(self.FAITHFULNESS_MODEL_ORDER):
                model_df = dataset_df.loc[dataset_df["model_name"].eq(model_name)]
                cells = []
                for explainer_name in self.FAITHFULNESS_EXPLAINER_ORDER:
                    explainer_rows = model_df.loc[
                        model_df["explainer_name"].eq(explainer_name)
                    ]
                    if explainer_rows.empty:
                        cells.append("--")
                        continue
                    row = explainer_rows.iloc[0]
                    cells.append(
                        self._format_faithfulness_cell(
                            row["faithfulness_mean"],
                            row["faithfulness_std"],
                            is_best=np.isclose(
                                pd.to_numeric(
                                    pd.Series([row["faithfulness_mean"]]),
                                    errors="coerce",
                                ).iloc[0],
                                best_faithfulness,
                                equal_nan=False,
                            ),
                        )
                    )
                first_column = (
                    rf"\multirow{{{len(self.FAITHFULNESS_MODEL_ORDER)}}}{{*}}"
                    rf"{{{self._dataset_label(dataset_prefix)}}}"
                    if model_index == 0 else ""
                )
                lines.append(
                    "        " + " & ".join([
                        first_column,
                        self._blackbox_model_label(model_name),
                        *cells,
                    ]) + r" \\"
                )
            if dataset_index < len(self.SYNTHESIZER_TABLE_ORDER) - 1:
                lines.append(r"        \midrule")
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table}",
        ])
        return "\n".join(lines) + "\n"

    def _build_faithfulness_average_table(self, faithfulness_df: pd.DataFrame) -> str:
        """
        Build the LaTeX table of mean faithfulness values across datasets.

        Args:
            faithfulness_df: Validated aggregated faithfulness report dataframe.

        Returns:
            str: Complete LaTeX table environment.
        """
        self._validate_faithfulness_rows(faithfulness_df)
        average_df = (
            faithfulness_df
            .groupby(["model_name", "explainer_name"], as_index=False)["faithfulness_mean"]
            .mean()
        )
        header = " & ".join([
            r"\textbf{model}",
            *[
                rf"\textbf{{{self.FAITHFULNESS_EXPLAINER_LABELS[explainer]}}}"
                for explainer in self.FAITHFULNESS_EXPLAINER_ORDER
            ],
        ])
        lines = [
            r"\begin{table}[!htbp]",
            r"    \caption{Average faithfulness scores of the local explainers across all datasets and black-box models. Faithfulness values are bounded in the range \([-1,1]\), where higher values indicate explanations that better reflect the actual behavior of the underlying predictive model.}",
            r"    \label{tab:faithfulness_avg}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{6pt}",
            r"    \scalebox{0.95}{",
            r"    \begin{tabular}{crrrr}",
            r"        \toprule",
            "        " + header + r" \\",
            r"        \midrule",
        ]
        for model_name in self.FAITHFULNESS_MODEL_ORDER:
            model_df = average_df.loc[average_df["model_name"].eq(model_name)]
            cells = []
            for explainer_name in self.FAITHFULNESS_EXPLAINER_ORDER:
                explainer_rows = model_df.loc[
                    model_df["explainer_name"].eq(explainer_name)
                ]
                if explainer_rows.empty:
                    cells.append("--")
                else:
                    cells.append(
                        self._format_decimal(
                            explainer_rows.iloc[0]["faithfulness_mean"],
                            decimals=3,
                        )
                    )
            lines.append(
                "        " + " & ".join([
                    self._blackbox_model_label(model_name),
                    *cells,
                ]) + r" \\"
            )
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table}",
        ])
        return "\n".join(lines) + "\n"

    def _build_rbo_top3_enhancer_agreement_table(
        self,
        agreement_df: pd.DataFrame,
        random_df: pd.DataFrame,
    ) -> str:
        """
        Build the detailed RBO@3 enhancer-agreement LaTeX table.

        Args:
            agreement_df: Validated RBO@3 rows for the final CatBoost--SHAP
                reference configuration.
            random_df: Validated random-ranking RBO@3 baseline rows.

        Returns:
            str: Complete LaTeX table environment.
        """
        subset_names = ("agree", "both_correct", "both_wrong")
        subset_labels = {
            "agree": r"\textbf{agree}",
            "both_correct": r"\textbf{agree \& correct}",
            "both_wrong": r"\textbf{agree \& wrong}",
        }
        self._validate_rbo_top3_enhancer_agreement_rows(agreement_df, subset_names)
        lines = [
            r"\begin{table}[!htbp]",
            r"    \caption{RBO@3 agreement between the enhancer feature rankings and the reference model--explainer pair (\cb + \shap) across datasets, reported as mean $\pm$ standard deviation. The analysis is performed on agreement instances (\textit{agree}), correctly classified agreement cases (\textit{agree \& correct}), and agreement cases where both predictors are wrong (\textit{agree \& wrong}). The random baseline reports the expected RBO@3 between two independent random top-$3$ rankings drawn from the corresponding dataset feature space. Higher values indicate stronger agreement between the enhancer explanations and the reference explainer. The best observed mean result within each dataset is highlighted in bold.}",
            r"    \label{tab:rbo_top3_enhancers}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{3pt}",
            r"    \scalebox{0.62}{",
            r"    \begin{tabular}{ccrrrr}",
            r"        \toprule",
            "        " + " & ".join([
                r"\textbf{dataset}",
                r"\textbf{enhancer}",
                r"\textbf{random}",
                *[subset_labels[subset_name] for subset_name in subset_names],
            ]) + r" \\",
            r"        \midrule",
        ]
        for dataset_index, dataset_prefix in enumerate(av_datasets):
            dataset_df = agreement_df.loc[
                agreement_df["dataset_prefix"].eq(dataset_prefix)
            ]
            random_row = random_df.loc[
                random_df["dataset_prefix"].eq(dataset_prefix)
            ].iloc[0]
            random_cell = self._format_rbo_mean_std_cell(
                random_row["random_rbo_mean"],
                random_row["random_rbo_std"],
                is_best=False,
            )
            best_means = {
                subset_name: pd.to_numeric(
                    dataset_df.loc[
                        dataset_df["computation_type"].eq(subset_name),
                        "mean",
                    ],
                    errors="coerce",
                ).max()
                for subset_name in subset_names
            }
            for configuration_index, configuration in enumerate(
                self.ENHANCER_CONFIGURATION_ORDER
            ):
                configuration_df = dataset_df.loc[
                    self._enhancer_configuration_mask(dataset_df, configuration)
                ]
                cells = []
                for subset_name in subset_names:
                    row = configuration_df.loc[
                        configuration_df["computation_type"].eq(subset_name)
                    ].iloc[0]
                    cells.append(
                        self._format_rbo_mean_std_cell(
                            row["mean"],
                            row["std"],
                            is_best=np.isclose(
                                pd.to_numeric(
                                    pd.Series([row["mean"]]),
                                    errors="coerce",
                                ).iloc[0],
                                best_means[subset_name],
                                equal_nan=False,
                            ),
                        )
                    )
                lines.append(
                    "        " + " & ".join([
                        (
                            rf"\multirow{{{len(self.ENHANCER_CONFIGURATION_ORDER)}}}{{*}}"
                            rf"{{{self._dataset_label(dataset_prefix)}}}"
                            if configuration_index == 0 else ""
                        ),
                        self._enhancer_label(configuration),
                        (
                            rf"\multirow{{{len(self.ENHANCER_CONFIGURATION_ORDER)}}}{{*}}"
                            rf"{{{random_cell}}}"
                            if configuration_index == 0 else ""
                        ),
                        *cells,
                    ]) + r" \\"
                )
            if dataset_index < len(av_datasets) - 1:
                lines.append(r"        \midrule")
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table}",
        ])
        return "\n".join(lines) + "\n"

    def _build_rbo_top3_enhancer_agreement_average_table(
        self,
        agreement_df: pd.DataFrame,
    ) -> str:
        """
        Build the cross-dataset mean RBO@3 enhancer-agreement LaTeX table.

        Args:
            agreement_df: Validated RBO@3 rows for the final CatBoost--SHAP
                reference configuration.

        Returns:
            str: Complete LaTeX table environment.
        """
        subset_names = ("agree", "both_correct", "both_wrong")
        subset_labels = {
            "agree": r"\textbf{agree}",
            "both_correct": r"\textbf{agree \& correct}",
            "both_wrong": r"\textbf{agree \& wrong}",
        }
        self._validate_rbo_top3_enhancer_agreement_rows(agreement_df, subset_names)
        average_df = (
            agreement_df
            .groupby(
                ["enhancer_name", "llm_name", "rag", "computation_type"],
                as_index=False,
            )["mean"]
            .mean()
        )
        lines = [
            r"\begin{table}[!htbp]",
            r"    \caption{Average RBO@3 agreement between the enhancer feature rankings and the reference model--explainer pair (\cb + \shap) across all datasets. Higher values indicate stronger agreement between the enhancer explanations and the reference explainer. The best average result for each agreement subset is highlighted in bold.}",
            r"    \label{tab:rbo_top3_enhancers_avg}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{6pt}",
            r"    \scalebox{0.92}{",
            r"    \begin{tabular}{crrr}",
            r"        \toprule",
            "        " + " & ".join([
                r"\textbf{enhancer}",
                *[subset_labels[subset_name] for subset_name in subset_names],
            ]) + r" \\",
            r"        \midrule",
        ]
        best_means = {
            subset_name: pd.to_numeric(
                average_df.loc[
                    average_df["computation_type"].eq(subset_name),
                    "mean",
                ],
                errors="coerce",
            ).max()
            for subset_name in subset_names
        }
        for configuration in self.ENHANCER_CONFIGURATION_ORDER:
            configuration_df = average_df.loc[
                self._enhancer_configuration_mask(average_df, configuration)
            ]
            cells = []
            for subset_name in subset_names:
                row = configuration_df.loc[
                    configuration_df["computation_type"].eq(subset_name)
                ].iloc[0]
                cells.append(
                    self._format_blackbox_metric(
                        row["mean"],
                        is_best=np.isclose(
                            pd.to_numeric(
                                pd.Series([row["mean"]]),
                                errors="coerce",
                            ).iloc[0],
                            best_means[subset_name],
                            equal_nan=False,
                        ),
                    )
                )
            lines.append(
                "        " + " & ".join([
                    self._enhancer_label(configuration),
                    *cells,
                ]) + r" \\"
            )
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table}",
        ])
        return "\n".join(lines) + "\n"

    def _build_selector_abstention_bootstrap_ci_table(
        self,
        selector_df: pd.DataFrame,
    ) -> str:
        """
        Build the selector coverage and abstention bootstrap-CI LaTeX table.

        Args:
            selector_df: One current selector bootstrap row per dataset.

        Returns:
            str: Complete LaTeX table-star environment.
        """
        abstention_metrics = (
            ("coverage", r"\textbf{cov.}"),
            ("abstain_rate", r"\textbf{abs.}"),
            ("abstain_rate_0", r"\textbf{abs.\(_0\)}"),
            ("abstain_rate_1", r"\textbf{abs.\(_1\)}"),
        )
        lines = [
            r"\begin{table*}[!htbp]",
            r"    \caption{Selector abstention statistics with 95\% bootstrap confidence intervals reported in brackets. The table reports coverage, overall abstention rate, and class-specific abstention rates for each dataset.}",
            r"    \label{tab:selector_abstention_ci}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{6pt}",
            r"    \scalebox{0.9}{",
            r"    \begin{tabular}{lrrrr}",
            r"        \toprule",
            "        " + " & ".join([
                r"\textbf{dataset}",
                *[label for _, label in abstention_metrics],
            ]) + r" \\",
            r"        \midrule",
        ]
        for dataset_prefix in av_datasets:
            row = selector_df.loc[selector_df["dataset"].eq(dataset_prefix)].iloc[0]
            cells = [
                self._format_blackbox_metric_with_ci(
                    row[metric],
                    row[f"{metric}_ci_lower"],
                    row[f"{metric}_ci_upper"],
                    is_best=False,
                )
                for metric, _ in abstention_metrics
            ]
            lines.append(
                "        " + " & ".join([
                    self._dataset_label(dataset_prefix),
                    *cells,
                ]) + r" \\"
            )
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table*}",
        ])
        return "\n".join(lines) + "\n"

    def _build_selector_performance_bootstrap_ci_table(
        self,
        selector_df: pd.DataFrame,
    ) -> str:
        """
        Build the TRIAGE predictive-performance bootstrap-CI LaTeX table.

        Args:
            selector_df: One current selector bootstrap row per dataset.

        Returns:
            str: Complete LaTeX table-star environment.
        """
        lines = [
            r"\begin{table*}[!htbp]",
            r"    \caption{\method predictive performance with 95\% bootstrap confidence intervals reported in brackets. The table reports accuracy, macro-F1, and class-wise precision, recall, and F1-score for each dataset.}",
            r"    \label{tab:selector_performance_ci}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{3pt}",
            r"    \scalebox{0.68}{",
            r"    \begin{tabular}{lrrrrrrrr}",
            r"        \toprule",
            "        " + " & ".join([
                r"\textbf{dataset}",
                *[self.METRIC_LABELS[metric] for metric in self.METRIC_ORDER],
            ]) + r" \\",
            r"        \midrule",
        ]
        for dataset_prefix in av_datasets:
            row = selector_df.loc[selector_df["dataset"].eq(dataset_prefix)].iloc[0]
            cells = [
                self._format_blackbox_metric_with_ci(
                    row[metric],
                    row[f"{metric}_ci_lower"],
                    row[f"{metric}_ci_upper"],
                    is_best=False,
                )
                for metric in self.METRIC_ORDER
            ]
            lines.append(
                "        " + " & ".join([
                    self._dataset_label(dataset_prefix),
                    *cells,
                ]) + r" \\"
            )
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table*}",
        ])
        return "\n".join(lines) + "\n"

    def _build_selector_blackbox_baseline_bootstrap_ci_table(
        self,
        baseline_df: pd.DataFrame,
        baseline_type: str,
        caption: str,
        label: str,
    ) -> str:
        """
        Build one selector black-box baseline performance table with CIs.

        Args:
            baseline_df: Validated selector black-box baseline bootstrap rows.
            baseline_type: Internal baseline identifier to render. Supported
                values are ``accepted_subset`` and ``matched_coverage``.
            caption: Manuscript caption for the selected baseline.
            label: LaTeX label for the selected baseline.

        Returns:
            str: Complete LaTeX table environment.

        Raises:
            ValueError: If ``baseline_type`` is not supported.
        """
        supported_baselines = {"accepted_subset", "matched_coverage"}
        if baseline_type not in supported_baselines:
            raise ValueError(
                "Unsupported selector black-box baseline type for LaTeX "
                f"export: {baseline_type}."
            )

        lines = [
            r"\begin{table}[pos=H]",
            rf"    \caption{{{caption}}}",
            rf"    \label{{{label}}}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{4pt}",
            r"    \scalebox{0.68}{",
            r"    \begin{tabular}{lrrrrrrrr}",
            r"        \toprule",
            "        " + " & ".join([
                r"\textbf{dataset}",
                *[self.METRIC_LABELS[metric] for metric in self.METRIC_ORDER],
            ]) + r" \\",
            r"        \midrule",
        ]
        for dataset_prefix in av_datasets:
            row = baseline_df.loc[
                baseline_df["dataset"].eq(dataset_prefix)
                & baseline_df["baseline_type"].eq(baseline_type)
            ].iloc[0]
            cells = [
                self._format_blackbox_metric_with_ci(
                    row[metric],
                    row[f"{metric}_ci_lower"],
                    row[f"{metric}_ci_upper"],
                    is_best=False,
                )
                for metric in self.METRIC_ORDER
            ]
            lines.append(
                "        " + " & ".join([
                    self._dataset_label(dataset_prefix),
                    *cells,
                ]) + r" \\")
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table}",
        ])
        return "\n".join(lines) + "\n"

    def _build_selector_ablation_table(self, ablation_df: pd.DataFrame) -> str:
        """
        Build the selector-criteria ablation LaTeX table.

        Args:
            ablation_df: Validated selector ablation summary dataframe.

        Returns:
            str: Complete LaTeX table environment.
        """
        configuration_signals = {
            "Full": (True, True, True),
            "Model + Enhancer": (True, True, False),
            "Model + Explanation": (True, False, True),
            "Enhancer + Explanation": (False, True, True),
            "Model only": (True, False, False),
            "Enhancer only": (False, True, False),
            "Explanation only": (False, False, True),
            "No reliability signals": (False, False, False),
        }
        configuration_order = self._selector_ablation_configuration_order()
        lines = [
            r"\begin{table}",
            r"    \centering",
            r"    \caption{Ablation analysis of the selector criteria across datasets. The columns $h^B$, $h^R$, and $h^{\mathrm{exp}}$ indicate whether the corresponding black-box confidence, enhancer neighborhood consistency, and explanation-agreement criteria are active in the selector. A checkmark denotes the reference threshold $0.7$, whereas ``--'' indicates that the criterion is disabled by setting its threshold to $0$. Predictive performance is evaluated through macro-F1 ($f1_M$), class-$1$ F1-score ($f1_1$), and coverage, while explanation usage reports the percentage of instances returning only the local explainer, only the enhancer, both explanations, or abstaining.}",
            r"    \label{tab:selector_ablation}",
            r"    \setlength{\tabcolsep}{3.5pt}",
            r"    \scalebox{0.66}{",
            r"    \begin{tabular}{lcccrrrrrrr}",
            r"        \toprule",
            r"        & \multicolumn{3}{c}{\textit{selector criteria}} & \multicolumn{3}{c}{\textit{predictive performance}} & \multicolumn{4}{c}{\textit{explanation usage (\%)}} \\",
            r"        \cmidrule(lr){2-4}",
            r"        \cmidrule(lr){5-7}",
            r"        \cmidrule(lr){8-11}",
            r"        \textbf{dataset} & $h^B$ & $h^R$ & $h^{\mathrm{exp}}$ & $f1_M$ & $f1_1$ & \textbf{coverage} & \textbf{explainer} & \textbf{enhancer} & \textbf{both} & \textbf{abstain} \\",
            r"        \midrule",
        ]
        for dataset_index, dataset_prefix in enumerate(av_datasets):
            dataset_df = ablation_df.loc[
                ablation_df["dataset_prefix"].eq(dataset_prefix)
            ]
            for configuration_index, configuration in enumerate(configuration_order):
                row = dataset_df.loc[
                    dataset_df["configuration"].eq(configuration)
                ].iloc[0]
                signals = [
                    r"\checkmark" if active else "--"
                    for active in configuration_signals[configuration]
                ]
                values = [
                    self._format_decimal(row["selector_f1_macro"], decimals=3),
                    self._format_decimal(row["selector_f1_1"], decimals=3),
                    self._format_decimal(row["coverage"], decimals=3),
                    self._format_decimal(row["explainer_only_pct"], decimals=2),
                    self._format_decimal(row["enhancer_only_pct"], decimals=2),
                    self._format_decimal(row["both_pct"], decimals=2),
                    self._format_decimal(row["abstain_pct"], decimals=2),
                ]
                lines.append(
                    "        " + " & ".join([
                        (
                            rf"\multirow{{{len(configuration_order)}}}{{*}}"
                            rf"{{{self._dataset_label(dataset_prefix)}}}"
                            if configuration_index == 0 else ""
                        ),
                        *signals,
                        *values,
                    ]) + r" \\"
                )
            if dataset_index < len(av_datasets) - 1:
                lines.append(r"        \midrule")
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table}",
        ])
        return "\n".join(lines) + "\n"

    def _build_enhancer_performance_bootstrap_ci_table(
        self,
        report_df: pd.DataFrame,
    ) -> str:
        """
        Build the per-dataset enhancer performance table with bootstrap CIs.

        Args:
            report_df: Validated global enhancer bootstrap report dataframe.

        Returns:
            str: Complete LaTeX table-star environment.
        """
        self._validate_enhancer_report_rows(report_df)
        header = " & ".join([
            r"\textbf{dataset}",
            r"\textbf{enhancer}",
            *self.ENHANCER_METRIC_LABELS,
        ])
        lines = [
            r"\begin{table*}[!htbp]",
            r"    \caption{Predictive performance of the enhancer configurations across datasets, with 95\% bootstrap confidence intervals reported in brackets. The table reports class-wise precision, recall, and F1-score, together with macro-F1, accuracy, and discard ratio (\(\epsilon\)). The best point estimate for each metric within each dataset is highlighted in bold.}",
            r"    \label{tab:enhancer_metrics_bootstrap_ci}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{6pt}",
            r"    \scalebox{0.57}{",
            r"    \begin{tabular}{ccrrrrrrrrr}",
            r"        \toprule",
            "        " + header + r" \\",
            r"        \midrule",
        ]
        for dataset_index, dataset_prefix in enumerate(self.SYNTHESIZER_TABLE_ORDER):
            dataset_df = report_df.loc[report_df["dataset"].eq(dataset_prefix)]
            best_by_metric = self._best_enhancer_values(dataset_df)
            for configuration_index, configuration in enumerate(
                self.ENHANCER_CONFIGURATION_ORDER
            ):
                row = dataset_df.loc[
                    self._enhancer_configuration_mask(dataset_df, configuration)
                ].iloc[0]
                cells = [
                    self._format_blackbox_metric(
                        row["error_rate"],
                        self._is_enhancer_best(
                            row["error_rate"],
                            best_by_metric["error_rate"],
                            metric="error_rate",
                        ),
                    )
                ]
                for metric in self.ENHANCER_METRIC_ORDER[1:]:
                    cells.append(
                        self._format_blackbox_metric_with_ci(
                            row[metric],
                            row[f"{metric}_ci_lower"],
                            row[f"{metric}_ci_upper"],
                            self._is_enhancer_best(
                                row[metric],
                                best_by_metric[metric],
                                metric=metric,
                            ),
                        )
                    )
                first_column = (
                    rf"\multirow{{{len(self.ENHANCER_CONFIGURATION_ORDER)}}}{{*}}"
                    rf"{{{self._dataset_label(dataset_prefix)}}}"
                    if configuration_index == 0 else ""
                )
                lines.append(
                    "        " + " & ".join([
                        first_column,
                        self._enhancer_label(configuration),
                        *cells,
                    ]) + r" \\"
                )
            if dataset_index < len(self.SYNTHESIZER_TABLE_ORDER) - 1:
                lines.append(r"        \midrule")
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table*}",
        ])
        return "\n".join(lines) + "\n"

    def _build_enhancer_average_performance_table(
        self,
        report_df: pd.DataFrame,
    ) -> str:
        """
        Build the LaTeX table of equally weighted mean enhancer performance.

        Args:
            report_df: Validated global enhancer point-estimate report dataframe.

        Returns:
            str: Complete LaTeX table environment.
        """
        self._validate_enhancer_report_rows(report_df)
        average_rows = []
        for configuration in self.ENHANCER_AVERAGE_CONFIGURATION_ORDER:
            configuration_df = report_df.loc[
                self._enhancer_configuration_mask(report_df, configuration)
            ]
            average_rows.append({
                "configuration": configuration,
                **{
                    metric: pd.to_numeric(
                        configuration_df[metric],
                        errors="coerce",
                    ).mean()
                    for metric in self.ENHANCER_METRIC_ORDER
                },
            })
        average_df = pd.DataFrame(average_rows)
        best_by_metric = self._best_enhancer_values(average_df)
        header = " & ".join([
            r"\textbf{enhancer}",
            *self.ENHANCER_METRIC_LABELS,
        ])
        lines = [
            r"\begin{table}[!t]",
            r"    \caption{Average predictive performance of the enhancer configurations across all datasets. The best average result for each metric is highlighted in bold.}",
            r"    \label{tab:enhancers_avg_transposed}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{5pt}",
            r"    \scalebox{0.68}{",
            r"    \begin{tabular}{lrrrrrrrrr}",
            r"        \toprule",
            "        " + header + r" \\",
            r"        \midrule",
        ]
        for _, row in average_df.iterrows():
            cells = [
                self._format_blackbox_metric(
                    row[metric],
                    self._is_enhancer_best(
                        row[metric],
                        best_by_metric[metric],
                        metric=metric,
                    ),
                )
                for metric in self.ENHANCER_METRIC_ORDER
            ]
            lines.append(
                "        " + " & ".join([
                    self._enhancer_label(row["configuration"]),
                    *cells,
                ]) + r" \\"
            )
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table}",
        ])
        return "\n".join(lines) + "\n"

    def _build_blackbox_performance_table(
        self,
        report_df: pd.DataFrame,
        include_confidence_intervals: bool,
    ) -> str:
        """
        Build a black-box performance table from point estimates or bootstrap CIs.

        Args:
            report_df: Validated global black-box report dataframe.
            include_confidence_intervals: Whether table cells include bootstrap
                95% confidence intervals.

        Returns:
            str: Complete LaTeX table or table-star environment.
        """
        self._validate_blackbox_report_rows(report_df)
        table_environment = "table*" if include_confidence_intervals else "table"
        placement = "[pos=H]" if include_confidence_intervals else "[!htbp]"
        caption = (
            r"Predictive performance of the black-box classifiers across datasets, "
            r"with 95\% bootstrap confidence intervals reported in brackets. "
            r"For each dataset and model, the table reports precision (\(p\)), recall "
            r"(\(r\)), and F1-score (\(f1\)) for both the negative class (\(0\)) "
            r"and the positive class (\(1\)), together with the macro-F1 (\(f1_M\)) "
            r"and accuracy (\(acc\)). Across all datasets, class \(1\) corresponds "
            r"to the presence of the target disease or medical condition. The best point "
            r"estimate for each metric within each dataset is highlighted in bold."
            if include_confidence_intervals else
            r"Predictive performance of the black-box classifiers across datasets. "
            r"For each dataset and model, the table reports precision (\(p\)), recall "
            r"(\(r\)), and F1-score (\(f1\)) for both the negative class (\(0\)) "
            r"and the positive class (\(1\)), together with the macro-average F1-score "
            r"(\(f1_M\)) and accuracy (\(acc\)). Across all datasets, class \(1\) "
            r"corresponds to the presence of the target disease or medical condition. "
            r"The best result for each metric within each dataset is highlighted in bold."
        )
        label = (
            "tab:blackbox_metrics_bootstrap_ci"
            if include_confidence_intervals else "tab:blackbox_metrics"
        )
        scale = "0.6" if include_confidence_intervals else "0.71"
        tabcolsep = "6pt" if include_confidence_intervals else "5pt"
        header = " & ".join([
            r"\textbf{dataset}",
            r"\textbf{model}",
            *self.BLACKBOX_METRIC_LABELS,
        ])
        lines = [
            rf"\begin{{{table_environment}}}{placement}",
            r"    \caption{" + caption + r"}",
            rf"    \label{{{label}}}",
            r"    \centering",
            rf"    \setlength{{\tabcolsep}}{{{tabcolsep}}}",
            rf"    \scalebox{{{scale}}}{{",
            r"    \begin{tabular}{ccrrrrrrrr}",
            r"        \toprule",
            "        " + header + r" \\",
            r"        \midrule",
        ]

        for dataset_index, dataset_prefix in enumerate(self.SYNTHESIZER_TABLE_ORDER):
            dataset_df = report_df.loc[report_df["dataset"].eq(dataset_prefix)]
            best_by_metric = {
                metric: pd.to_numeric(dataset_df[metric], errors="coerce").max()
                for metric in self.BLACKBOX_METRIC_ORDER
            }
            for model_index, model_name in enumerate(self.BLACKBOX_MODEL_ORDER):
                row = dataset_df.loc[
                    dataset_df["model_name"].eq(model_name)
                ].iloc[0]
                cells = []
                for metric in self.BLACKBOX_METRIC_ORDER:
                    is_best = np.isclose(
                        pd.to_numeric(pd.Series([row[metric]]), errors="coerce").iloc[0],
                        best_by_metric[metric],
                        equal_nan=False,
                    )
                    if include_confidence_intervals:
                        cells.append(
                            self._format_blackbox_metric_with_ci(
                                row[metric],
                                row[f"{metric}_ci_lower"],
                                row[f"{metric}_ci_upper"],
                                is_best,
                            )
                        )
                    else:
                        cells.append(self._format_blackbox_metric(row[metric], is_best))

                first_column = (
                    rf"\multirow{{{len(self.BLACKBOX_MODEL_ORDER)}}}{{*}}"
                    rf"{{{self._dataset_label(dataset_prefix)}}}"
                    if model_index == 0 else ""
                )
                lines.append(
                    "        " + " & ".join([
                        first_column,
                        self._blackbox_model_label(model_name),
                        *cells,
                    ]) + r" \\"
                )
            if dataset_index < len(self.SYNTHESIZER_TABLE_ORDER) - 1:
                lines.append(r"        \midrule")

        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            rf"\end{{{table_environment}}}",
        ])
        return "\n".join(lines) + "\n"

    def _build_blackbox_cross_validation_table(self, cv_df: pd.DataFrame) -> str:
        """
        Build the black-box stratified cross-validation LaTeX table.

        Args:
            cv_df: Validated global cross-validation summary dataframe.

        Returns:
            str: Complete LaTeX table environment.
        """
        metric_columns = (
            "precision_0", "recall_0", "f1_0", "precision_1", "recall_1",
            "f1_1", "precision_macro", "recall_macro", "f1_macro", "accuracy",
        )
        metric_labels = (
            r"$p_0$", r"$r_0$", r"$f1_0$", r"$p_1$", r"$r_1$", r"$f1_1$",
            r"$p_M$", r"$r_M$", r"$f1_M$", r"$acc$",
        )
        lines = [
            r"\begin{table}[pos=H]",
            r"    \caption{Stratified cross-validation performance of the black-box classifiers across datasets. Results are reported as mean $\pm$ standard deviation across validation folds. For each dataset and model, the table reports precision ($p$), recall ($r$), and F1-score ($f1$) for both classes, macro-averaged precision ($p_M$), recall ($r_M$), and F1-score ($f1_M$), together with accuracy ($acc$). Across all datasets, class $1$ corresponds to the presence of the target disease or medical condition.}",
            r"    \label{tab:blackbox_cross_validation}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{3pt}",
            r"    \scalebox{0.76}{",
            r"    \begin{tabular}{ccllllllllll}",
            r"        \toprule",
            "        " + " & ".join([
                r"\textbf{dataset}",
                r"\textbf{model}",
                *metric_labels,
            ]) + r" \\",
            r"        \midrule",
        ]
        for dataset_index, dataset_prefix in enumerate(self.SYNTHESIZER_TABLE_ORDER):
            dataset_df = cv_df.loc[
                cv_df["dataset_prefix"].eq(dataset_prefix)
                & cv_df["model_prefix"].eq("balanced")
            ]
            for model_index, model_name in enumerate(self.BLACKBOX_MODEL_ORDER):
                row = dataset_df.loc[
                    dataset_df["model_name"].eq(model_name)
                ].iloc[0]
                metric_cells = [
                    self._format_mean_std_cell(
                        row[f"{metric}_mean"],
                        row[f"{metric}_std"],
                    )
                    for metric in metric_columns
                ]
                lines.append(
                    "        " + " & ".join([
                        (
                            rf"\multirow{{{len(self.BLACKBOX_MODEL_ORDER)}}}{{*}}"
                            rf"{{{self._dataset_label(dataset_prefix)}}}"
                            if model_index == 0 else ""
                        ),
                        self._blackbox_model_label(model_name),
                        *metric_cells,
                    ]) + r" \\"
                )
            if dataset_index < len(self.SYNTHESIZER_TABLE_ORDER) - 1:
                lines.append(r"        \midrule")
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table}",
        ])
        return "\n".join(lines) + "\n"

    def _build_blackbox_average_performance_table(self, report_df: pd.DataFrame) -> str:
        """
        Build the LaTeX table of equally weighted mean performance across datasets.

        Args:
            report_df: Validated global black-box point-estimate report dataframe.

        Returns:
            str: Complete LaTeX table environment.
        """
        self._validate_blackbox_report_rows(report_df)
        average_df = (
            report_df
            .groupby("model_name", as_index=False)[self.BLACKBOX_METRIC_ORDER]
            .mean()
            .set_index("model_name")
            .reindex(self.BLACKBOX_MODEL_ORDER)
        )
        best_by_metric = {
            metric: average_df[metric].max()
            for metric in self.BLACKBOX_METRIC_ORDER
        }
        header = " & ".join([
            r"\textbf{model}",
            *self.BLACKBOX_METRIC_LABELS,
        ])
        lines = [
            r"\begin{table}[!t]",
            r"    \caption{Average predictive performance of the black-box classifiers across all datasets. The best average result for each metric is highlighted in bold.}",
            r"    \label{tab:blackbox_avg_transposed}",
            r"    \centering",
            r"    \setlength{\tabcolsep}{6pt}",
            r"    \scalebox{0.75}{",
            r"    \begin{tabular}{crrrrrrrr}",
            r"        \toprule",
            "        " + header + r" \\",
            r"        \midrule",
        ]
        for model_name, row in average_df.iterrows():
            cells = [
                self._format_blackbox_metric(
                    row[metric],
                    np.isclose(row[metric], best_by_metric[metric], equal_nan=False),
                )
                for metric in self.BLACKBOX_METRIC_ORDER
            ]
            lines.append(
                "        " + " & ".join([
                    self._blackbox_model_label(model_name),
                    *cells,
                ]) + r" \\"
            )
        lines.extend([
            r"        \bottomrule",
            r"    \end{tabular}",
            r"    }",
            r"\end{table}",
        ])
        return "\n".join(lines) + "\n"

    @staticmethod
    def _enhancer_configuration_mask(
        df: pd.DataFrame,
        configuration: tuple[str, str, bool],
    ) -> pd.Series:
        """
        Return a mask selecting one enhancer/LLM/RAG configuration.

        Args:
            df: Report dataframe containing enhancer configuration metadata.
            configuration: Enhancer name, LLM name, and RAG-enabled flag.

        Returns:
            pandas.Series: Boolean mask aligned to the input dataframe.
        """
        enhancer_name, llm_name, rag = configuration
        rag_values = (
            df["rag"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"true", "1", "1.0"})
        )
        return (
            df["enhancer_name"].eq(enhancer_name)
            & df["llm_name"].eq(llm_name)
            & rag_values.eq(rag)
        )

    def _best_enhancer_values(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Compute best values for enhancer table highlighting.

        Args:
            df: Rows to compare, either for one dataset or configuration means.

        Returns:
            dict[str, float]: Minimum discard ratio and maximum value for every
            predictive metric.
        """
        return {
            metric: (
                pd.to_numeric(df[metric], errors="coerce").min()
                if metric == "error_rate"
                else pd.to_numeric(df[metric], errors="coerce").max()
            )
            for metric in self.ENHANCER_METRIC_ORDER
        }

    @staticmethod
    def _is_enhancer_best(value, best_value, metric: str) -> bool:
        """
        Determine whether an enhancer value equals the best displayed value.

        Args:
            value: Candidate point estimate.
            best_value: Best point estimate for the same comparison group.
            metric: Metric name, used to distinguish discard ratio from
                higher-is-better predictive metrics.

        Returns:
            bool: Whether the candidate should be highlighted in bold.
        """
        numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.isna(numeric_value) or pd.isna(best_value):
            return False
        return bool(np.isclose(numeric_value, best_value, equal_nan=False))

    def _enhancer_label(self, configuration: tuple[str, str, bool]) -> str:
        """
        Convert an enhancer configuration into its manuscript LaTeX command.

        Args:
            configuration: Enhancer name, LLM name, and RAG-enabled flag.

        Returns:
            str: LaTeX macro for a known enhancer configuration.

        Raises:
            ValueError: If the configuration has no manuscript command.
        """
        if configuration not in self.ENHANCER_LABELS:
            raise ValueError(
                f"Unsupported enhancer configuration for LaTeX export: {configuration}."
            )
        return self.ENHANCER_LABELS[configuration]

    @staticmethod
    def _format_faithfulness_cell(mean, std, is_best: bool) -> str:
        """
        Format a faithfulness mean and standard deviation for a LaTeX cell.

        Args:
            mean: Faithfulness mean.
            std: Faithfulness standard deviation.
            is_best: Whether the mean is best within the current dataset.

        Returns:
            str: Mean plus/minus standard-deviation cell, or N/A for missing
            values. The complete cell is bolded when requested.
        """
        values = pd.to_numeric(pd.Series([mean, std]), errors="coerce")
        if values.isna().any():
            return "N/A"
        formatted_value = (
            f"{values.iloc[0]:.3f} $\\pm$ {values.iloc[1]:.3f}"
        )
        return rf"\textbf{{{formatted_value}}}" if is_best else formatted_value

    @staticmethod
    def _format_rbo_mean_std_cell(mean, std, is_best: bool) -> str:
        """
        Format an RBO mean and standard deviation while bolding only the mean.

        Args:
            mean: RBO mean value.
            std: RBO standard deviation.
            is_best: Whether the mean is the best observed value for its
                dataset and agreement subset.

        Returns:
            str: Math-mode mean plus/minus standard-deviation cell, or N/A for
            missing values.
        """
        values = pd.to_numeric(pd.Series([mean, std]), errors="coerce")
        if values.isna().any():
            return "N/A"
        mean_text = f"{values.iloc[0]:.3f}"
        if is_best:
            mean_text = rf"\mathbf{{{mean_text}}}"
        return rf"${mean_text} \pm {values.iloc[1]:.3f}$"

    @staticmethod
    def _format_mean_std_cell(mean, std) -> str:
        """
        Format a generic mean and standard deviation in LaTeX math mode.

        Args:
            mean: Mean value to display.
            std: Standard deviation to display.

        Returns:
            str: Three-decimal mean plus/minus standard-deviation cell, or N/A
            when either value is missing.
        """
        values = pd.to_numeric(pd.Series([mean, std]), errors="coerce")
        if values.isna().any():
            return "N/A"
        return rf"${values.iloc[0]:.3f} \pm {values.iloc[1]:.3f}$"

    def _blackbox_model_label(self, model_name: str) -> str:
        """
        Convert a black-box model identifier into its manuscript LaTeX command.

        Args:
            model_name: Model identifier stored in the global report.

        Returns:
            str: LaTeX macro for a known black-box model.

        Raises:
            ValueError: If the model has no configured manuscript command.
        """
        if model_name not in self.BLACKBOX_MODEL_LABELS:
            raise ValueError(f"Unsupported black-box model for LaTeX export: {model_name}.")
        return self.BLACKBOX_MODEL_LABELS[model_name]

    @staticmethod
    def _format_blackbox_metric(value, is_best: bool) -> str:
        """
        Format a black-box point estimate and optionally highlight it in bold.

        Args:
            value: Point estimate read from a global classification report.
            is_best: Whether the point estimate is best within its dataset/metric.

        Returns:
            str: Three-decimal LaTeX table cell, or N/A for a missing value.
        """
        numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.isna(numeric_value):
            return "N/A"
        formatted_value = f"{numeric_value:.3f}"
        return rf"\textbf{{{formatted_value}}}" if is_best else formatted_value

    @classmethod
    def _format_blackbox_metric_with_ci(
        cls,
        value,
        lower,
        upper,
        is_best: bool,
    ) -> str:
        """
        Format a black-box estimate with a bootstrap confidence interval.

        Args:
            value: Point estimate read from a global bootstrap report.
            lower: Lower 95% confidence-interval bound.
            upper: Upper 95% confidence-interval bound.
            is_best: Whether the point estimate is best within its dataset/metric.

        Returns:
            str: Three-decimal point estimate and interval, or N/A for missing
            values. Only the point estimate is bolded.
        """
        values = pd.to_numeric(pd.Series([value, lower, upper]), errors="coerce")
        if values.isna().any():
            return "N/A"
        formatted_value = cls._format_blackbox_metric(values.iloc[0], is_best)
        return f"{formatted_value} [{values.iloc[1]:.3f}, {values.iloc[2]:.3f}]"

    def _dataset_label(self, dataset_prefix: str) -> str:
        """
        Convert a dataset prefix into the manuscript's LaTeX dataset command.

        Args:
            dataset_prefix: Dataset identifier stored in result CSVs.

        Returns:
            str: LaTeX macro for known datasets, otherwise an escaped identifier.
        """
        return self.DATASET_LABELS.get(dataset_prefix, dataset_prefix.replace("_", r"\_"))

    @staticmethod
    def _format_confidence_interval_cell(value, lower, upper) -> str:
        """
        Format a point estimate and confidence interval for a LaTeX table cell.

        Args:
            value: Point estimate.
            lower: Lower 95% confidence-interval bound.
            upper: Upper 95% confidence-interval bound.

        Returns:
            str: Value and interval with two decimal places, or N/A when unavailable.
        """
        values = pd.to_numeric(pd.Series([value, lower, upper]), errors="coerce")
        if values.isna().any():
            return "N/A"
        return f"{values.iloc[0]:.2f} [{values.iloc[1]:.2f}, {values.iloc[2]:.2f}]"

    @staticmethod
    def _format_integer(value) -> str:
        """
        Format a numeric count without decimal places.

        Args:
            value: Count value read from a CSV report.

        Returns:
            str: Integer string or N/A for missing values.
        """
        numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        return str(int(numeric_value)) if pd.notna(numeric_value) else "N/A"

    @staticmethod
    def _format_decimal(value, decimals: int) -> str:
        """
        Format a numeric table value with a fixed number of decimal places.

        Args:
            value: Numeric value read from a CSV report.
            decimals: Number of decimal places to display.

        Returns:
            str: Formatted decimal value, or N/A for missing values.
        """
        numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        return f"{numeric_value:.{decimals}f}" if pd.notna(numeric_value) else "N/A"

    @staticmethod
    def _format_percentage(value, decimals: int, is_proportion: bool) -> str:
        """
        Format a proportion or percentage as a LaTeX percentage.

        Args:
            value: Numeric value to format.
            decimals: Number of decimal places to display.
            is_proportion: Whether the value is in [0, 1] and must be multiplied
                by 100 before rendering.

        Returns:
            str: Percentage with an escaped LaTeX percent sign, or N/A.
        """
        numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.isna(numeric_value):
            return "N/A"
        percentage = numeric_value * 100 if is_proportion else numeric_value
        return f"{percentage:.{decimals}f}\\%"

    def _save_latex_table(self, table: str, filename: str) -> str:
        """
        Save a LaTeX table string to the dedicated results directory.

        Args:
            table: Complete LaTeX table environment.
            filename: Output filename inside results/latex_results/tables.

        Returns:
            str: Absolute path of the saved file.
        """
        return self._save_latex_fragment(table, filename, "table")

    def _save_latex_figure(self, figure: str, filename: str) -> str:
        """
        Save a LaTeX figure snippet to the dedicated images directory.

        Args:
            figure: Complete LaTeX figure environment.
            filename: Output filename inside results/latex_results/images.

        Returns:
            str: Absolute path of the saved file.
        """
        path = f"{self.dm.latex_results_images_path}{filename}"
        with open(path, "w", encoding="ascii") as output_file:
            output_file.write(figure)
        self.lm.printl(f"Saved LaTeX figure: {path}")
        return path

    def _save_latex_fragment(self, content: str, filename: str, artifact_kind: str) -> str:
        """
        Save a manuscript LaTeX fragment to the managed tables directory.

        Args:
            content: Complete LaTeX environment to write.
            filename: Destination filename for the fragment.
            artifact_kind: Human-readable fragment type used for logging.

        Returns:
            str: Absolute path of the saved fragment.
        """
        path = f"{self.dm.latex_results_tables_path}{filename}"
        with open(path, "w", encoding="ascii") as output_file:
            output_file.write(content)
        self.lm.printl(f"Saved LaTeX {artifact_kind}: {path}")
        return path
