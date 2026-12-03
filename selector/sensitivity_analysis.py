import itertools
import os
from typing import Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import PercentFormatter

from selector.core.metrics_helper import SelectorMetricsHelper
from selector.selector import Selector
from utils.checkpoint.checkpoint import Checkpoint
from utils.common_variables import (
    av_datasets,
    dpi,
    dtype,
    ind,
    selector_explanation_color_dict,
    selector_risk_coverage_component_color_dict,
    selector_sensitivity_metric_color_dict,
    selector_sensitivity_metric_label_dict,
)
from utils.decorator_definition import log_method
from utils.log_manager.log_manager import LogManager


class SelectorSensitivityAnalysis(Selector):
    """
    Evaluate selector classification-report metrics over threshold grids.

    This class reuses the final selector inputs but avoids writing one selector
    dataframe per threshold setting. It computes the selector decisions in
    memory and saves compact sensitivity CSVs under global_evaluator/selector.

    The full-grid report is the canonical sensitivity result. The one-at-a-time
    and diagonal reports are filtered views of that full grid:
    - one_at_a_time: two thresholds fixed to baseline_threshold.
    - diagonal: all three thresholds set to the same value.
    """

    RISK_SERIES_MARKERS = {
        "triage": "o",
        "blackbox": "s",
    }

    def __init__(
        self,
        ch: Checkpoint,
        lm: LogManager,
        dataset_prefix: str,
        selector_name: str,
        model_name: str,
        model_prefix: str,
        explainer_name: str,
        top_k: int,
        metric_exp_ranking: str,
        enhancer_name: str,
        llm_name: str,
        rag: bool,
        retriever_name: str,
        corpus_name: str,
        return_options: bool,
        rag_K_documents: int,
        synthesizer_name: str,
        epochs: int,
        n_samples_synthesizer: int,
        n_neighbors: int,
        metric_neighbors: str,
        aggregation_method: str,
        baseline_threshold: float = 0.7,
        threshold_values: Optional[Iterable[float]] = None,
        cuda_visible_devices: Optional[str] = "1,2,3",
        parallel: Optional[bool] = True,
    ):
        super().__init__(
            ch=ch,
            lm=lm,
            dataset_prefix=dataset_prefix,
            selector_name=selector_name,
            model_name=model_name,
            model_prefix=model_prefix,
            explainer_name=explainer_name,
            top_k=top_k,
            metric_exp_ranking=metric_exp_ranking,
            enhancer_name=enhancer_name,
            llm_name=llm_name,
            rag=rag,
            retriever_name=retriever_name,
            corpus_name=corpus_name,
            return_options=return_options,
            rag_K_documents=rag_K_documents,
            synthesizer_name=synthesizer_name,
            epochs=epochs,
            n_samples_synthesizer=n_samples_synthesizer,
            n_neighbors=n_neighbors,
            metric_neighbors=metric_neighbors,
            aggregation_method=aggregation_method,
            th_model_conf=baseline_threshold,
            th_enhancer_conf=baseline_threshold,
            th_rbo=baseline_threshold,
            cuda_visible_devices=cuda_visible_devices,
            parallel=parallel,
        )
        self.baseline_threshold = baseline_threshold
        self.threshold_values = list(threshold_values or np.round(np.arange(0.1, 1.0, 0.1), 1))
        self.metrics = SelectorMetricsHelper(self.ctx)

    @log_method
    def run_three_threshold_sensitivity_analysis(self) -> pd.DataFrame:
        """
        Run the canonical sensitivity analysis over all three thresholds.

        Evaluates the Cartesian product of ``th_model_conf``,
        ``th_enhancer_conf``, and ``th_rbo`` using ``self.threshold_values``.
        It saves the canonical full grid and the derived one-at-a-time,
        diagonal, and explanation-usage reports.

        Returns:
            pandas.DataFrame: Combined classification report containing the
            full-grid, one-at-a-time, and diagonal sensitivity views.
        """
        source_df = self._load_selector_source_dataframe()
        bb_df = self.ch.read_dataframe(
            f"{self.dm.model_path}{self.ctx.model_name}_predicted.csv",
            dtype=dtype,
        )

        full_grid = self._run_full_grid(source_df=source_df, bb_df=bb_df)
        one_at_a_time = self._derive_one_at_a_time_view(full_grid)
        diagonal = self._derive_diagonal_view(full_grid)

        self._save_report(full_grid, "selector_sensitivity_full_grid_classification_reports.csv")
        self._save_report(one_at_a_time, "selector_sensitivity_one_at_a_time_classification_reports.csv")
        self._save_report(diagonal, "selector_sensitivity_diagonal_classification_reports.csv")

        combined = pd.concat([full_grid, one_at_a_time, diagonal], ignore_index=True)
        self._save_report(combined, "selector_sensitivity_classification_reports.csv")

        usage_full_grid = self._run_explanation_usage_full_grid(source_df=source_df)
        usage_one_at_a_time = self._derive_one_at_a_time_view(usage_full_grid)
        usage_diagonal = self._derive_diagonal_view(usage_full_grid)
        self._save_usage_report(usage_full_grid, "selector_sensitivity_full_grid_explanation_usage.csv")
        self._save_usage_report(usage_one_at_a_time, "selector_sensitivity_one_at_a_time_explanation_usage.csv")
        self._save_usage_report(usage_diagonal, "selector_sensitivity_diagonal_explanation_usage.csv")
        usage_combined = pd.concat([usage_full_grid, usage_one_at_a_time, usage_diagonal], ignore_index=True)
        self._save_usage_report(usage_combined, "selector_sensitivity_explanation_usage.csv")

        self._write_output_readme()
        return combined

    @log_method
    def run_model_enhancer_threshold_sensitivity_analysis(
        self,
        fixed_rbo_threshold: float = 0.7,
        threshold_values: Optional[Iterable[float]] = None,
    ) -> pd.DataFrame:
        """
        Evaluate all model--enhancer confidence threshold pairs at fixed RBO.

        The analysis fixes ``th_rbo`` and independently varies
        ``th_model_conf`` and ``th_enhancer_conf`` over the supplied values.
        It reuses the standard selector policy and its accepted-subset metrics.
        For every configuration it also evaluates the confidence-only black-box
        baseline at TRIAGE's matched retained count. The black-box metrics are
        cached by retained count because the confidence-only subset is identical
        for configurations with the same count. When the baseline setting is
        present, it is verified against both the canonical sensitivity report
        and the matched-coverage Table 15 report.

        Args:
            fixed_rbo_threshold: Explanation-agreement threshold kept constant
                across the two-dimensional grid.
            threshold_values: Values for both confidence thresholds. When
                omitted, uses the inclusive grid ``0.0, 0.1, ..., 1.0``.

        Returns:
            pandas.DataFrame: One row per model--enhancer confidence threshold
            pair, including retained-instance counts, TRIAGE selective metrics,
            matched-coverage black-box metrics, and signed raw differences.

        Raises:
            ValueError: If threshold values are outside ``[0, 1]`` or the
                existing canonical sensitivity result cannot validate the
                reference configuration.
        """
        grid_values = self._resolve_unit_interval_threshold_values(threshold_values)
        if not 0.0 <= fixed_rbo_threshold <= 1.0:
            raise ValueError(
                "fixed_rbo_threshold must be in [0, 1]; "
                f"received {fixed_rbo_threshold}."
            )

        source_df = self._load_selector_source_dataframe()
        bb_df = self.ch.read_dataframe(
            f"{self.dm.model_path}{self.ctx.model_name}_predicted.csv",
            dtype=dtype,
        )
        threshold_settings = [
            (th_model_conf, th_enhancer_conf, fixed_rbo_threshold, None)
            for th_model_conf, th_enhancer_conf in itertools.product(
                grid_values,
                grid_values,
            )
        ]
        detailed_df = self._run_threshold_grid(
            source_df=source_df,
            bb_df=bb_df,
            threshold_settings=threshold_settings,
            analysis_type="model_enhancer_confidence_grid",
            varied_threshold="th_model_conf_th_enhancer_conf",
        )
        result_df = self._build_model_enhancer_confidence_grid_report(detailed_df)
        result_df = self._add_matched_coverage_blackbox_metrics(
            result_df=result_df,
            selector_scope_df=source_df,
            bb_df=bb_df,
        )
        if (
            np.isclose(fixed_rbo_threshold, self.baseline_threshold)
            and any(np.isclose(value, self.baseline_threshold) for value in grid_values)
        ):
            self._verify_model_enhancer_grid_reference(result_df)
            self._verify_model_enhancer_grid_matched_coverage_reference(result_df)
        else:
            self.lm.printl(
                "Skipped canonical reference verification because the grid does "
                "not include the baseline (0.7, 0.7, 0.7) setting."
            )
        self._save_model_enhancer_confidence_grid_report(result_df)
        self._write_output_readme()
        return result_df

    @log_method
    def run_target_coverage_risk_comparison(
        self,
        target_coverages: Optional[Iterable[float]] = None,
        max_coverage_distance: float = 0.05,
    ) -> pd.DataFrame:
        """Match fixed-RBO grid configurations to predefined coverage targets.

        The method reads the saved two-dimensional confidence-threshold grid;
        it does not reapply selector decisions or recompute predictive metrics.
        For each dataset and target coverage, it selects the grid configuration
        with the closest actual coverage. Equal coverage distances are resolved
        deterministically by the Euclidean distance of ``(th_model_conf,
        th_enhancer_conf)`` from the reference setting ``(0.7, 0.7)``, then by
        ascending model and enhancer thresholds. Rows farther than
        ``max_coverage_distance`` from their target are retained but marked as
        unavailable.

        Args:
            target_coverages: Requested coverage values. When omitted, uses
                ``0.1, 0.2, ..., 1.0``.
            max_coverage_distance: Maximum absolute difference between target
                and actual coverage for a selected row to be available.

        Returns:
            pandas.DataFrame: One selected configuration per dataset and target
            coverage, containing TRIAGE and matched-coverage selective risks.

        Raises:
            ValueError: If target values or the availability tolerance are
                invalid, or if the saved threshold grid is incomplete.
        """
        if max_coverage_distance < 0.0:
            raise ValueError(
                "max_coverage_distance must be non-negative; "
                f"received {max_coverage_distance}."
            )

        targets = self._resolve_target_coverage_values(target_coverages)
        grid_path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_sensitivity_model_enhancer_grid_fixed_th_rbo_0.7.csv"
        )
        if not os.path.exists(grid_path):
            raise ValueError(
                "Missing the fixed-RBO confidence-threshold grid. Run "
                "run_model_enhancer_threshold_sensitivity_analysis() first."
            )

        grid_df = self.ch.read_dataframe(grid_path, dtype=dtype)
        comparison_df = self._build_target_coverage_risk_comparison(
            grid_df=grid_df,
            target_coverages=targets,
            max_coverage_distance=max_coverage_distance,
        )
        output_path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_target_coverage_risk_comparison.csv"
        )
        self.ch.save_dataframe(comparison_df, output_path)
        self._write_output_readme()
        return comparison_df

    def _resolve_target_coverage_values(
        self,
        target_coverages: Optional[Iterable[float]],
    ) -> List[float]:
        """Validate and normalize requested target coverage values.

        Args:
            target_coverages: Optional target coverages supplied by the caller.

        Returns:
            list[float]: Sorted unique coverage targets in the interval
            ``(0, 1]``.

        Raises:
            ValueError: If no target is supplied or a target lies outside the
                allowed coverage interval.
        """
        values = (
            np.round(np.arange(0.1, 1.01, 0.1), 1)
            if target_coverages is None
            else np.asarray(list(target_coverages), dtype=float)
        )
        if values.size == 0 or not np.isfinite(values).all() or np.any(values <= 0.0) or np.any(values > 1.0):
            raise ValueError(
                "target_coverages must contain finite values in (0, 1]."
            )
        return sorted(np.unique(np.round(values, 10)).tolist())

    def _build_target_coverage_risk_comparison(
        self,
        grid_df: pd.DataFrame,
        target_coverages: Iterable[float],
        max_coverage_distance: float,
    ) -> pd.DataFrame:
        """Select one fixed-RBO grid row per dataset and target coverage.

        Args:
            grid_df: Saved model--enhancer confidence-threshold grid dataframe.
            target_coverages: Validated coverage targets to match.
            max_coverage_distance: Availability tolerance for the selected
                target-to-actual coverage difference.

        Returns:
            pandas.DataFrame: Deterministically selected risk-comparison rows.

        Raises:
            ValueError: If required grid columns are missing or the fixed-RBO
                grid does not provide exactly 121 unique configurations per
                dataset.
        """
        bb_risk_column = "matched_coverage_bb_selective_risk"
        required_columns = {
            "dataset_prefix",
            "th_model_conf",
            "th_enhancer_conf",
            "th_rbo",
            "coverage",
            "n_retained",
            "selective_risk",
            bb_risk_column,
        }
        missing_columns = required_columns.difference(grid_df.columns)
        if missing_columns:
            raise ValueError(
                "The fixed-RBO grid is missing target-coverage columns: "
                f"{sorted(missing_columns)}."
            )

        numeric_columns = required_columns.difference({"dataset_prefix"})
        prepared_df = grid_df.copy()
        for column in numeric_columns:
            prepared_df[column] = pd.to_numeric(prepared_df[column], errors="coerce")
        fixed_rbo_df = prepared_df.loc[
            np.isclose(prepared_df["th_rbo"], self.baseline_threshold)
        ].copy()

        expected_thresholds = np.round(np.arange(0.0, 1.01, 0.1), 1)
        expected_pairs = {
            (float(model_threshold), float(enhancer_threshold))
            for model_threshold, enhancer_threshold in itertools.product(
                expected_thresholds,
                expected_thresholds,
            )
        }
        rows = []
        for dataset in av_datasets:
            dataset_df = fixed_rbo_df.loc[
                fixed_rbo_df["dataset_prefix"].eq(dataset)
            ].copy()
            observed_pairs = {
                (float(model_threshold), float(enhancer_threshold))
                for model_threshold, enhancer_threshold in zip(
                    dataset_df["th_model_conf"],
                    dataset_df["th_enhancer_conf"],
                )
            }
            if len(dataset_df) != 121 or observed_pairs != expected_pairs:
                raise ValueError(
                    "Expected exactly the 121 fixed-RBO confidence-threshold "
                    f"configurations for dataset={dataset}; found {len(dataset_df)} rows."
                )

            dataset_df["_reference_distance"] = np.hypot(
                dataset_df["th_model_conf"] - self.baseline_threshold,
                dataset_df["th_enhancer_conf"] - self.baseline_threshold,
            )
            for target_coverage in target_coverages:
                candidates = dataset_df.copy()
                candidates["_coverage_distance"] = np.abs(
                    candidates["coverage"] - target_coverage
                )
                selected = candidates.sort_values(
                    [
                        "_coverage_distance",
                        "_reference_distance",
                        "th_model_conf",
                        "th_enhancer_conf",
                    ],
                    kind="mergesort",
                ).iloc[0]
                coverage_distance = float(selected["_coverage_distance"])
                triage_risk = float(selected["selective_risk"])
                blackbox_risk = float(selected[bb_risk_column])
                rows.append({
                    "dataset_prefix": dataset,
                    "target_coverage": target_coverage,
                    "actual_coverage": float(selected["coverage"]),
                    "coverage_distance": coverage_distance,
                    "is_available": coverage_distance <= max_coverage_distance + 1e-12,
                    "th_model_conf": float(selected["th_model_conf"]),
                    "th_enhancer_conf": float(selected["th_enhancer_conf"]),
                    "n_retained": int(selected["n_retained"]),
                    "selective_risk": triage_risk,
                    "bb_selective_risk": blackbox_risk,
                    "delta_selective_risk": triage_risk - blackbox_risk,
                })

        return pd.DataFrame(rows).sort_values(
            ["dataset_prefix", "target_coverage"]
        ).reset_index(drop=True)

    @log_method
    def run_component_risk_coverage_analysis(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Compute conventional risk-coverage curves for the two selector components.

        The black-box curve ranks the selector-evaluable instances by decreasing
        black-box confidence. The enhancer curve ranks the same instances by
        decreasing neighborhood consistency. For equal scores, rows are ordered
        by ascending ``original_index`` and then their source order, neither of
        which depends on true labels or prediction correctness. AURC is computed
        as the mean selective risk across all unit-spaced retained prefixes.

        Returns:
            tuple[pandas.DataFrame, pandas.DataFrame]: Prefix-level curve rows
            and one AURC summary row per component for the active dataset.

        Raises:
            ValueError: If the selector-evaluable source population is invalid
                or does not match the saved two-dimensional threshold grid.
        """
        source_df = self._load_selector_source_dataframe()
        self._verify_risk_coverage_population(source_df)

        component_definitions = [
            ("blackbox", self.ctx.model_pred_col, self.ctx.model_conf_col),
            ("enhancer", self.ctx.enhancer_pred_col, self.ctx.enhancer_conf_col),
        ]
        curve_frames = []
        aurc_rows = []
        for component, prediction_column, score_column in component_definitions:
            curve_df, aurc_row = self._build_component_risk_coverage_curve(
                source_df=source_df,
                component=component,
                prediction_column=prediction_column,
                score_column=score_column,
            )
            curve_frames.append(curve_df)
            aurc_rows.append(aurc_row)

        curves_df = pd.concat(curve_frames, ignore_index=True)
        aurc_df = pd.DataFrame(aurc_rows)
        self._save_component_risk_coverage_curves(curves_df)
        self._save_component_risk_coverage_aurc(aurc_df)
        self.plot_component_risk_coverage_curves()
        self.plot_component_risk_coverage_aurc()
        self._write_output_readme()
        return curves_df, aurc_df

    def plot_component_risk_coverage_curves(self) -> None:
        """
        Create a five-panel risk-coverage figure from saved component curves.

        The figure is created only after curve rows are available for all
        datasets, so a loop that processes the final configuration one dataset
        at a time produces one complete, consistently styled output.

        Returns:
            None: The method writes the combined figure to the managed
            risk-coverage output directory when all datasets are available.
        """
        path = (
            f"{self.dm.selector_sensitivity_analysis_component_risk_coverage_path}"
            "selector_component_risk_coverage_curves.csv"
        )
        if not os.path.exists(path):
            self.lm.printl(
                "[Warning] Missing component risk-coverage curves. Run "
                "run_component_risk_coverage_analysis() first."
            )
            return

        curves_df = self.ch.read_dataframe(path, dtype=dtype)
        available_datasets = set(curves_df["dataset_prefix"].dropna().astype(str))
        missing_datasets = [dataset for dataset in av_datasets if dataset not in available_datasets]
        if missing_datasets:
            self.lm.printl(
                "Deferred component risk-coverage plot until curves are "
                f"available for all datasets; missing: {missing_datasets}."
            )
            return

        fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=dpi)
        flat_axes = axes.flat
        for axis, dataset in zip(flat_axes, av_datasets):
            dataset_df = curves_df.loc[curves_df["dataset_prefix"].eq(dataset)]
            self._plot_component_risk_coverage_axis(
                axis=axis,
                dataset_df=dataset_df,
                dataset_title=dataset,
            )

        axes[1, 2].axis("off")
        legend_handles, _ = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            legend_handles,
            ["black-box", "enhancer"],
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=14,
            bbox_to_anchor=(0.5, 1.02),
        )
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        output_path = (
            f"{self.dm.selector_sensitivity_analysis_component_risk_coverage_path}"
            "selector_component_risk_coverage_curves.png"
        )
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        self._save_component_risk_coverage_legend()

        for dataset in av_datasets:
            dataset_df = curves_df.loc[curves_df["dataset_prefix"].eq(dataset)]
            single_fig, axis = plt.subplots(figsize=(6, 2.5), dpi=dpi)
            self._plot_component_risk_coverage_axis(
                axis=axis,
                dataset_df=dataset_df,
                dataset_title=None,
            )
            single_fig.tight_layout()
            single_path = (
                f"{self.dm.selector_sensitivity_analysis_component_risk_coverage_path}"
                f"{dataset}_component_risk_coverage.png"
            )
            single_fig.savefig(single_path, dpi=dpi, bbox_inches="tight")
            plt.close(single_fig)

    @log_method
    def plot_component_risk_coverage_aurc(self) -> None:
        """Plot standalone black-box and enhancer AURC values by dataset.

        The method reads the existing component AURC summary rather than
        recalculating any prefix risks. It waits until the summary contains
        one black-box and one enhancer value for every dataset, then writes a
        grouped bar plot and a separate shared legend.

        Returns:
            None: The AURC bar plot and its legend are saved under the
            component risk-coverage output directory.
        """
        path = (
            f"{self.dm.selector_sensitivity_analysis_component_risk_coverage_path}"
            "selector_component_risk_coverage_aurc.csv"
        )
        if not os.path.exists(path):
            self.lm.printl(
                "[Warning] Missing component AURC summary. Run "
                "run_component_risk_coverage_analysis() first."
            )
            return

        aurc_df = self.ch.read_dataframe(path, dtype=dtype).copy()
        required_columns = {"dataset_prefix", "component", "aurc"}
        missing_columns = required_columns.difference(aurc_df.columns)
        if missing_columns:
            raise ValueError(
                "Component AURC summary is missing required columns: "
                f"{sorted(missing_columns)}."
            )

        component_order = ["blackbox", "enhancer"]
        expected_index = pd.MultiIndex.from_product(
            [av_datasets, component_order],
            names=["dataset_prefix", "component"],
        )
        aurc_df["aurc"] = pd.to_numeric(aurc_df["aurc"], errors="coerce")
        plot_df = aurc_df.set_index(["dataset_prefix", "component"])["aurc"]
        if not expected_index.isin(plot_df.index).all():
            missing_pairs = expected_index[~expected_index.isin(plot_df.index)].tolist()
            self.lm.printl(
                "Deferred component AURC plot until all dataset-component "
                f"summaries are available; missing: {missing_pairs}."
            )
            return
        plot_df = plot_df.reindex(expected_index).unstack("component")
        if plot_df.isna().any().any():
            raise ValueError("Component AURC summary contains missing AURC values.")

        axis_label_fontsize = 16
        tick_fontsize = 14
        x_positions = np.arange(len(av_datasets))
        bar_width = 0.36
        fig, axis = plt.subplots(figsize=(10, 5), dpi=dpi)
        for position, component in enumerate(component_order):
            offset = (position - 0.5) * bar_width
            bars = axis.bar(
                x_positions + offset,
                plot_df[component].to_numpy(),
                width=bar_width,
                color=selector_risk_coverage_component_color_dict[component],
                label="black-box" if component == "blackbox" else "enhancer",
            )
            axis.bar_label(
                bars,
                labels=[
                    f"{value:.3f}" if value >= 0.04 else ""
                    for value in plot_df[component]
                ],
                label_type="center",
                fontsize=12,
                color="black",
            )

        axis.set_xlabel("")
        axis.set_ylabel("AURC", fontsize=axis_label_fontsize)
        axis.set_xticks(x_positions)
        axis.set_xticklabels(av_datasets, fontsize=tick_fontsize, rotation=30)
        axis.tick_params(axis="y", labelsize=tick_fontsize)
        axis.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.7)
        axis.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(
            f"{self.dm.selector_sensitivity_analysis_component_risk_coverage_path}"
            "selector_component_risk_coverage_aurc.png",
            dpi=dpi,
            bbox_inches="tight",
        )
        plt.close(fig)
        self._save_component_risk_coverage_aurc_legend(component_order)

    def _save_component_risk_coverage_aurc_legend(
        self,
        component_order: List[str],
    ) -> None:
        """Save the separate legend for the component AURC bar plot.

        Args:
            component_order: Ordered component identifiers represented by the
                grouped bars.

        Returns:
            None: A horizontal legend image is saved beside the AURC bar plot.
        """
        label_map = {"blackbox": "black-box", "enhancer": "enhancer"}
        legend_handles = [
            plt.Line2D(
                [0], [0],
                color=selector_risk_coverage_component_color_dict[component],
                lw=3,
                label=label_map[component],
            )
            for component in component_order
        ]
        self._save_standard_line_legend(
            handles=legend_handles,
            output_path=(
                f"{self.dm.selector_sensitivity_analysis_component_risk_coverage_path}"
                "selector_component_risk_coverage_aurc_legend.png"
            ),
        )

    @log_method
    def plot_diagonal_threshold_analysis(self) -> None:
        """Plot coverage and selective risk along the fixed-RBO diagonal.

        The results are extracted from the existing two-dimensional confidence
        threshold grid at ``th_model_conf == th_enhancer_conf`` and
        ``th_rbo == 0.7``. Coverage is shown for TRIAGE only because the
        matched-coverage black-box baseline has identical coverage by design.

        Returns:
            None: Combined overview figures, five title-free figures per
            metric, and separate legends are written to the sensitivity plot
            directory.

        Raises:
            ValueError: If the saved grid lacks the required metrics or the
                common thresholds from 0.0 through 1.0.
        """
        grid_path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_sensitivity_model_enhancer_grid_fixed_th_rbo_0.7.csv"
        )
        if not os.path.exists(grid_path):
            raise ValueError(
                "Missing the fixed-RBO confidence-threshold grid. Run "
                "run_model_enhancer_threshold_sensitivity_analysis() first."
            )

        grid_df = self.ch.read_dataframe(grid_path, dtype=dtype)
        diagonal_df = self._extract_fixed_rbo_diagonal_threshold_results(grid_df)
        self._save_diagonal_threshold_overview(diagonal_df, metric_name="coverage")
        self._save_diagonal_threshold_overview(diagonal_df, metric_name="selective_risk")

        for dataset in av_datasets:
            dataset_df = diagonal_df.loc[diagonal_df["dataset_prefix"].eq(dataset)]
            self._save_diagonal_threshold_single(dataset, dataset_df, metric_name="coverage")
            self._save_diagonal_threshold_single(dataset, dataset_df, metric_name="selective_risk")

    @log_method
    def plot_target_coverage_risk_comparison(self) -> None:
        """Plot target-coverage selective risks from the saved comparison CSV.

        The method reads the coverage-targeted TRIAGE versus matched-coverage
        black-box comparison prepared from the fixed-RBO threshold grid. It
        does not rerun selector decisions or recompute predictive metrics.
        Adjacent available target coverages are connected with solid segments;
        segments crossing unavailable target levels are dashed.

        Returns:
            None: A five-panel overview, five title-free dataset figures, and
            a shared legend are written under ``risk_coverage``.

        Raises:
            ValueError: If the saved comparison CSV lacks required columns or
                contains duplicate dataset-target rows.
        """
        comparison_path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_target_coverage_risk_comparison.csv"
        )
        if not os.path.exists(comparison_path):
            raise ValueError(
                "Missing target-coverage risk comparison CSV. Run "
                "run_target_coverage_risk_comparison() first."
            )

        comparison_df = self.ch.read_dataframe(comparison_path, dtype=dtype)
        self._validate_target_coverage_risk_comparison(comparison_df)
        comparison_df = comparison_df.copy()
        comparison_df["_is_available"] = self._target_coverage_availability_mask(
            comparison_df["is_available"]
        )

        fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=dpi)
        for axis, dataset in zip(axes.flat, av_datasets):
            self._plot_target_coverage_risk_axis(
                axis=axis,
                dataset_df=comparison_df.loc[
                    comparison_df["dataset_prefix"].eq(dataset)
                ],
                dataset_title=dataset,
            )
        axes[1, 2].axis("off")
        handles = self._target_coverage_risk_legend_handles()
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=len(handles),
            frameon=False,
            fontsize=14,
            bbox_to_anchor=(0.5, 1.02),
        )
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(
            f"{self.dm.selector_sensitivity_analysis_target_coverage_comparison_path}"
            "selector_target_coverage_risk_comparison.png",
            dpi=dpi,
            bbox_inches="tight",
        )
        plt.close(fig)

        for dataset in av_datasets:
            single_fig, axis = plt.subplots(figsize=(6, 2.5), dpi=dpi)
            self._plot_target_coverage_risk_axis(
                axis=axis,
                dataset_df=comparison_df.loc[
                    comparison_df["dataset_prefix"].eq(dataset)
                ],
                dataset_title=None,
            )
            single_fig.tight_layout()
            single_fig.savefig(
                f"{self.dm.selector_sensitivity_analysis_target_coverage_comparison_path}"
                f"{dataset}_target_coverage_risk_comparison.png",
                dpi=dpi,
                bbox_inches="tight",
            )
            plt.close(single_fig)

        self._save_target_coverage_risk_legend(handles)

    @staticmethod
    def _target_coverage_availability_mask(values: pd.Series) -> pd.Series:
        """Normalize CSV availability values to a boolean mask.

        Args:
            values: Availability column read from the target-coverage CSV.

        Returns:
            pandas.Series: Boolean availability values aligned to ``values``.
        """
        return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})

    def _validate_target_coverage_risk_comparison(
        self,
        comparison_df: pd.DataFrame,
    ) -> None:
        """Validate the saved target-coverage risk comparison report.

        Args:
            comparison_df: Target-coverage comparison dataframe loaded from CSV.

        Returns:
            None: The dataframe is validated in place.

        Raises:
            ValueError: If required columns are absent, datasets are missing,
                or a dataset has duplicate target coverage rows.
        """
        required_columns = {
            "dataset_prefix",
            "target_coverage",
            "is_available",
            "selective_risk",
            "bb_selective_risk",
        }
        missing_columns = required_columns.difference(comparison_df.columns)
        if missing_columns:
            raise ValueError(
                "Target-coverage comparison CSV is missing plot columns: "
                f"{sorted(missing_columns)}."
            )
        missing_datasets = [
            dataset for dataset in av_datasets
            if dataset not in set(comparison_df["dataset_prefix"].astype(str))
        ]
        if missing_datasets:
            raise ValueError(
                "Target-coverage comparison CSV is missing datasets: "
                f"{missing_datasets}."
            )
        duplicate_rows = comparison_df.duplicated(
            subset=["dataset_prefix", "target_coverage"],
            keep=False,
        )
        if duplicate_rows.any():
            raise ValueError(
                "Target-coverage comparison CSV has duplicate dataset-target rows."
            )

    def _plot_target_coverage_risk_axis(
        self,
        axis,
        dataset_df: pd.DataFrame,
        dataset_title: Optional[str],
    ) -> None:
        """Draw one TRIAGE versus matched-coverage selective-risk panel.

        Args:
            axis: Matplotlib axis on which to draw the comparison.
            dataset_df: Target-coverage comparison rows for one dataset.
            dataset_title: Optional overview title. ``None`` keeps the
                dataset-specific figure title-free.

        Returns:
            None: The supplied axis is populated and styled in place.
        """
        ordered_df = dataset_df.sort_values("target_coverage").reset_index(drop=True)
        available_df = ordered_df.loc[ordered_df["_is_available"]].copy()
        triage_color = selector_risk_coverage_component_color_dict["enhancer"]
        blackbox_color = selector_risk_coverage_component_color_dict["blackbox"]
        self._plot_target_coverage_risk_series(
            axis=axis,
            available_df=available_df,
            value_column="selective_risk",
            color=triage_color,
            marker=self.RISK_SERIES_MARKERS["triage"],
        )
        self._plot_target_coverage_risk_series(
            axis=axis,
            available_df=available_df,
            value_column="bb_selective_risk",
            color=blackbox_color,
            marker=self.RISK_SERIES_MARKERS["blackbox"],
        )
        if dataset_title is not None:
            axis.set_title(dataset_title, fontsize=16, fontweight="bold")
        axis.set_xlim(0.1, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_xticks(np.arange(0.1, 1.01, 0.1))
        axis.tick_params(axis="both", labelsize=12)
        axis.grid(linestyle="--", linewidth=0.7, alpha=0.5)
        axis.set_xlabel("target coverage", fontsize=14)
        axis.set_ylabel("selective risk", fontsize=14)

    @staticmethod
    def _plot_target_coverage_risk_series(
        axis,
        available_df: pd.DataFrame,
        value_column: str,
        color: str,
        marker: str,
    ) -> None:
        """Draw one selective-risk series with gap-aware line segments.

        Args:
            axis: Matplotlib axis on which to draw the series.
            available_df: Available rows, retaining their original sorted row
                index so unavailable target-level gaps can be identified.
            value_column: Selective-risk column to plot.
            color: Series color from the shared project palette.
            marker: Marker used to distinguish the evaluated method.

        Returns:
            None: Lines and markers for available target coverages are drawn.
        """
        valid_df = available_df.dropna(subset=[value_column]).copy()
        if valid_df.empty:
            return
        valid_df["_source_position"] = valid_df.index
        valid_df = valid_df.reset_index(drop=True)
        for row_index in range(len(valid_df) - 1):
            left = valid_df.iloc[row_index]
            right = valid_df.iloc[row_index + 1]
            linestyle = "-" if right["_source_position"] == left["_source_position"] + 1 else "--"
            axis.plot(
                [left["target_coverage"], right["target_coverage"]],
                [left[value_column], right[value_column]],
                color=color,
                linewidth=3,
                linestyle=linestyle,
            )
        axis.scatter(
            valid_df["target_coverage"],
            valid_df[value_column],
            color=color,
            marker=marker,
            s=38,
            zorder=4,
        )

    @staticmethod
    def _target_coverage_risk_legend_handles() -> list:
        """Build the shared legend for target-coverage risk comparisons.

        Returns:
            list: Matplotlib line handles for TRIAGE and the matched-coverage
            black-box baseline.
        """
        return [
            plt.Line2D(
                [0], [0],
                color=selector_risk_coverage_component_color_dict["enhancer"],
                marker=SelectorSensitivityAnalysis.RISK_SERIES_MARKERS["triage"],
                linewidth=3,
                label="TRIAGE",
            ),
            plt.Line2D(
                [0], [0],
                color=selector_risk_coverage_component_color_dict["blackbox"],
                marker=SelectorSensitivityAnalysis.RISK_SERIES_MARKERS["blackbox"],
                linewidth=3,
                label="matched-coverage BB",
            ),
        ]

    def _save_target_coverage_risk_legend(self, handles: list) -> None:
        """Save the compact shared legend for target-coverage risk plots.

        Args:
            handles: Legend handles returned by
                ``_target_coverage_risk_legend_handles``.

        Returns:
            None: The horizontal legend image is written to the managed
            target-coverage comparison directory.
        """
        self._save_standard_line_legend(
            handles=handles,
            output_path=(
                f"{self.dm.selector_sensitivity_analysis_target_coverage_comparison_path}"
                "selector_target_coverage_risk_comparison_legend.png"
            ),
        )

    def _extract_fixed_rbo_diagonal_threshold_results(
        self,
        grid_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Extract and validate the fixed-RBO common-threshold diagonal.

        Args:
            grid_df: Saved fixed-RBO model--enhancer threshold-grid dataframe.

        Returns:
            pandas.DataFrame: One row per common threshold, ordered by dataset
            and threshold.

        Raises:
            ValueError: If required columns are absent or an expected dataset
                does not include all thresholds from 0.0 to 1.0.
        """
        required_columns = [
            "dataset_prefix",
            "th_model_conf",
            "th_enhancer_conf",
            "th_rbo",
            "coverage",
            "selective_risk",
            "matched_coverage_bb_selective_risk",
        ]
        missing_columns = [column for column in required_columns if column not in grid_df.columns]
        if missing_columns:
            raise ValueError(
                "The fixed-RBO grid is missing diagonal-threshold columns: "
                f"{missing_columns}."
            )

        numeric_columns = required_columns[1:]
        out_df = grid_df.copy()
        for column in numeric_columns:
            out_df[column] = pd.to_numeric(out_df[column], errors="coerce")
        diagonal_df = out_df.loc[
            np.isclose(out_df["th_model_conf"], out_df["th_enhancer_conf"])
            & np.isclose(out_df["th_rbo"], self.baseline_threshold)
        ].copy()
        for dataset in av_datasets:
            dataset_df = diagonal_df.loc[diagonal_df["dataset_prefix"].eq(dataset)]
            expected_thresholds = np.round(np.arange(0.0, 1.01, 0.1), 1)
            observed_thresholds = np.sort(dataset_df["th_model_conf"].dropna().unique())
            if (
                len(observed_thresholds) != len(expected_thresholds)
                or not np.allclose(observed_thresholds, expected_thresholds)
            ):
                raise ValueError(
                    "Expected common thresholds 0.0--1.0 with step 0.1 for "
                    f"dataset={dataset}, found {observed_thresholds.tolist()}."
                )
            if dataset_df["th_model_conf"].duplicated().any():
                raise ValueError(
                    "Expected one fixed-RBO diagonal row per common "
                    f"threshold for dataset={dataset}."
                )
        return diagonal_df.sort_values(["dataset_prefix", "th_model_conf"]).reset_index(drop=True)

    def _plot_diagonal_threshold_axis(
        self,
        axis,
        dataset_df: pd.DataFrame,
        dataset_title: Optional[str],
        metric_name: str,
    ) -> None:
        """
        Draw a metric against the common confidence threshold.

        Args:
            axis: Matplotlib axis on which to draw the metric series.
            dataset_df: Extracted diagonal rows for one dataset.
            dataset_title: Optional overview title. ``None`` keeps a
                dataset-specific figure title-free.
            metric_name: ``"coverage"`` for TRIAGE coverage or
                ``"selective_risk"`` for TRIAGE and matched-coverage risk.

        Returns:
            None: The supplied axis is populated and styled in place.
        """
        ordered_df = dataset_df.sort_values("th_model_conf")
        triage_color = selector_risk_coverage_component_color_dict["enhancer"]
        blackbox_color = selector_risk_coverage_component_color_dict["blackbox"]
        axis.plot(
            ordered_df["th_model_conf"],
            ordered_df[metric_name],
            color=triage_color,
            marker=self.RISK_SERIES_MARKERS["triage"],
            linewidth=3,
            label="TRIAGE",
        )
        if metric_name == "selective_risk":
            axis.plot(
                ordered_df["th_model_conf"],
                ordered_df["matched_coverage_bb_selective_risk"],
                color=blackbox_color,
                marker=self.RISK_SERIES_MARKERS["blackbox"],
                linewidth=3,
                label="matched-coverage BB",
            )
        reference_df = ordered_df.loc[np.isclose(ordered_df["th_model_conf"], 0.7)]
        if len(reference_df) != 1:
            raise ValueError("Expected exactly one diagonal reference row at threshold 0.7.")
        reference = reference_df.iloc[0]
        axis.scatter(
            self.baseline_threshold,
            reference[metric_name],
            color=triage_color,
            marker=self.RISK_SERIES_MARKERS["triage"],
            s=52,
            zorder=4,
        )
        axis.scatter(
            self.baseline_threshold,
            reference[metric_name],
            facecolors="none",
            edgecolors="black",
            marker=self.RISK_SERIES_MARKERS["triage"],
            s=74,
            linewidths=0.8,
            zorder=5,
        )
        if metric_name == "selective_risk":
            axis.scatter(
                self.baseline_threshold,
                reference["matched_coverage_bb_selective_risk"],
                color=blackbox_color,
                marker=self.RISK_SERIES_MARKERS["blackbox"],
                s=52,
                zorder=4,
            )
            axis.scatter(
                self.baseline_threshold,
                reference["matched_coverage_bb_selective_risk"],
                facecolors="none",
                edgecolors="black",
                marker=self.RISK_SERIES_MARKERS["blackbox"],
                s=74,
                linewidths=0.8,
                zorder=5,
            )
        if dataset_title is not None:
            axis.set_title(dataset_title, fontsize=16, fontweight="bold")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.grid(linestyle="--", linewidth=0.7, alpha=0.5)
        axis.tick_params(axis="both", labelsize=12)
        axis.set_xticks(np.arange(0.0, 1.01, 0.2))
        axis.set_xlabel(r"common threshold $\tau_B = \tau_R$", fontsize=14)
        axis.set_ylabel(metric_name.replace("_", " "), fontsize=14)

    @staticmethod
    def _diagonal_threshold_legend_handles(include_blackbox: bool) -> list:
        """
        Build legend handles shared by diagonal-threshold figures.

        Args:
            include_blackbox: Whether to include the matched-coverage black-box
                risk series.

        Returns:
            list: Matplotlib line handles for the selected metric figure.
        """
        handles = [
            plt.Line2D(
                [0], [0],
                color=selector_risk_coverage_component_color_dict["enhancer"],
                marker=SelectorSensitivityAnalysis.RISK_SERIES_MARKERS["triage"],
                linewidth=3,
                label="TRIAGE",
            ),
        ]
        if include_blackbox:
            handles.append(plt.Line2D(
                [0], [0],
                color=selector_risk_coverage_component_color_dict["blackbox"],
                marker=SelectorSensitivityAnalysis.RISK_SERIES_MARKERS["blackbox"],
                linewidth=3,
                label="matched-coverage BB",
            ))
        return handles

    def _save_diagonal_threshold_legend(self, metric_name: str, handles: list) -> None:
        """
        Save the shared compact legend for one diagonal-threshold metric.

        Args:
            metric_name: Stable metric identifier used in the output filename.
            handles: Legend handles for the selected metric.

        Returns:
            None: The horizontal legend is written to the sensitivity plot
            directory.
        """
        legend_path = (
            f"{self.dm.selector_sensitivity_analysis_diagonal_threshold_path}"
            f"selector_diagonal_threshold_{metric_name}_legend.png"
        )
        self._save_standard_line_legend(handles=handles, output_path=legend_path)

    def _save_diagonal_threshold_overview(
        self,
        diagonal_df: pd.DataFrame,
        metric_name: str,
    ) -> None:
        """Save the five-dataset overview for one diagonal-threshold metric.

        Args:
            diagonal_df: Validated fixed-RBO diagonal rows for all datasets.
            metric_name: ``"coverage"`` or ``"selective_risk"``.

        Returns:
            None: The overview figure and its separate shared legend are saved
            to the sensitivity plot directory.
        """
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=dpi)
        for axis, dataset in zip(axes.flat, av_datasets):
            self._plot_diagonal_threshold_axis(
                axis=axis,
                dataset_df=diagonal_df.loc[diagonal_df["dataset_prefix"].eq(dataset)],
                dataset_title=dataset,
                metric_name=metric_name,
            )
        axes[1, 2].axis("off")
        handles = self._diagonal_threshold_legend_handles(
            include_blackbox=metric_name == "selective_risk"
        )
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=len(handles),
            frameon=False,
            fontsize=14,
            bbox_to_anchor=(0.5, 1.02),
        )
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(
            f"{self.dm.selector_sensitivity_analysis_diagonal_threshold_path}"
            f"selector_diagonal_threshold_{metric_name}.png",
            dpi=dpi,
            bbox_inches="tight",
        )
        plt.close(fig)
        self._save_diagonal_threshold_legend(metric_name, handles)

    def _save_diagonal_threshold_single(
        self,
        dataset: str,
        dataset_df: pd.DataFrame,
        metric_name: str,
    ) -> None:
        """Save one title-free diagonal-threshold plot for a dataset.

        Args:
            dataset: Dataset identifier used in the output filename.
            dataset_df: Validated fixed-RBO diagonal rows for that dataset.
            metric_name: ``"coverage"`` or ``"selective_risk"``.

        Returns:
            None: The title-free and legend-free figure is saved to the
            sensitivity plot directory.
        """
        fig, axis = plt.subplots(figsize=(6, 2.5), dpi=dpi)
        self._plot_diagonal_threshold_axis(
            axis=axis,
            dataset_df=dataset_df,
            dataset_title=None,
            metric_name=metric_name,
        )
        fig.tight_layout()
        fig.savefig(
            f"{self.dm.selector_sensitivity_analysis_diagonal_threshold_path}"
            f"{dataset}_diagonal_threshold_{metric_name}.png",
            dpi=dpi,
            bbox_inches="tight",
        )
        plt.close(fig)

    @staticmethod
    def _plot_component_risk_coverage_axis(
        axis,
        dataset_df: pd.DataFrame,
        dataset_title: Optional[str],
    ) -> None:
        """
        Draw black-box and enhancer risk-coverage curves on one axis.

        Args:
            axis: Matplotlib axis on which to draw the two component curves.
            dataset_df: Saved risk-coverage rows for one dataset.
            dataset_title: Optional title for overview panels. ``None`` keeps
                the dataset-specific figure title-free.

        Returns:
            None: The supplied axis is styled and populated in place.
        """
        for component in ["blackbox", "enhancer"]:
            component_df = dataset_df.loc[
                dataset_df["component"].eq(component)
            ].sort_values("coverage")
            axis.plot(
                component_df["coverage"],
                component_df["selective_risk"],
                color=selector_risk_coverage_component_color_dict[component],
                linewidth=3,
                label=component,
            )
        if dataset_title is not None:
            axis.set_title(dataset_title, fontsize=16, fontweight="bold")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.grid(linestyle="--", linewidth=0.7, alpha=0.5)
        axis.tick_params(axis="both", labelsize=12)
        axis.set_xlabel("coverage", fontsize=14)
        axis.set_ylabel("selective risk", fontsize=14)

    def _save_component_risk_coverage_legend(self) -> None:
        """
        Save the compact shared legend for component risk-coverage figures.

        Returns:
            None: The horizontal legend image is written to the managed
            risk-coverage output directory.
        """
        legend_handles = [
            plt.Line2D(
                [0], [0],
                color=selector_risk_coverage_component_color_dict[component],
                linewidth=3,
                label=label,
            )
            for component, label in [("blackbox", "black-box"), ("enhancer", "enhancer")]
        ]
        legend_path = (
            f"{self.dm.selector_sensitivity_analysis_component_risk_coverage_path}"
            "selector_component_risk_coverage_legend.png"
        )
        self._save_standard_line_legend(
            handles=legend_handles,
            output_path=legend_path,
        )

    @staticmethod
    def _save_standard_line_legend(handles: list, output_path: str) -> None:
        """Save a selector line-chart legend with the shared visual style.

        Args:
            handles: ``matplotlib.lines.Line2D`` handles already configured
                with the series colours, markers, and labels.
            output_path: Absolute path of the PNG legend to write.

        Returns:
            None: A horizontal ``6 x 0.5`` inch legend image is saved.
        """
        legend_fig = plt.figure(figsize=(6, 0.5), dpi=dpi)
        legend_axis = legend_fig.add_subplot(111)
        legend_axis.legend(
            handles=handles,
            loc="center",
            frameon=False,
            ncol=len(handles),
            fontsize=14,
        )
        legend_axis.axis("off")
        legend_fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        legend_fig.savefig(
            output_path,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0,
        )
        plt.close(legend_fig)

    def _verify_risk_coverage_population(self, source_df: pd.DataFrame) -> None:
        """
        Validate the shared population used by component risk-coverage curves.

        Args:
            source_df: Selector-evaluable rows merged from saved evaluation and
                confidence files.

        Returns:
            None: The source dataframe is validated in place.

        Raises:
            ValueError: If required rows/columns are missing, identifiers are
                not unique, or the population differs from the threshold grid.
        """
        required_columns = [
            ind,
            self.ctx.target_col,
            self.ctx.model_pred_col,
            self.ctx.model_conf_col,
            self.ctx.enhancer_pred_col,
            self.ctx.enhancer_conf_col,
        ]
        missing_columns = [column for column in required_columns if column not in source_df.columns]
        if missing_columns:
            raise ValueError(
                "Missing required component risk-coverage columns: "
                f"{missing_columns}."
            )
        if source_df.empty or source_df[ind].duplicated().any():
            raise ValueError(
                "The selector-evaluable risk-coverage population must be "
                "non-empty with unique original_index values."
            )

        numeric_columns = [
            self.ctx.target_col,
            self.ctx.model_pred_col,
            self.ctx.model_conf_col,
            self.ctx.enhancer_pred_col,
            self.ctx.enhancer_conf_col,
        ]
        invalid_columns = [
            column for column in numeric_columns
            if pd.to_numeric(source_df[column], errors="coerce").isna().any()
        ]
        if invalid_columns:
            raise ValueError(
                "The shared selector-evaluable population contains missing or "
                f"non-numeric values in: {invalid_columns}."
            )

        grid_path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_sensitivity_model_enhancer_grid_fixed_th_rbo_0.7.csv"
        )
        if not os.path.exists(grid_path):
            raise ValueError(
                "Run run_model_enhancer_threshold_sensitivity_analysis() before "
                "the component risk-coverage analysis so its evaluation population "
                "can be verified."
            )
        grid_df = self.ch.read_dataframe(grid_path, dtype=dtype)
        expected_counts = grid_df.loc[
            grid_df["dataset_prefix"].eq(self.ctx.dataset_prefix), "n_evaluated"
        ].dropna().unique()
        if len(expected_counts) != 1 or int(expected_counts[0]) != len(source_df):
            raise ValueError(
                "Component risk-coverage rows do not match the selector-evaluable "
                f"population for {self.ctx.dataset_prefix}: source={len(source_df)}, "
                f"grid_counts={expected_counts.tolist()}."
            )

    def _build_component_risk_coverage_curve(
        self,
        source_df: pd.DataFrame,
        component: str,
        prediction_column: str,
        score_column: str,
    ) -> Tuple[pd.DataFrame, dict]:
        """
        Construct one deterministic prefix risk-coverage curve and its AURC.

        Args:
            source_df: Validated selector-evaluable population.
            component: Identifier for the ranked component.
            prediction_column: Saved prediction column for the component.
            score_column: Saved confidence or consistency score used to rank.

        Returns:
            tuple[pandas.DataFrame, dict]: Prefix-level curve data and an AURC
            summary row.
        """
        tie_rule = "descending_score__ascending_original_index__ascending_source_order"
        ranked_df = source_df[[ind, self.ctx.target_col, prediction_column, score_column]].copy()
        ranked_df["_source_order"] = np.arange(len(ranked_df), dtype=int)
        ranked_df["_score"] = pd.to_numeric(ranked_df[score_column], errors="raise")
        ranked_df["_target"] = pd.to_numeric(ranked_df[self.ctx.target_col], errors="raise")
        ranked_df["_prediction"] = pd.to_numeric(ranked_df[prediction_column], errors="raise")
        ranked_df["_tie_break_original_index"] = pd.to_numeric(
            ranked_df[ind], errors="raise"
        )
        ranked_df["tie_group_size"] = ranked_df.groupby("_score")["_score"].transform("size")
        ranked_df = ranked_df.sort_values(
            ["_score", "_tie_break_original_index", "_source_order"],
            ascending=[False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
        ranked_df["rank"] = np.arange(1, len(ranked_df) + 1, dtype=int)
        ranked_df["tie_rank"] = ranked_df.groupby("_score", sort=False).cumcount() + 1
        ranked_df["_is_correct"] = ranked_df["_target"].eq(ranked_df["_prediction"])
        ranked_df["selective_accuracy"] = ranked_df["_is_correct"].cumsum() / ranked_df["rank"]
        ranked_df["selective_risk"] = 1.0 - ranked_df["selective_accuracy"]
        ranked_df["coverage"] = ranked_df["rank"] / len(ranked_df)

        curve_df = pd.DataFrame({
            "dataset_prefix": self.ctx.dataset_prefix,
            "component": component,
            "original_index": ranked_df[ind].to_numpy(),
            "rank": ranked_df["rank"].to_numpy(),
            "n_evaluated": len(ranked_df),
            "n_retained": ranked_df["rank"].to_numpy(),
            "coverage": ranked_df["coverage"].to_numpy(),
            "ranking_score": ranked_df["_score"].to_numpy(),
            "tie_group_size": ranked_df["tie_group_size"].to_numpy(),
            "tie_rank": ranked_df["tie_rank"].to_numpy(),
            "selective_accuracy": ranked_df["selective_accuracy"].to_numpy(),
            "selective_risk": ranked_df["selective_risk"].to_numpy(),
            "tie_breaking_rule": tie_rule,
        })
        aurc_row = {
            "dataset_prefix": self.ctx.dataset_prefix,
            "component": component,
            "n_evaluated": len(ranked_df),
            "n_unique_scores": int(ranked_df["_score"].nunique()),
            "n_tied_instances": int(len(ranked_df) - ranked_df["_score"].nunique()),
            "max_tie_group_size": int(ranked_df["tie_group_size"].max()),
            "aurc": float(curve_df["selective_risk"].mean()),
            "aurc_definition": "mean_selective_risk_over_unit_spaced_prefix_coverages",
            "tie_breaking_rule": tie_rule,
        }
        return curve_df, aurc_row

    def _save_component_risk_coverage_curves(self, new_df: pd.DataFrame) -> None:
        """
        Save prefix-level component risk-coverage curves with dataset replacement.

        Args:
            new_df: Curve rows for both components of the active dataset.

        Returns:
            None: The managed risk-coverage curve CSV is updated.
        """
        path = (
            f"{self.dm.selector_sensitivity_analysis_component_risk_coverage_path}"
            "selector_component_risk_coverage_curves.csv"
        )
        if os.path.exists(path):
            old_df = self.ch.read_dataframe(path, dtype=dtype)
            old_df = old_df.loc[
                ~old_df["dataset_prefix"].eq(self.ctx.dataset_prefix)
            ]
            out_df = pd.concat([old_df, new_df], ignore_index=True)
        else:
            out_df = new_df.copy()
        out_df = out_df.sort_values(["dataset_prefix", "component", "rank"]).reset_index(drop=True)
        self.ch.save_dataframe(out_df, path)

    def _save_component_risk_coverage_aurc(self, new_df: pd.DataFrame) -> None:
        """
        Save component AURC summaries with active-dataset replacement.

        Args:
            new_df: AURC rows for both components of the active dataset.

        Returns:
            None: The managed AURC summary CSV is updated.
        """
        path = (
            f"{self.dm.selector_sensitivity_analysis_component_risk_coverage_path}"
            "selector_component_risk_coverage_aurc.csv"
        )
        if os.path.exists(path):
            old_df = self.ch.read_dataframe(path, dtype=dtype)
            old_df = old_df.loc[
                ~old_df["dataset_prefix"].eq(self.ctx.dataset_prefix)
            ]
            out_df = pd.concat([old_df, new_df], ignore_index=True)
        else:
            out_df = new_df.copy()
        out_df = out_df.sort_values(["dataset_prefix", "component"]).reset_index(drop=True)
        self.ch.save_dataframe(out_df, path)

    @log_method
    def run_reliability_signal_ablation_study(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Evaluate selector ablations by disabling reliability signals in turn.

        Thresholds set to 0.0 make the corresponding reliability signal always
        pass. The saved percentage-change columns compare each ablation against
        the full method configuration at 0.7/0.7/0.7.

        Returns:
            tuple[pandas.DataFrame, pandas.DataFrame]: Classification and
            explanation-usage reports for the full method and seven ablations.
        """
        source_df = self._load_selector_source_dataframe()
        bb_df = self.ch.read_dataframe(
            f"{self.dm.model_path}{self.ctx.model_name}_predicted.csv",
            dtype=dtype,
        )

        classification_rows = []
        usage_rows = []
        for ablation_rank, configuration, th_model_conf, th_enhancer_conf, th_rbo in self._ablation_settings():
            selector_df = self._apply_thresholds(
                source_df=source_df,
                th_model_conf=th_model_conf,
                th_enhancer_conf=th_enhancer_conf,
                th_rbo=th_rbo,
            )

            report_rows = self._build_report_rows(
                selector_df=selector_df,
                bb_df=bb_df,
                analysis_type="ablation",
                varied_threshold="fixed_ablation",
                th_model_conf=th_model_conf,
                th_enhancer_conf=th_enhancer_conf,
                th_rbo=th_rbo,
            )
            for row in report_rows:
                row["ablation_rank"] = ablation_rank
                row["configuration"] = configuration
            classification_rows.extend(report_rows)

            case_rows = self._build_explanation_usage_rows(
                selector_df=selector_df,
                analysis_type="ablation",
                varied_threshold="fixed_ablation",
                th_model_conf=th_model_conf,
                th_enhancer_conf=th_enhancer_conf,
                th_rbo=th_rbo,
            )
            for row in case_rows:
                row["ablation_rank"] = ablation_rank
                row["configuration"] = configuration
            usage_rows.extend(case_rows)

        classification_df = pd.DataFrame(classification_rows)
        usage_df = pd.DataFrame(usage_rows)
        classification_df = self._add_ablation_classification_changes_vs_full_method(classification_df)
        usage_df = self._add_ablation_usage_changes_vs_full_method(usage_df)

        self._save_ablation_report(classification_df, "selector_ablation_classification_reports.csv")
        self._save_ablation_usage_report(usage_df, "selector_ablation_explanation_usage.csv")
        self._write_output_readme()
        return classification_df, usage_df

    @log_method
    def plot_three_threshold_sensitivity_analysis(
        self,
        comparison_scope: str = "accepted_subset_bb",
    ) -> None:
        """
        Plot the one-at-a-time and diagonal three-threshold sensitivity views.

        Outputs one plot per dataset and varied threshold for the one-at-a-time
        view, plus one plot per dataset for the diagonal view. Each chart shows
        selector F1 macro, selector F1 for class 1, and coverage.

        Args:
            comparison_scope: Black-box comparison scope used to select the
                canonical selector rows from the saved sensitivity report.

        Returns:
            None: The method saves plots and shared legends under the selector
            sensitivity-analysis plot directory.
        """
        one_at_a_time_path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_sensitivity_one_at_a_time_classification_reports.csv"
        )
        diagonal_path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_sensitivity_diagonal_classification_reports.csv"
        )
        if not os.path.exists(one_at_a_time_path) or not os.path.exists(diagonal_path):
            self.lm.printl("[Warning] Missing selector sensitivity CSVs. Run sensitivity analysis first.")
            return

        one_at_a_time_df = self.ch.read_dataframe(one_at_a_time_path, dtype=dtype).copy()
        diagonal_df = self.ch.read_dataframe(diagonal_path, dtype=dtype).copy()

        metric_columns = ["selector_f1-score_macro", "selector_f1-score_1", "coverage"]
        for df in [one_at_a_time_df, diagonal_df]:
            for column in metric_columns + ["th_model_conf", "th_enhancer_conf", "th_rbo"]:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        self._plot_one_at_a_time(one_at_a_time_df, comparison_scope, metric_columns)
        self._plot_diagonal(diagonal_df, comparison_scope, metric_columns)
        self._save_metric_legend()
        self.plot_explanation_usage()
        self._write_output_readme()

    @log_method
    def plot_explanation_usage(self) -> None:
        one_at_a_time_path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_sensitivity_one_at_a_time_explanation_usage.csv"
        )
        diagonal_path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_sensitivity_diagonal_explanation_usage.csv"
        )
        if not os.path.exists(one_at_a_time_path) or not os.path.exists(diagonal_path):
            self.lm.printl("[Warning] Missing selector sensitivity explanation-usage CSVs. Run sensitivity analysis first.")
            return

        one_at_a_time_df = self.ch.read_dataframe(one_at_a_time_path, dtype=dtype).copy()
        diagonal_df = self.ch.read_dataframe(diagonal_path, dtype=dtype).copy()
        for df in [one_at_a_time_df, diagonal_df]:
            for column in ["percentage", "th_model_conf", "th_enhancer_conf", "th_rbo"]:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        self._plot_explanation_usage_one_at_a_time(one_at_a_time_df)
        self._plot_explanation_usage_diagonal(diagonal_df)
        self._save_explanation_usage_legend()

    @log_method
    def plot_model_enhancer_threshold_heatmaps(self) -> None:
        """
        Save combined heatmaps for the fixed-RBO confidence-threshold grid.

        The method reads the compact model--enhancer threshold-grid CSV and
        creates one five-panel figure for TRIAGE coverage and another for the
        signed selective-risk difference between TRIAGE and the confidence-only
        matched-coverage black-box baseline. Both figures use model confidence
        on the x-axis and enhancer confidence on the y-axis.

        Returns:
            None: The method saves the combined figures in the selector
            sensitivity-analysis plot directory.

        Raises:
            ValueError: If the grid CSV is incomplete or does not contain the
                required threshold and metric columns.
        """
        path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_sensitivity_model_enhancer_grid_fixed_th_rbo_0.7.csv"
        )
        if not os.path.exists(path):
            self.lm.printl(
                "[Warning] Missing fixed-RBO model--enhancer threshold grid. "
                "Run run_model_enhancer_threshold_sensitivity_analysis first."
            )
            return

        grid_df = self.ch.read_dataframe(path, dtype=dtype).copy()
        delta_column = "difference_selective_risk_triage_minus_matched_coverage_bb"
        required_columns = {
            "dataset_prefix",
            "th_model_conf",
            "th_enhancer_conf",
            "coverage",
            delta_column,
        }
        missing_columns = required_columns.difference(grid_df.columns)
        if missing_columns:
            raise ValueError(
                "The fixed-RBO model--enhancer threshold grid is missing "
                f"required columns: {sorted(missing_columns)}."
            )

        numeric_columns = [
            "th_model_conf",
            "th_enhancer_conf",
            "coverage",
            delta_column,
        ]
        for column in numeric_columns:
            grid_df[column] = pd.to_numeric(grid_df[column], errors="coerce")

        datasets = self._dataset_order(grid_df)
        if len(datasets) != len(av_datasets):
            raise ValueError(
                "Expected fixed-RBO threshold-grid rows for all datasets; "
                f"found {datasets}."
            )

        threshold_values = sorted(
            set(grid_df["th_model_conf"].dropna()).union(
                grid_df["th_enhancer_conf"].dropna()
            )
        )
        plot_threshold_values = threshold_values
        if not plot_threshold_values:
            raise ValueError("The fixed-RBO threshold grid does not contain threshold values.")

        finite_deltas = grid_df[delta_column].replace([np.inf, -np.inf], np.nan).dropna()
        if finite_deltas.empty:
            raise ValueError("The fixed-RBO threshold grid does not contain finite risk differences.")
        risk_limit = float(finite_deltas.abs().max())
        if np.isclose(risk_limit, 0.0):
            risk_limit = 1.0

        coverage_norm = Normalize(vmin=0.0, vmax=1.0)
        risk_norm = TwoSlopeNorm(vmin=-risk_limit, vcenter=0.0, vmax=risk_limit)
        heatmap_definitions = [
            {
                "metric_column": "coverage",
                "color_map": sns.color_palette("Blues", as_cmap=True),
                "color_norm": coverage_norm,
                "colorbar_label": "coverage",
                "combined_output_name": "selector_sensitivity_model_enhancer_coverage_heatmaps.png",
                "single_output_suffix": "coverage_heatmap",
                "legend_output_name": "selector_sensitivity_model_enhancer_coverage_heatmap_legend.png",
            },
            {
                "metric_column": delta_column,
                "color_map": sns.diverging_palette(130, 10, as_cmap=True),
                "color_norm": risk_norm,
                "colorbar_label": "selective risk",
                "combined_output_name": "selector_sensitivity_model_enhancer_delta_selective_risk_heatmaps.png",
                "single_output_suffix": "delta_selective_risk_heatmap",
                "legend_output_name": "selector_sensitivity_model_enhancer_delta_selective_risk_heatmap_legend.png",
            },
        ]
        for definition in heatmap_definitions:
            self._save_threshold_heatmap_figure(
                grid_df=grid_df,
                datasets=datasets,
                threshold_values=plot_threshold_values,
                metric_column=definition["metric_column"],
                color_map=definition["color_map"],
                color_norm=definition["color_norm"],
                colorbar_label=definition["colorbar_label"],
                output_name=definition["combined_output_name"],
            )
            self._save_individual_threshold_heatmaps(
                grid_df=grid_df,
                datasets=datasets,
                threshold_values=plot_threshold_values,
                metric_column=definition["metric_column"],
                color_map=definition["color_map"],
                color_norm=definition["color_norm"],
                output_suffix=definition["single_output_suffix"],
            )
            self._save_threshold_heatmap_legend(
                color_map=definition["color_map"],
                color_norm=definition["color_norm"],
                colorbar_label=definition["colorbar_label"],
                output_name=definition["legend_output_name"],
            )
        self._write_output_readme()

    def _save_threshold_heatmap_figure(
        self,
        grid_df: pd.DataFrame,
        datasets: List[str],
        threshold_values: List[float],
        metric_column: str,
        color_map,
        color_norm: Normalize,
        colorbar_label: str,
        output_name: str,
    ) -> None:
        """
        Render and save a five-panel threshold heatmap figure.

        Args:
            grid_df: Fixed-RBO threshold-grid report containing all datasets.
            datasets: Ordered dataset identifiers to plot.
            threshold_values: Shared confidence-threshold values for both axes.
            metric_column: Grid metric shown as the heatmap cell value.
            color_map: Matplotlib-compatible sequential or diverging colormap.
            color_norm: Shared normalization applied to every dataset panel.
            colorbar_label: Label shown beside the shared colorbar.
            output_name: Destination filename inside the sensitivity plot path.

        Returns:
            None: The method writes one combined heatmap figure to disk.

        Raises:
            ValueError: If a dataset does not contain exactly one value for
                every model--enhancer threshold pair.
        """
        fig = plt.figure(figsize=(13.5, 8.2), dpi=dpi, layout="constrained")
        grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.06])
        axes_flat = [
            fig.add_subplot(grid[0, 0]),
            fig.add_subplot(grid[0, 1]),
            fig.add_subplot(grid[0, 2]),
            fig.add_subplot(grid[1, 0]),
            fig.add_subplot(grid[1, 1]),
        ]
        empty_axis = fig.add_subplot(grid[1, 2])
        colorbar_axis = fig.add_subplot(grid[:, 3])
        heatmap_image = None

        for axis, dataset in zip(axes_flat, datasets):
            pivot_df = self._threshold_heatmap_pivot(
                grid_df=grid_df,
                dataset=dataset,
                threshold_values=threshold_values,
                metric_column=metric_column,
            )

            heatmap = sns.heatmap(
                pivot_df,
                ax=axis,
                cmap=color_map,
                norm=color_norm,
                cbar=False,
                square=True,
                linewidths=0.3,
                linecolor="white",
                xticklabels=[f"{value:.1f}" for value in threshold_values],
                yticklabels=[f"{value:.1f}" for value in threshold_values],
            )
            heatmap_image = heatmap.collections[0]
            self._style_threshold_heatmap_axis(axis, dataset_title=dataset)

        empty_axis.axis("off")

        colorbar = fig.colorbar(
            heatmap_image,
            cax=colorbar_axis,
        )
        colorbar.set_label(colorbar_label, fontsize=13)
        colorbar.ax.tick_params(labelsize=12)

        out_path = f"{self.dm.selector_sensitivity_analysis_heatmap_path}{output_name}"
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    def _save_individual_threshold_heatmaps(
        self,
        grid_df: pd.DataFrame,
        datasets: List[str],
        threshold_values: List[float],
        metric_column: str,
        color_map,
        color_norm: Normalize,
        output_suffix: str,
    ) -> None:
        """
        Save one title-free heatmap for every dataset in the fixed-RBO grid.

        Args:
            grid_df: Fixed-RBO threshold-grid report containing all datasets.
            datasets: Ordered dataset identifiers to plot.
            threshold_values: Shared confidence-threshold values for both axes.
            metric_column: Grid metric shown as the heatmap cell value.
            color_map: Matplotlib-compatible sequential or diverging colormap.
            color_norm: Shared normalization applied to every dataset panel.
            output_suffix: Filename suffix identifying the plotted metric.

        Returns:
            None: One dataset-specific heatmap is written per dataset.
        """
        for dataset in datasets:
            pivot_df = self._threshold_heatmap_pivot(
                grid_df=grid_df,
                dataset=dataset,
                threshold_values=threshold_values,
                metric_column=metric_column,
            )
            fig, axis = plt.subplots(figsize=(5.0, 4.6), dpi=dpi)
            sns.heatmap(
                pivot_df,
                ax=axis,
                cmap=color_map,
                norm=color_norm,
                cbar=False,
                square=True,
                linewidths=0.35,
                linecolor="white",
                xticklabels=[f"{value:.1f}" for value in threshold_values],
                yticklabels=[f"{value:.1f}" for value in threshold_values],
            )
            self._style_threshold_heatmap_axis(axis, dataset_title=None)
            fig.tight_layout()
            out_path = (
                f"{self.dm.selector_sensitivity_analysis_heatmap_path}"
                f"{dataset}_selector_sensitivity_model_enhancer_{output_suffix}.png"
            )
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)

    def _save_threshold_heatmap_legend(
        self,
        color_map,
        color_norm: Normalize,
        colorbar_label: str,
        output_name: str,
    ) -> None:
        """
        Save the shared horizontal colorbar for one heatmap metric.

        Args:
            color_map: Matplotlib-compatible sequential or diverging colormap.
            color_norm: Normalization corresponding to the shared color scale.
            colorbar_label: Label shown below the horizontal colorbar.
            output_name: Destination filename inside the sensitivity plot path.

        Returns:
            None: The method writes one horizontal heatmap colorbar to disk.
        """
        fig, axis = plt.subplots(figsize=(7.0, 0.5), dpi=dpi)
        colorbar = fig.colorbar(
            plt.cm.ScalarMappable(norm=color_norm, cmap=color_map),
            cax=axis,
            orientation="horizontal",
        )
        colorbar.set_label(colorbar_label, fontsize=12, labelpad=2)
        colorbar.ax.tick_params(labelsize=11, pad=1)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.45)
        out_path = f"{self.dm.selector_sensitivity_analysis_heatmap_path}{output_name}"
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)

    @staticmethod
    def _style_threshold_heatmap_axis(axis, dataset_title: Optional[str]) -> None:
        """
        Apply the shared threshold labels and typography to a heatmap axis.

        Args:
            axis: Matplotlib axis containing the heatmap.
            dataset_title: Optional title for combined figures. ``None`` keeps
                a dataset-specific heatmap title-free.

        Returns:
            None: The axis is styled in place.
        """
        axis.invert_yaxis()
        if dataset_title is not None:
            axis.set_title(dataset_title, fontsize=16, fontweight="bold")
        axis.set_xlabel(r"$\tau_B$", fontsize=15)
        axis.set_ylabel(r"$\tau_R$", fontsize=15)
        axis.tick_params(axis="both", labelsize=12)
        plt.setp(axis.get_xticklabels(), rotation=0)
        plt.setp(axis.get_yticklabels(), rotation=90, va="center")

    @staticmethod
    def _threshold_heatmap_pivot(
        grid_df: pd.DataFrame,
        dataset: str,
        threshold_values: List[float],
        metric_column: str,
    ) -> pd.DataFrame:
        """
        Create and validate one dataset's square threshold-grid matrix.

        Args:
            grid_df: Fixed-RBO threshold-grid report containing all datasets.
            dataset: Dataset identifier used to select rows.
            threshold_values: Expected values on both threshold axes.
            metric_column: Grid metric converted into heatmap cell values.

        Returns:
            pandas.DataFrame: Metric matrix indexed by enhancer confidence and
            columned by model confidence.

        Raises:
            ValueError: If no usable metric values or an incomplete grid is
                found for the requested dataset.
        """
        dataset_df = grid_df.loc[grid_df["dataset_prefix"].astype(str).eq(dataset)]
        pivot_df = dataset_df.pivot_table(
            index="th_enhancer_conf",
            columns="th_model_conf",
            values=metric_column,
            aggfunc="first",
        ).reindex(index=threshold_values, columns=threshold_values)
        if pivot_df.isna().all(axis=None):
            raise ValueError(f"No usable {metric_column} values found for dataset={dataset}.")
        if pivot_df.shape != (len(threshold_values), len(threshold_values)):
            raise ValueError(
                "Expected a complete model--enhancer threshold grid for "
                f"dataset={dataset}; found shape {pivot_df.shape}."
            )
        return pivot_df

    def _run_full_grid(self, source_df: pd.DataFrame, bb_df: pd.DataFrame) -> pd.DataFrame:
        return self._run_threshold_grid(
            source_df=source_df,
            bb_df=bb_df,
            threshold_settings=self._full_grid_settings(),
            analysis_type="full_grid",
            varied_threshold="all_combinations",
        )

    def _load_selector_source_dataframe(self) -> pd.DataFrame:
        agreement_df = self.ch.read_dataframe(
            f"{self.dm.ev_agreement_csv_path}"
            f"{self.ctx.model_name}_{self.ctx.enhancer_name}_{self.ctx.llm_name}_"
            f"{str(self.ctx.rag)}_{self.ctx.retriever_name}_{self.ctx.corpus_name}_agreement_df.csv",
            dtype=dtype,
        )
        evaluator_df = self.ch.read_dataframe(
            f"{self.dm.ev_explanations_csv_path}{self.ctx.model_name}_{self.ctx.explainer_name}_evaluator_df.csv",
            dtype=dtype,
        )
        confidence_df = self.ch.read_dataframe(
            f"{self.dm.ce_enhancer_path}confidence_scores_{self.ctx.aggregation_method}.csv",
            dtype=dtype,
        )
        return agreement_df.merge(evaluator_df, on=ind, how="inner").merge(confidence_df, on=ind, how="inner")

    def _full_grid_settings(self) -> List[Tuple[float, float, float, Optional[str]]]:
        return [
            (model_th, enhancer_th, rbo_th, None)
            for model_th, enhancer_th, rbo_th in itertools.product(
                self.threshold_values,
                self.threshold_values,
                self.threshold_values,
            )
        ]

    @staticmethod
    def _resolve_unit_interval_threshold_values(
        threshold_values: Optional[Iterable[float]],
    ) -> List[float]:
        """
        Normalize and validate confidence threshold values for a unit grid.

        Args:
            threshold_values: Optional values to use for the grid. ``None``
                selects the inclusive sequence from 0.0 to 1.0 in 0.1 steps.

        Returns:
            list[float]: Sorted unique threshold values rounded to ten decimals.

        Raises:
            ValueError: If no values are supplied or any value is outside the
                closed interval from 0 to 1.
        """
        values = (
            np.round(np.arange(0.0, 1.01, 0.1), 1)
            if threshold_values is None
            else np.asarray(list(threshold_values), dtype=float)
        )
        if values.size == 0:
            raise ValueError("At least one threshold value is required.")
        if not np.isfinite(values).all() or ((values < 0.0) | (values > 1.0)).any():
            raise ValueError("All threshold values must be finite and in [0, 1].")
        return sorted({round(float(value), 10) for value in values})

    def _run_threshold_grid(
        self,
        source_df: pd.DataFrame,
        bb_df: pd.DataFrame,
        threshold_settings: List[Tuple[float, float, float, Optional[str]]],
        analysis_type: str,
        varied_threshold: Optional[str] = None,
    ) -> pd.DataFrame:
        rows = []
        for th_model_conf, th_enhancer_conf, th_rbo, setting_varied_threshold in threshold_settings:
            selector_df = self._apply_thresholds(
                source_df=source_df,
                th_model_conf=th_model_conf,
                th_enhancer_conf=th_enhancer_conf,
                th_rbo=th_rbo,
            )
            rows.extend(
                self._build_report_rows(
                    selector_df=selector_df,
                    bb_df=bb_df,
                    analysis_type=analysis_type,
                    varied_threshold=setting_varied_threshold or varied_threshold,
                    th_model_conf=th_model_conf,
                    th_enhancer_conf=th_enhancer_conf,
                    th_rbo=th_rbo,
                )
            )
        return pd.DataFrame(rows)

    def _run_explanation_usage_full_grid(self, source_df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for th_model_conf, th_enhancer_conf, th_rbo, _ in self._full_grid_settings():
            selector_df = self._apply_thresholds(
                source_df=source_df,
                th_model_conf=th_model_conf,
                th_enhancer_conf=th_enhancer_conf,
                th_rbo=th_rbo,
            )
            rows.extend(
                self._build_explanation_usage_rows(
                    selector_df=selector_df,
                    analysis_type="full_grid",
                    varied_threshold="all_combinations",
                    th_model_conf=th_model_conf,
                    th_enhancer_conf=th_enhancer_conf,
                    th_rbo=th_rbo,
                )
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _ablation_settings() -> List[Tuple[int, str, float, float, float]]:
        return [
            (1, "Full method", 0.7, 0.7, 0.7),
            (2, "w/o black-box confidence", 0.0, 0.7, 0.7),
            (3, "w/o enhancer confidence", 0.7, 0.0, 0.7),
            (4, "w/o explanation agreement", 0.7, 0.7, 0.0),
            (5, "w/o black-box + enhancer confidence", 0.0, 0.0, 0.7),
            (6, "w/o black-box confidence + explanation agreement", 0.0, 0.7, 0.0),
            (7, "w/o enhancer confidence + explanation agreement", 0.7, 0.0, 0.0),
            (8, "w/o all reliability signals", 0.0, 0.0, 0.0),
        ]

    def _derive_one_at_a_time_view(self, full_grid: pd.DataFrame) -> pd.DataFrame:
        views = []
        threshold_columns = ["th_model_conf", "th_enhancer_conf", "th_rbo"]
        for varied_column in threshold_columns:
            fixed_columns = [column for column in threshold_columns if column != varied_column]
            mask = full_grid[fixed_columns[0]].eq(self.baseline_threshold) & full_grid[fixed_columns[1]].eq(
                self.baseline_threshold
            )
            view = full_grid.loc[mask].copy()
            view["analysis_type"] = "one_at_a_time"
            view["varied_threshold"] = varied_column
            views.append(view)
        return pd.concat(views, ignore_index=True)

    def _derive_diagonal_view(self, full_grid: pd.DataFrame) -> pd.DataFrame:
        mask = (
            full_grid["th_model_conf"].eq(full_grid["th_enhancer_conf"])
            & full_grid["th_model_conf"].eq(full_grid["th_rbo"])
        )
        view = full_grid.loc[mask].copy()
        view["analysis_type"] = "diagonal"
        view["varied_threshold"] = "all_equal"
        return view

    def _plot_one_at_a_time(
        self,
        df: pd.DataFrame,
        comparison_scope: str,
        metric_columns: List[str],
    ) -> None:
        threshold_label_map = {
            "th_model_conf": "model confidence threshold",
            "th_enhancer_conf": "enhancer confidence threshold",
            "th_rbo": "RBO threshold",
        }
        for dataset in self._dataset_order(df):
            for varied_threshold, xlabel in threshold_label_map.items():
                plot_df = df[
                    (df["dataset_prefix"].astype(str) == dataset)
                    & (df["comparison_scope"].astype(str) == comparison_scope)
                    & (df["varied_threshold"].astype(str) == varied_threshold)
                ].copy()
                if plot_df.empty:
                    continue

                plot_df = plot_df.sort_values(varied_threshold)
                out_name = f"{dataset}_selector_sensitivity_{varied_threshold}.png"
                self._save_metric_linechart(
                    plot_df=plot_df,
                    x_col=varied_threshold,
                    xlabel=xlabel,
                    out_name=out_name,
                    metric_columns=metric_columns,
                )

    def _plot_diagonal(
        self,
        df: pd.DataFrame,
        comparison_scope: str,
        metric_columns: List[str],
    ) -> None:
        for dataset in self._dataset_order(df):
            plot_df = df[
                (df["dataset_prefix"].astype(str) == dataset)
                & (df["comparison_scope"].astype(str) == comparison_scope)
            ].copy()
            if plot_df.empty:
                continue

            plot_df = plot_df.sort_values("th_model_conf")
            out_name = f"{dataset}_selector_sensitivity_diagonal.png"
            self._save_metric_linechart(
                plot_df=plot_df,
                x_col="th_model_conf",
                xlabel="shared threshold",
                out_name=out_name,
                metric_columns=metric_columns,
            )

    def _plot_explanation_usage_one_at_a_time(self, df: pd.DataFrame) -> None:
        threshold_label_map = {
            "th_model_conf": "model confidence threshold",
            "th_enhancer_conf": "enhancer confidence threshold",
            "th_rbo": "RBO threshold",
        }
        for dataset in self._dataset_order(df):
            for varied_threshold, xlabel in threshold_label_map.items():
                plot_df = df[
                    (df["dataset_prefix"].astype(str) == dataset)
                    & (df["varied_threshold"].astype(str) == varied_threshold)
                ].copy()
                if plot_df.empty:
                    continue

                out_name = f"{dataset}_selector_sensitivity_explanation_usage_{varied_threshold}.png"
                self._save_explanation_usage_linechart(
                    plot_df=plot_df,
                    x_col=varied_threshold,
                    xlabel=xlabel,
                    out_name=out_name,
                )

    def _plot_explanation_usage_diagonal(self, df: pd.DataFrame) -> None:
        for dataset in self._dataset_order(df):
            plot_df = df[df["dataset_prefix"].astype(str) == dataset].copy()
            if plot_df.empty:
                continue

            out_name = f"{dataset}_selector_sensitivity_explanation_usage_diagonal.png"
            self._save_explanation_usage_linechart(
                plot_df=plot_df,
                x_col="th_model_conf",
                xlabel="shared threshold",
                out_name=out_name,
            )

    def _save_metric_linechart(
        self,
        plot_df: pd.DataFrame,
        x_col: str,
        xlabel: str,
        out_name: str,
        metric_columns: List[str],
    ) -> None:
        fig, ax = plt.subplots(figsize=(6, 2.5), dpi=dpi)
        x = pd.to_numeric(plot_df[x_col], errors="coerce")

        for metric in metric_columns:
            ax.plot(
                x,
                pd.to_numeric(plot_df[metric], errors="coerce"),
                marker=self._metric_marker(metric),
                linewidth=2.5,
                color=self._metric_color(metric),
                label=self._metric_label(metric),
            )

        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xlim(min(self.threshold_values), max(self.threshold_values))
        ax.set_ylim(0, 1.02)
        ax.set_xticks(self.threshold_values)
        ax.set_xticklabels([f"{value:.1f}" for value in self.threshold_values], fontsize=12)
        ax.tick_params(axis="y", labelsize=12)
        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.7)

        fig.tight_layout()
        out_path = (
            f"{self.dm.selector_sensitivity_analysis_predictive_performance_plot_path}"
            f"{out_name}"
        )
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    def _save_explanation_usage_linechart(
        self,
        plot_df: pd.DataFrame,
        x_col: str,
        xlabel: str,
        out_name: str,
    ) -> None:
        fig, ax = plt.subplots(figsize=(6, 2.5), dpi=dpi)
        order_cases = ["both", "explainer", "enhancer", "abstain"]

        wide_df = (
            plot_df.pivot_table(
                index=x_col,
                columns="explanation_case",
                values="percentage",
                aggfunc="mean",
            )
            .reindex(columns=order_cases)
            .reset_index()
            .sort_values(x_col)
        )

        x = pd.to_numeric(wide_df[x_col], errors="coerce")
        for case in order_cases:
            ax.plot(
                x,
                pd.to_numeric(wide_df[case], errors="coerce"),
                marker=self._explanation_usage_marker(case),
                linewidth=2.5,
                color=selector_explanation_color_dict[case],
                label=case,
            )

        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xlim(min(self.threshold_values), max(self.threshold_values))
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_xticks(self.threshold_values)
        ax.set_xticklabels([f"{value:.1f}" for value in self.threshold_values], fontsize=12)
        ax.tick_params(axis="y", labelsize=12)
        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.7)

        fig.tight_layout()
        out_path = (
            f"{self.dm.selector_sensitivity_analysis_explanation_usage_plot_path}"
            f"{out_name}"
        )
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    def _save_metric_legend(self) -> None:
        metrics = ["selector_f1-score_macro", "selector_f1-score_1", "coverage"]
        legend_handles = [
            plt.Line2D(
                [0], [0],
                color=self._metric_color(metric),
                marker=self._metric_marker(metric),
                lw=3,
                label=self._metric_label(metric),
            )
            for metric in metrics
        ]

        legend_fig = plt.figure(figsize=(6, 0.5), dpi=dpi)
        legend_ax = legend_fig.add_subplot(111)
        legend_ax.legend(
            handles=legend_handles,
            loc="center",
            frameon=False,
            ncol=len(legend_handles),
            fontsize=14,
        )
        legend_ax.axis("off")
        legend_fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

        legend_path = (
            f"{self.dm.selector_sensitivity_analysis_predictive_performance_plot_path}"
            "selector_sensitivity_metrics_legend.png"
        )
        plt.savefig(legend_path, dpi=dpi, bbox_inches="tight", pad_inches=0)
        plt.close(legend_fig)

    def _save_explanation_usage_legend(self) -> None:
        order_cases = ["both", "explainer", "enhancer", "abstain"]
        legend_handles = [
            plt.Line2D(
                [0], [0],
                color=selector_explanation_color_dict[case],
                marker=self._explanation_usage_marker(case),
                lw=3,
                label=case,
            )
            for case in order_cases
        ]

        legend_fig = plt.figure(figsize=(6, 0.5), dpi=dpi)
        legend_ax = legend_fig.add_subplot(111)
        legend_ax.legend(
            handles=legend_handles,
            loc="center",
            frameon=False,
            ncol=len(legend_handles),
            fontsize=14,
        )
        legend_ax.axis("off")
        legend_fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

        legend_path = (
            f"{self.dm.selector_sensitivity_analysis_explanation_usage_plot_path}"
            "selector_sensitivity_explanation_usage_legend.png"
        )
        plt.savefig(legend_path, dpi=dpi, bbox_inches="tight", pad_inches=0)
        plt.close(legend_fig)

    @staticmethod
    def _metric_color(metric: str) -> str:
        return selector_sensitivity_metric_color_dict[metric]

    @staticmethod
    def _metric_marker(metric: str) -> str:
        marker_map = {
            "selector_f1-score_macro": "o",
            "selector_f1-score_1": "s",
            "coverage": "^",
        }
        return marker_map[metric]

    @staticmethod
    def _metric_label(metric: str) -> str:
        return selector_sensitivity_metric_label_dict[metric]

    @staticmethod
    def _explanation_usage_marker(case: str) -> str:
        marker_map = {
            "both": "o",
            "explainer": "s",
            "enhancer": "^",
            "abstain": "D",
        }
        return marker_map[case]

    @staticmethod
    def _dataset_order(df: pd.DataFrame) -> List[str]:
        present = set(df["dataset_prefix"].astype(str))
        return [dataset for dataset in av_datasets if dataset in present]

    def _apply_thresholds(
        self,
        source_df: pd.DataFrame,
        th_model_conf: float,
        th_enhancer_conf: float,
        th_rbo: float,
    ) -> pd.DataFrame:
        df = source_df.copy()
        target = self.ctx.target_col
        pred_col = self.ctx.selector_prediction_col
        abstain_col = self.ctx.selector_is_abstain_col
        use_enhanced_col = self.ctx.selector_use_enhanced_expl_col
        use_enhancer_col = self.ctx.selector_use_enhancer_expl_col

        agree = self._as_bool(df["agree"])
        model_conf = pd.to_numeric(df[self.ctx.model_conf_col], errors="coerce")
        enhancer_conf = pd.to_numeric(df[self.ctx.enhancer_conf_col], errors="coerce")
        rbo = pd.to_numeric(df[self.ctx.metric_complete_name], errors="coerce")
        model_pred = pd.to_numeric(df[self.ctx.model_pred_col], errors="coerce")
        enhancer_pred = pd.to_numeric(df[self.ctx.enhancer_pred_col], errors="coerce")

        if self.ctx.selector_name == "simple":
            accepted = agree
            prediction = np.where(accepted, model_pred, np.nan)
            use_enhanced = accepted.copy()
            use_enhancer = accepted.copy()
        elif self.ctx.selector_name == "abstain":
            model_high = model_conf >= th_model_conf
            enhancer_high = enhancer_conf >= th_enhancer_conf
            rbo_high = rbo >= th_rbo

            agree_both_high_rbo_high = agree & model_high & enhancer_high & rbo_high
            agree_both_high_rbo_low = agree & model_high & enhancer_high & (~rbo_high)
            agree_model_high_enhancer_low_rbo_high = agree & model_high & (~enhancer_high) & rbo_high
            agree_model_high_enhancer_low_rbo_low = agree & model_high & (~enhancer_high) & (~rbo_high)
            agree_model_low_enhancer_high_rbo_high = agree & (~model_high) & enhancer_high & rbo_high

            accepted_agree = (
                agree_both_high_rbo_high
                | agree_both_high_rbo_low
                | agree_model_high_enhancer_low_rbo_high
                | agree_model_high_enhancer_low_rbo_low
                | agree_model_low_enhancer_high_rbo_high
            )
            accepted_disagree_model = (~agree) & model_high & (~enhancer_high)
            accepted_disagree_enhancer = (~agree) & (~model_high) & enhancer_high
            accepted = accepted_agree | accepted_disagree_model | accepted_disagree_enhancer

            prediction = np.full(len(df), np.nan)
            prediction[accepted_agree | accepted_disagree_model] = model_pred[accepted_agree | accepted_disagree_model]
            prediction[accepted_disagree_enhancer] = enhancer_pred[accepted_disagree_enhancer]

            use_enhanced = (
                agree_both_high_rbo_high
                | agree_both_high_rbo_low
                | agree_model_high_enhancer_low_rbo_high
                | agree_model_high_enhancer_low_rbo_low
                | agree_model_low_enhancer_high_rbo_high
                | accepted_disagree_model
            )
            use_enhancer = (
                agree_both_high_rbo_high
                | agree_model_high_enhancer_low_rbo_high
                | agree_model_low_enhancer_high_rbo_high
                | accepted_disagree_enhancer
            )
        else:
            raise ValueError(f"Unknown selector_name: {self.ctx.selector_name}")

        df[pred_col] = prediction
        df[abstain_col] = ~accepted
        df[self.ctx.selector_is_non_abstain_col] = accepted
        df[use_enhanced_col] = use_enhanced
        df[use_enhancer_col] = use_enhancer
        df[self.ctx.selector_final_correct_col] = np.where(
            accepted & pd.notna(prediction) & pd.notna(df[target]),
            prediction == pd.to_numeric(df[target], errors="coerce"),
            np.nan,
        )
        return df

    @staticmethod
    def _as_bool(series: pd.Series) -> pd.Series:
        if series.dtype == bool:
            return series
        return series.astype(str).str.lower().isin(["true", "1", "yes"])

    def _build_report_rows(
        self,
        selector_df: pd.DataFrame,
        bb_df: pd.DataFrame,
        analysis_type: str,
        varied_threshold: Optional[str],
        th_model_conf: float,
        th_enhancer_conf: float,
        th_rbo: float,
    ) -> List[dict]:
        target = self.ctx.target_col
        selector_pred_col = self.ctx.selector_prediction_col
        selector_is_abstain_col = self.ctx.selector_is_abstain_col
        bb_pred_col = self.ctx.model_pred_col

        accepted_df = selector_df.loc[~selector_df[selector_is_abstain_col]].copy()
        n_total = len(selector_df)
        n_abstain = int(selector_df[selector_is_abstain_col].sum())
        n_non_abstain = len(accepted_df)

        selector_target_num = pd.to_numeric(selector_df[target], errors="coerce")
        mask_0 = selector_target_num == 0
        mask_1 = selector_target_num == 1
        n_true_0 = int(mask_0.sum())
        n_true_1 = int(mask_1.sum())

        y_true_selector = pd.to_numeric(accepted_df[target], errors="coerce")
        y_pred_selector = pd.to_numeric(accepted_df[selector_pred_col], errors="coerce")
        selector_valid = y_true_selector.notna() & y_pred_selector.notna()
        selector_metrics = self.metrics.build_report_metrics(
            y_true_selector.loc[selector_valid],
            y_pred_selector.loc[selector_valid],
        )

        y_true_bb = pd.to_numeric(bb_df[target], errors="coerce")
        y_pred_bb = pd.to_numeric(bb_df[bb_pred_col], errors="coerce")
        bb_valid = y_true_bb.notna() & y_pred_bb.notna()
        bb_metrics_full = self.metrics.build_report_metrics(
            y_true_bb.loc[bb_valid],
            y_pred_bb.loc[bb_valid],
        )

        accepted_indices = accepted_df[ind].tolist()
        bb_accepted_df = bb_df[bb_df[ind].isin(accepted_indices)].copy()
        y_true_bb_accepted = pd.to_numeric(bb_accepted_df[target], errors="coerce")
        y_pred_bb_accepted = pd.to_numeric(bb_accepted_df[bb_pred_col], errors="coerce")
        bb_accepted_valid = y_true_bb_accepted.notna() & y_pred_bb_accepted.notna()
        bb_metrics_accepted = self.metrics.build_report_metrics(
            y_true_bb_accepted.loc[bb_accepted_valid],
            y_pred_bb_accepted.loc[bb_accepted_valid],
        )

        return [
            self._build_report_row(
                selector_df=selector_df,
                selector_metrics=selector_metrics,
                bb_metrics=bb_metrics_full,
                comparison_scope="full_dataset_bb",
                analysis_type=analysis_type,
                varied_threshold=varied_threshold,
                th_model_conf=th_model_conf,
                th_enhancer_conf=th_enhancer_conf,
                th_rbo=th_rbo,
                n_total=n_total,
                n_non_abstain=n_non_abstain,
                n_abstain=n_abstain,
                n_true_0=n_true_0,
                n_true_1=n_true_1,
                mask_0=mask_0,
                mask_1=mask_1,
            ),
            self._build_report_row(
                selector_df=selector_df,
                selector_metrics=selector_metrics,
                bb_metrics=bb_metrics_accepted,
                comparison_scope="accepted_subset_bb",
                analysis_type=analysis_type,
                varied_threshold=varied_threshold,
                th_model_conf=th_model_conf,
                th_enhancer_conf=th_enhancer_conf,
                th_rbo=th_rbo,
                n_total=n_total,
                n_non_abstain=n_non_abstain,
                n_abstain=n_abstain,
                n_true_0=n_true_0,
                n_true_1=n_true_1,
                mask_0=mask_0,
                mask_1=mask_1,
            ),
        ]

    def _build_explanation_usage_rows(
        self,
        selector_df: pd.DataFrame,
        analysis_type: str,
        varied_threshold: Optional[str],
        th_model_conf: float,
        th_enhancer_conf: float,
        th_rbo: float,
    ) -> List[dict]:
        use_enhanced_col = self.ctx.selector_use_enhanced_expl_col
        use_enhancer_col = self.ctx.selector_use_enhancer_expl_col
        order_cases = ["both", "explainer", "enhancer", "abstain"]
        n_total = len(selector_df)

        tmp_df = selector_df.copy()
        tmp_df[use_enhanced_col] = self._as_bool(tmp_df[use_enhanced_col])
        tmp_df[use_enhancer_col] = self._as_bool(tmp_df[use_enhancer_col])

        both = tmp_df[use_enhanced_col] & tmp_df[use_enhancer_col]
        explainer = tmp_df[use_enhanced_col] & (~tmp_df[use_enhancer_col])
        enhancer = (~tmp_df[use_enhanced_col]) & tmp_df[use_enhancer_col]
        abstain = (~tmp_df[use_enhanced_col]) & (~tmp_df[use_enhancer_col])

        counts = {
            "both": int(both.sum()),
            "explainer": int(explainer.sum()),
            "enhancer": int(enhancer.sum()),
            "abstain": int(abstain.sum()),
        }

        rows = []
        for case in order_cases:
            count = counts[case]
            rows.append({
                "analysis_type": analysis_type,
                "varied_threshold": varied_threshold,
                "baseline_threshold": self.baseline_threshold,
                "th_model_conf": th_model_conf,
                "th_enhancer_conf": th_enhancer_conf,
                "th_rbo": th_rbo,
                "dataset_prefix": self.ctx.dataset_prefix,
                "model_name": self.ctx.model_name,
                "model_prefix": self.ctx.model_prefix,
                "explainer_name": self.ctx.explainer_name,
                "enhancer_name": self.ctx.enhancer_name,
                "llm_name": self.ctx.llm_name,
                "rag": self.ctx.rag,
                "retriever_name": self.ctx.retriever_name,
                "corpus_name": self.ctx.corpus_name,
                "selector_name": self.ctx.selector_name,
                "metric_complete_name": self.ctx.metric_complete_name,
                "explanation_case": case,
                "count": count,
                "percentage": float(100 * count / n_total) if n_total > 0 else np.nan,
                "n_total": n_total,
            })
        return rows

    def _build_report_row(
        self,
        selector_df: pd.DataFrame,
        selector_metrics: dict,
        bb_metrics: dict,
        comparison_scope: str,
        analysis_type: str,
        varied_threshold: Optional[str],
        th_model_conf: float,
        th_enhancer_conf: float,
        th_rbo: float,
        n_total: int,
        n_non_abstain: int,
        n_abstain: int,
        n_true_0: int,
        n_true_1: int,
        mask_0: pd.Series,
        mask_1: pd.Series,
    ) -> dict:
        metrics_for_comparison = [
            "accuracy", "precision_macro", "recall_macro", "f1-score_macro",
            "precision_weighted", "recall_weighted", "f1-score_weighted",
            "precision_0", "recall_0", "f1-score_0",
            "precision_1", "recall_1", "f1-score_1",
        ]
        selector_is_abstain_col = self.ctx.selector_is_abstain_col

        row = {
            "analysis_type": analysis_type,
            "comparison_scope": comparison_scope,
            "varied_threshold": varied_threshold,
            "baseline_threshold": self.baseline_threshold,
            "th_model_conf": th_model_conf,
            "th_enhancer_conf": th_enhancer_conf,
            "th_rbo": th_rbo,
            "dataset_prefix": self.ctx.dataset_prefix,
            "model_name": self.ctx.model_name,
            "model_prefix": self.ctx.model_prefix,
            "explainer_name": self.ctx.explainer_name,
            "enhancer_name": self.ctx.enhancer_name,
            "llm_name": self.ctx.llm_name,
            "rag": self.ctx.rag,
            "retriever_name": self.ctx.retriever_name,
            "corpus_name": self.ctx.corpus_name,
            "selector_name": self.ctx.selector_name,
            "metric_complete_name": self.ctx.metric_complete_name,
            "n_total": n_total,
            "n_non_abstain": n_non_abstain,
            "n_abstain": n_abstain,
            "coverage": n_non_abstain / n_total if n_total > 0 else np.nan,
            "abstain_rate": n_abstain / n_total if n_total > 0 else np.nan,
            "abstain_rate_0": (
                float((selector_df[selector_is_abstain_col] & mask_0).sum() / n_true_0)
                if n_true_0 > 0 else np.nan
            ),
            "abstain_rate_1": (
                float((selector_df[selector_is_abstain_col] & mask_1).sum() / n_true_1)
                if n_true_1 > 0 else np.nan
            ),
        }
        row.update({f"selector_{key}": value for key, value in selector_metrics.items()})
        row.update({f"bb_{key}": value for key, value in bb_metrics.items()})
        row.update({
            f"pct_change_{metric}": self.metrics.pct_change(
                selector_metrics.get(metric),
                bb_metrics.get(metric),
            )
            for metric in metrics_for_comparison
        })
        return row

    def _build_model_enhancer_confidence_grid_report(
        self,
        detailed_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Extract compact selective metrics from the standard grid report.

        The selector metrics are identical across the two black-box comparison
        scopes emitted by ``_run_threshold_grid``. Selecting the
        ``accepted_subset_bb`` scope therefore preserves the selector result
        while retaining exactly one row per threshold pair.

        Args:
            detailed_df: Standard threshold-grid rows returned by
                ``_run_threshold_grid``.

        Returns:
            pandas.DataFrame: Compact two-threshold report with evaluated and
            retained counts, coverage, abstention, selective risk, and F1
            metrics.

        Raises:
            ValueError: If the standard grid does not contain exactly one
                accepted-subset selector result per threshold pair.
        """
        compact_df = detailed_df.loc[
            detailed_df["comparison_scope"].eq("accepted_subset_bb")
        ].copy()
        expected_rows = len(
            detailed_df.loc[
                detailed_df["comparison_scope"].eq("full_dataset_bb")
            ]
        )
        if len(compact_df) != expected_rows:
            raise ValueError(
                "Expected one accepted-subset selector row per threshold "
                f"setting; found {len(compact_df)} accepted-subset rows and "
                f"{expected_rows} full-dataset rows."
            )

        compact_df = compact_df.assign(
            n_evaluated=compact_df["n_total"].astype(int),
            n_retained=compact_df["n_non_abstain"].astype(int),
            n_abstained=compact_df["n_abstain"].astype(int),
            abstention_rate=compact_df["abstain_rate"],
            selective_accuracy=compact_df["selector_accuracy"],
            selective_macro_f1=compact_df["selector_f1-score_macro"],
            selective_f1_score_1=compact_df["selector_f1-score_1"],
        )
        compact_df["selective_risk"] = 1.0 - pd.to_numeric(
            compact_df["selective_accuracy"],
            errors="coerce",
        )

        output_columns = [
            "dataset_prefix", "th_model_conf", "th_enhancer_conf", "th_rbo",
            "n_evaluated", "n_retained", "n_abstained", "coverage",
            "abstention_rate", "selective_accuracy", "selective_risk",
            "selective_macro_f1", "selective_f1_score_1",
        ]
        return compact_df.loc[:, output_columns].sort_values(
            ["dataset_prefix", "th_model_conf", "th_enhancer_conf"]
        ).reset_index(drop=True)

    def _add_matched_coverage_blackbox_metrics(
        self,
        result_df: pd.DataFrame,
        selector_scope_df: pd.DataFrame,
        bb_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Add confidence-only black-box metrics at each TRIAGE matched coverage.

        Matched-coverage selection is delegated to the same deterministic
        helper used for Table 15. Since the selected black-box subset depends
        only on the number of TRIAGE-retained instances, metrics are cached by
        ``n_retained`` and computed once for each distinct retained count.

        Args:
            result_df: Compact threshold-grid report containing TRIAGE
                selective metrics and retained-instance counts.
            selector_scope_df: Selector-evaluable rows that define the shared
                black-box eligibility universe.
            bb_df: Black-box predictions and confidence scores.

        Returns:
            pandas.DataFrame: ``result_df`` extended with black-box selective
            metrics and signed TRIAGE-minus-matched-coverage differences.

        Raises:
            ValueError: If a threshold-grid row does not use the same
                selector-evaluable population as ``selector_scope_df``.
        """
        if not result_df["n_evaluated"].eq(len(selector_scope_df)).all():
            raise ValueError(
                "The fixed-RBO threshold grid contains a selector-evaluable "
                "count inconsistent with its source dataframe."
            )

        target = self.ctx.target_col
        bb_pred_col = self.ctx.model_pred_col
        metrics_by_retained_count = {}
        for n_retained in sorted(result_df["n_retained"].unique()):
            n_retained = int(n_retained)
            matched_bb_df = self._analysis._matched_coverage_blackbox_subset(
                df_selector=selector_scope_df,
                df_bb=bb_df,
                n_non_abstain=n_retained,
            )
            y_true = pd.to_numeric(matched_bb_df[target], errors="coerce")
            y_pred = pd.to_numeric(matched_bb_df[bb_pred_col], errors="coerce")
            valid_mask = y_true.notna() & y_pred.notna()
            metrics_by_retained_count[n_retained] = self.metrics.build_report_metrics(
                y_true.loc[valid_mask],
                y_pred.loc[valid_mask],
            )

        out_df = result_df.copy()
        out_df["matched_coverage_bb_selective_accuracy"] = out_df["n_retained"].map(
            lambda n_retained: metrics_by_retained_count[int(n_retained)]["accuracy"]
        )
        out_df["matched_coverage_bb_selective_macro_f1"] = out_df["n_retained"].map(
            lambda n_retained: metrics_by_retained_count[int(n_retained)]["f1-score_macro"]
        )
        out_df["matched_coverage_bb_selective_f1_score_1"] = out_df["n_retained"].map(
            lambda n_retained: metrics_by_retained_count[int(n_retained)]["f1-score_1"]
        )
        out_df["matched_coverage_bb_selective_risk"] = 1.0 - pd.to_numeric(
            out_df["matched_coverage_bb_selective_accuracy"],
            errors="coerce",
        )

        out_df["difference_selective_risk_triage_minus_matched_coverage_bb"] = (
            out_df["selective_risk"]
            - out_df["matched_coverage_bb_selective_risk"]
        )
        out_df["difference_selective_macro_f1_triage_minus_matched_coverage_bb"] = (
            out_df["selective_macro_f1"]
            - out_df["matched_coverage_bb_selective_macro_f1"]
        )
        out_df["difference_selective_f1_score_1_triage_minus_matched_coverage_bb"] = (
            out_df["selective_f1_score_1"]
            - out_df["matched_coverage_bb_selective_f1_score_1"]
        )
        return out_df

    def _verify_model_enhancer_grid_reference(self, result_df: pd.DataFrame) -> None:
        """
        Verify the 0.7/0.7/0.7 grid result against canonical sensitivity data.

        Args:
            result_df: Compact model--enhancer confidence-grid report.

        Raises:
            ValueError: If the reference row is unavailable, duplicated, or
                differs from the existing canonical sensitivity report.
        """
        reference_mask = (
            np.isclose(result_df["th_model_conf"], self.baseline_threshold)
            & np.isclose(result_df["th_enhancer_conf"], self.baseline_threshold)
            & np.isclose(result_df["th_rbo"], self.baseline_threshold)
        )
        reference_rows = result_df.loc[reference_mask]
        if len(reference_rows) != 1:
            raise ValueError(
                "Expected exactly one model--enhancer grid reference row at "
                f"({self.baseline_threshold}, {self.baseline_threshold}, "
                f"{self.baseline_threshold}); found {len(reference_rows)}."
            )

        canonical_path = (
            f"{self.dm.selector_sensitivity_analysis_path}"
            "selector_sensitivity_full_grid_classification_reports.csv"
        )
        if not os.path.exists(canonical_path):
            raise ValueError(
                "Cannot verify the model--enhancer grid reference because the "
                "canonical selector sensitivity report is missing. Run "
                "SelectorSensitivityAnalysis.run_three_threshold_sensitivity_analysis() first."
            )

        canonical_df = self.ch.read_dataframe(canonical_path, dtype=dtype)
        canonical_mask = (
            canonical_df["dataset_prefix"].eq(self.ctx.dataset_prefix)
            & canonical_df["comparison_scope"].eq("accepted_subset_bb")
            & np.isclose(canonical_df["th_model_conf"], self.baseline_threshold)
            & np.isclose(canonical_df["th_enhancer_conf"], self.baseline_threshold)
            & np.isclose(canonical_df["th_rbo"], self.baseline_threshold)
        )
        canonical_rows = canonical_df.loc[canonical_mask]
        if len(canonical_rows) != 1:
            raise ValueError(
                "Expected exactly one canonical sensitivity reference row for "
                f"dataset={self.ctx.dataset_prefix}; found {len(canonical_rows)}."
            )

        observed = reference_rows.iloc[0]
        expected = canonical_rows.iloc[0]
        metric_mapping = {
            "n_evaluated": "n_total",
            "n_retained": "n_non_abstain",
            "n_abstained": "n_abstain",
            "coverage": "coverage",
            "abstention_rate": "abstain_rate",
            "selective_accuracy": "selector_accuracy",
            "selective_macro_f1": "selector_f1-score_macro",
            "selective_f1_score_1": "selector_f1-score_1",
        }
        mismatches = []
        for result_column, canonical_column in metric_mapping.items():
            actual_value = pd.to_numeric(
                pd.Series([observed[result_column]]),
                errors="coerce",
            ).iloc[0]
            expected_value = pd.to_numeric(
                pd.Series([expected[canonical_column]]),
                errors="coerce",
            ).iloc[0]
            if not np.isclose(actual_value, expected_value, equal_nan=True):
                mismatches.append(
                    f"{result_column}: grid={actual_value}, canonical={expected_value}"
                )
        if mismatches:
            raise ValueError(
                "The model--enhancer grid reference configuration does not "
                "reproduce the canonical sensitivity result: "
                + "; ".join(mismatches)
            )
        self.lm.printl(
            "Verified selector model--enhancer confidence grid reference "
            f"({self.baseline_threshold}, {self.baseline_threshold}, "
            f"{self.baseline_threshold}) for {self.ctx.dataset_prefix}."
        )

    def _verify_model_enhancer_grid_matched_coverage_reference(
        self,
        result_df: pd.DataFrame,
    ) -> None:
        """
        Verify reference matched-coverage metrics against the Table 15 report.

        Args:
            result_df: Compact model--enhancer confidence-grid report extended
                with matched-coverage black-box metric columns.

        Raises:
            ValueError: If the reference row is unavailable, duplicated, or
                differs from the saved matched-coverage baseline report.
        """
        reference_mask = (
            np.isclose(result_df["th_model_conf"], self.baseline_threshold)
            & np.isclose(result_df["th_enhancer_conf"], self.baseline_threshold)
            & np.isclose(result_df["th_rbo"], self.baseline_threshold)
        )
        reference_rows = result_df.loc[reference_mask]
        if len(reference_rows) != 1:
            raise ValueError(
                "Expected exactly one matched-coverage reference row at "
                f"({self.baseline_threshold}, {self.baseline_threshold}, "
                f"{self.baseline_threshold}); found {len(reference_rows)}."
            )

        path = (
            f"{self.dm.selector_path}"
            "selector_classification_reports_matched_coverage_bb.csv"
        )
        if not os.path.exists(path):
            raise ValueError(
                "Cannot verify the matched-coverage reference because the "
                "Table 15 baseline report is missing. Run "
                "Selector.save_selector_classification_report() first."
            )

        baseline_df = self.ch.read_dataframe(path, dtype=dtype)
        metadata_columns = {
            "dataset_prefix": self.ctx.dataset_prefix,
            "model_name": self.ctx.model_name,
            "model_prefix": self.ctx.model_prefix,
            "explainer_name": self.ctx.explainer_name,
            "enhancer_name": self.ctx.enhancer_name,
            "llm_name": self.ctx.llm_name,
            "retriever_name": self.ctx.retriever_name,
            "corpus_name": self.ctx.corpus_name,
            "selector_name": self.ctx.selector_name,
            "metric_complete_name": self.ctx.metric_complete_name,
        }
        baseline_mask = pd.Series(True, index=baseline_df.index)
        for column, value in metadata_columns.items():
            baseline_mask &= baseline_df[column].eq(value)
        baseline_mask &= self._as_bool(baseline_df["rag"]).eq(bool(self.ctx.rag))
        baseline_rows = baseline_df.loc[baseline_mask]
        if len(baseline_rows) != 1:
            raise ValueError(
                "Expected exactly one Table 15 matched-coverage row for "
                f"dataset={self.ctx.dataset_prefix}; found {len(baseline_rows)}."
            )

        observed = reference_rows.iloc[0]
        expected = baseline_rows.iloc[0]
        expected_risk = 1.0 - pd.to_numeric(
            pd.Series([expected["bb_accuracy"]]),
            errors="coerce",
        ).iloc[0]
        metric_mapping = {
            "n_evaluated": "n_total",
            "n_retained": "n_non_abstain",
            "matched_coverage_bb_selective_accuracy": "bb_accuracy",
            "matched_coverage_bb_selective_macro_f1": "bb_f1-score_macro",
            "matched_coverage_bb_selective_f1_score_1": "bb_f1-score_1",
        }
        mismatches = []
        for result_column, baseline_column in metric_mapping.items():
            actual_value = pd.to_numeric(
                pd.Series([observed[result_column]]),
                errors="coerce",
            ).iloc[0]
            expected_value = pd.to_numeric(
                pd.Series([expected[baseline_column]]),
                errors="coerce",
            ).iloc[0]
            if not np.isclose(actual_value, expected_value, equal_nan=True):
                mismatches.append(
                    f"{result_column}: grid={actual_value}, table_15={expected_value}"
                )

        derived_mapping = {
            "matched_coverage_bb_selective_risk": expected_risk,
            "difference_selective_risk_triage_minus_matched_coverage_bb": (
                (1.0 - pd.to_numeric(pd.Series([expected["selector_accuracy"]]), errors="coerce").iloc[0])
                - expected_risk
            ),
            "difference_selective_macro_f1_triage_minus_matched_coverage_bb": (
                pd.to_numeric(pd.Series([expected["selector_f1-score_macro"]]), errors="coerce").iloc[0]
                - pd.to_numeric(pd.Series([expected["bb_f1-score_macro"]]), errors="coerce").iloc[0]
            ),
            "difference_selective_f1_score_1_triage_minus_matched_coverage_bb": (
                pd.to_numeric(pd.Series([expected["selector_f1-score_1"]]), errors="coerce").iloc[0]
                - pd.to_numeric(pd.Series([expected["bb_f1-score_1"]]), errors="coerce").iloc[0]
            ),
        }
        for result_column, expected_value in derived_mapping.items():
            actual_value = pd.to_numeric(
                pd.Series([observed[result_column]]),
                errors="coerce",
            ).iloc[0]
            if not np.isclose(actual_value, expected_value, equal_nan=True):
                mismatches.append(
                    f"{result_column}: grid={actual_value}, table_15={expected_value}"
                )
        if mismatches:
            raise ValueError(
                "The model--enhancer grid matched-coverage reference does not "
                "reproduce the Table 15 baseline: "
                + "; ".join(mismatches)
            )
        self.lm.printl(
            "Verified matched-coverage black-box reference for selector "
            f"model--enhancer grid on {self.ctx.dataset_prefix}."
        )

    def _add_ablation_classification_changes_vs_full_method(self, df: pd.DataFrame) -> pd.DataFrame:
        out_df = df.copy()
        old_pct_cols = [column for column in out_df.columns if column.startswith("pct_change_")]
        out_df = out_df.drop(columns=old_pct_cols)

        metric_columns = [
            "coverage",
            "abstain_rate",
            "abstain_rate_0",
            "abstain_rate_1",
            "selector_accuracy",
            "selector_precision_macro",
            "selector_recall_macro",
            "selector_f1-score_macro",
            "selector_precision_weighted",
            "selector_recall_weighted",
            "selector_f1-score_weighted",
            "selector_precision_0",
            "selector_recall_0",
            "selector_f1-score_0",
            "selector_precision_1",
            "selector_recall_1",
            "selector_f1-score_1",
        ]
        group_cols = [
            "dataset_prefix",
            "model_name",
            "model_prefix",
            "explainer_name",
            "enhancer_name",
            "llm_name",
            "rag",
            "retriever_name",
            "corpus_name",
            "selector_name",
            "metric_complete_name",
            "comparison_scope",
        ]
        return self._add_changes_vs_full_method(
            out_df=out_df,
            group_cols=group_cols,
            metric_columns=metric_columns,
        )

    def _add_ablation_usage_changes_vs_full_method(self, df: pd.DataFrame) -> pd.DataFrame:
        group_cols = [
            "dataset_prefix",
            "model_name",
            "model_prefix",
            "explainer_name",
            "enhancer_name",
            "llm_name",
            "rag",
            "retriever_name",
            "corpus_name",
            "selector_name",
            "metric_complete_name",
            "explanation_case",
        ]
        return self._add_changes_vs_full_method(
            out_df=df.copy(),
            group_cols=group_cols,
            metric_columns=["percentage"],
        )

    def _add_changes_vs_full_method(
        self,
        out_df: pd.DataFrame,
        group_cols: List[str],
        metric_columns: List[str],
    ) -> pd.DataFrame:
        for metric in metric_columns:
            out_df[f"pct_change_vs_full_method_{metric}"] = np.nan

        for _, group_df in out_df.groupby(group_cols, dropna=False):
            full_rows = group_df[group_df["configuration"].astype(str).eq("Full method")]
            if full_rows.empty:
                continue

            full_row = full_rows.iloc[0]
            for idx in group_df.index:
                for metric in metric_columns:
                    out_df.loc[idx, f"pct_change_vs_full_method_{metric}"] = self.metrics.pct_change(
                        pd.to_numeric(out_df.loc[idx, metric], errors="coerce"),
                        pd.to_numeric(full_row[metric], errors="coerce"),
                    )
        return out_df

    def _save_report(self, new_df: pd.DataFrame, filename: str) -> None:
        path = f"{self.dm.selector_sensitivity_analysis_path}{filename}"
        if os.path.exists(path):
            old_df = self.ch.read_dataframe(path, dtype=dtype)
            out_df = pd.concat([old_df, new_df], ignore_index=True)
        else:
            out_df = new_df

        key_cols = [
            "analysis_type", "comparison_scope", "varied_threshold",
            "baseline_threshold", "th_model_conf", "th_enhancer_conf", "th_rbo",
            "dataset_prefix", "model_name", "model_prefix", "explainer_name",
            "enhancer_name", "llm_name", "rag", "retriever_name",
            "corpus_name", "selector_name", "metric_complete_name",
        ]
        out_df = out_df.drop_duplicates(subset=key_cols, keep="last")
        self.ch.save_dataframe(out_df, path)

    def _save_model_enhancer_confidence_grid_report(self, new_df: pd.DataFrame) -> None:
        """
        Save the compact fixed-RBO model--enhancer confidence grid report.

        Existing rows for the same dataset and threshold triple are replaced,
        allowing the analysis to be rerun after updated selector inputs.

        Args:
            new_df: Compact two-threshold sensitivity rows to save.
        """
        filename = "selector_sensitivity_model_enhancer_grid_fixed_th_rbo_0.7.csv"
        path = f"{self.dm.selector_sensitivity_analysis_path}{filename}"
        if os.path.exists(path):
            old_df = self.ch.read_dataframe(path, dtype=dtype)
            out_df = pd.concat([old_df, new_df], ignore_index=True)
        else:
            out_df = new_df.copy()

        key_cols = [
            "dataset_prefix", "th_model_conf", "th_enhancer_conf", "th_rbo",
        ]
        out_df = out_df.drop_duplicates(subset=key_cols, keep="last")
        out_df = out_df.sort_values(key_cols).reset_index(drop=True)
        self.ch.save_dataframe(out_df, path)

    def _save_usage_report(self, new_df: pd.DataFrame, filename: str) -> None:
        path = f"{self.dm.selector_sensitivity_analysis_path}{filename}"
        if os.path.exists(path):
            old_df = self.ch.read_dataframe(path, dtype=dtype)
            out_df = pd.concat([old_df, new_df], ignore_index=True)
        else:
            out_df = new_df

        key_cols = [
            "analysis_type", "varied_threshold", "baseline_threshold",
            "th_model_conf", "th_enhancer_conf", "th_rbo",
            "dataset_prefix", "model_name", "model_prefix", "explainer_name",
            "enhancer_name", "llm_name", "rag", "retriever_name",
            "corpus_name", "selector_name", "metric_complete_name",
            "explanation_case",
        ]
        out_df = out_df.drop_duplicates(subset=key_cols, keep="last")
        self.ch.save_dataframe(out_df, path)

    def _save_ablation_report(self, new_df: pd.DataFrame, filename: str) -> None:
        path = f"{self.dm.selector_sensitivity_analysis_path}{filename}"
        if os.path.exists(path):
            old_df = self.ch.read_dataframe(path, dtype=dtype)
            out_df = pd.concat([old_df, new_df], ignore_index=True)
        else:
            out_df = new_df

        key_cols = [
            "analysis_type", "comparison_scope", "configuration",
            "baseline_threshold", "th_model_conf", "th_enhancer_conf", "th_rbo",
            "dataset_prefix", "model_name", "model_prefix", "explainer_name",
            "enhancer_name", "llm_name", "rag", "retriever_name",
            "corpus_name", "selector_name", "metric_complete_name",
        ]
        out_df = out_df.drop_duplicates(subset=key_cols, keep="last")
        out_df = out_df.sort_values(["dataset_prefix", "comparison_scope", "ablation_rank"])
        self.ch.save_dataframe(out_df, path)

    def _save_ablation_usage_report(self, new_df: pd.DataFrame, filename: str) -> None:
        path = f"{self.dm.selector_sensitivity_analysis_path}{filename}"
        if os.path.exists(path):
            old_df = self.ch.read_dataframe(path, dtype=dtype)
            out_df = pd.concat([old_df, new_df], ignore_index=True)
        else:
            out_df = new_df

        key_cols = [
            "analysis_type", "configuration",
            "baseline_threshold", "th_model_conf", "th_enhancer_conf", "th_rbo",
            "dataset_prefix", "model_name", "model_prefix", "explainer_name",
            "enhancer_name", "llm_name", "rag", "retriever_name",
            "corpus_name", "selector_name", "metric_complete_name",
            "explanation_case",
        ]
        out_df = out_df.drop_duplicates(subset=key_cols, keep="last")
        out_df = out_df.sort_values(["dataset_prefix", "ablation_rank", "explanation_case"])
        self.ch.save_dataframe(out_df, path)

    def _write_output_readme(self) -> None:
        path = f"{self.dm.selector_sensitivity_analysis_path}README.md"
        text = f"""# Selector Sensitivity Analysis

This directory contains threshold-sensitivity reports for the selector.

The selector has three thresholds:

- `th_model_conf`: black-box model confidence threshold.
- `th_enhancer_conf`: enhancer confidence threshold.
- `th_rbo`: explanation-ranking agreement threshold.

The baseline threshold used for the focused views is `{self.baseline_threshold}`.

## Files

- `selector_sensitivity_full_grid_classification_reports.csv`
  - Canonical result.
  - Contains every combination of `th_model_conf`, `th_enhancer_conf`, and `th_rbo`.
  - With the default values `0.1 ... 0.9`, this is `9 * 9 * 9 = 729` threshold settings per dataset.

- `selector_sensitivity_one_at_a_time_classification_reports.csv`
  - View derived from the full grid.
  - Two thresholds are fixed to `baseline_threshold`; the third varies.
  - Use `varied_threshold` to know which threshold is changing.

- `selector_sensitivity_diagonal_classification_reports.csv`
  - View derived from the full grid.
  - Keeps only rows where `th_model_conf == th_enhancer_conf == th_rbo`.

- `selector_sensitivity_classification_reports.csv`
  - Combined file containing the full grid plus the two derived views.
  - Use `analysis_type` to filter `full_grid`, `one_at_a_time`, or `diagonal`.

- `selector_sensitivity_full_grid_explanation_usage.csv`
  - Explanation-usage percentages for every threshold combination.

- `selector_sensitivity_one_at_a_time_explanation_usage.csv`
  - Explanation-usage view where two thresholds are fixed to `baseline_threshold`.

- `selector_sensitivity_diagonal_explanation_usage.csv`
  - Explanation-usage view where all thresholds are equal.

- `selector_sensitivity_explanation_usage.csv`
  - Combined explanation-usage file containing the full grid plus the two derived views.

- `selector_sensitivity_model_enhancer_grid_fixed_th_rbo_0.7.csv`
  - Two-dimensional confidence-threshold analysis with `th_rbo` fixed to `0.7`.
  - Contains all `th_model_conf` and `th_enhancer_conf` pairs from `0.0` to `1.0` in `0.1` steps (`121` settings per dataset).
  - `n_evaluated` and `n_retained` describe the selector-evaluable and retained instances.
  - `coverage`, `abstention_rate`, `selective_risk`, `selective_macro_f1`, and `selective_f1_score_1` are computed on the retained subset where applicable.
  - `matched_coverage_bb_selective_*` columns evaluate the confidence-only black-box baseline on the highest-confidence instances, retaining exactly `n_retained` rows.
  - `difference_selective_*_triage_minus_matched_coverage_bb` columns are signed raw differences (TRIAGE minus matched-coverage black box), not percentage changes.
  - Matched-coverage metrics are computed once per distinct `n_retained` value and reused across threshold configurations with that count.
  - The method verifies that the `(0.7, 0.7, 0.7)` row reproduces the canonical sensitivity and matched-coverage Table 15 reports before saving.

- `selector_target_coverage_risk_comparison.csv`
  - Coverage-targeted comparison derived from the fixed-RBO confidence-threshold grid without recomputing selector decisions or predictive metrics.
  - For each target coverage from `0.1` to `1.0`, it selects the closest actual coverage; ties are resolved by proximity to `(0.7, 0.7)` and then ascending thresholds.
  - `is_available` marks selections farther than `0.05` from their requested coverage target.

- `risk_coverage/target_coverage_comparison/selector_target_coverage_risk_comparison.png`
  - Combined five-panel selective-risk comparison across target coverage levels.
  - Solid segments join consecutive available targets, while dashed segments span unavailable target levels.

- `risk_coverage/target_coverage_comparison/<dataset>_target_coverage_risk_comparison.png`
  - Title-free dataset-specific target-coverage comparison, with a separate shared legend image.

- `risk_coverage/heatmaps/selector_sensitivity_model_enhancer_coverage_heatmaps.png`
  - Combined five-panel coverage heatmap for the fixed-RBO confidence-threshold grid.
  - Uses `$\\tau_B$` on the x-axis and `$\\tau_R$` on the y-axis with a shared sequential scale from 0 to 1.
  - The visualizations include all threshold values from `0.0` to `1.0`.

- `risk_coverage/heatmaps/<dataset>_selector_sensitivity_model_enhancer_coverage_heatmap.png`
  - Title-free dataset-specific coverage heatmap using the same scale as the combined figure.

- `risk_coverage/heatmaps/selector_sensitivity_model_enhancer_coverage_heatmap_legend.png`
  - Shared horizontal colorbar for the dataset-specific coverage heatmaps.

- `risk_coverage/heatmaps/selector_sensitivity_model_enhancer_delta_selective_risk_heatmaps.png`
  - Combined five-panel heatmap of signed selective-risk differences between TRIAGE and the matched-coverage black-box baseline.
  - Uses a shared symmetric zero-centered scale: green indicates lower TRIAGE risk and red indicates lower black-box risk.

- `risk_coverage/heatmaps/<dataset>_selector_sensitivity_model_enhancer_delta_selective_risk_heatmap.png`
  - Title-free dataset-specific selective-risk-difference heatmap using the shared symmetric color scale.

- `risk_coverage/heatmaps/selector_sensitivity_model_enhancer_delta_selective_risk_heatmap_legend.png`
  - Shared horizontal colorbar for the dataset-specific selective-risk-difference heatmaps.

- `risk_coverage/component_risk_coverage/selector_component_risk_coverage_curves.csv`
  - Prefix-level conventional risk-coverage curves for the standalone black-box and enhancer.
  - Both components use the same selector-evaluable population.
  - Rows are ranked by decreasing component score; equal scores are resolved by ascending `original_index` and source order without using true labels.
  - `coverage`, `selective_accuracy`, and `selective_risk` are computed after each retained prefix.

- `risk_coverage/component_risk_coverage/selector_component_risk_coverage_aurc.csv`
  - Standard AURC summary for each dataset and component.
  - `aurc` is the mean selective risk over unit-spaced retained-prefix coverages.
  - Includes score-tie diagnostics and the deterministic tie-breaking rule.

- `risk_coverage/component_risk_coverage/selector_component_risk_coverage_aurc.png`
  - Grouped bar plot comparing standalone black-box and enhancer AURC across datasets.

- `risk_coverage/component_risk_coverage/selector_component_risk_coverage_aurc_legend.png`
  - Shared horizontal legend for the component AURC bar plot.

- `risk_coverage/component_risk_coverage/selector_component_risk_coverage_curves.png`
  - Combined five-panel conventional risk-coverage figure for the black-box and enhancer.
  - TRIAGE is intentionally excluded because its threshold policy does not produce a monotone coverage path.

- `risk_coverage/component_risk_coverage/<dataset>_component_risk_coverage.png`
  - Title-free conventional risk-coverage figure for one dataset.

- `risk_coverage/component_risk_coverage/selector_component_risk_coverage_legend.png`
  - Shared horizontal legend for the overview and dataset-specific component curves.

- `risk_coverage/diagonal_threshold/selector_diagonal_threshold_coverage.png`
  - Combined five-panel TRIAGE coverage plot along the common-confidence
    threshold path ``th_model_conf == th_enhancer_conf`` with ``th_rbo = 0.7``.

- `risk_coverage/diagonal_threshold/selector_diagonal_threshold_selective_risk.png`
  - Combined five-panel selective-risk plot comparing TRIAGE with the
    matched-coverage black-box baseline along the same threshold path.

- `risk_coverage/diagonal_threshold/<dataset>_diagonal_threshold_<metric>.png`
  - Title-free dataset-specific coverage or selective-risk plot, with separate
    shared legend images for both metrics.

- `selector_ablation_classification_reports.csv`
  - Fixed ablation study over the full-method threshold setting and the seven reliability-signal removals.
  - `configuration` identifies the ablation.
  - `pct_change_vs_full_method_*` columns compare each configuration against `Full method`.
  - Black-box-relative `pct_change_*` columns are intentionally omitted from this file.

- `selector_ablation_explanation_usage.csv`
  - Explanation-usage percentages for the same ablation configurations.
  - `pct_change_vs_full_method_percentage` compares each explanation-usage percentage against `Full method` for the same `explanation_case`.

- `selector_ablation_summary.csv`
  - Publication-oriented merged ablation table.
  - Contains one row per dataset and active reliability-signal configuration.
  - Keeps selector F1 macro, selector F1 for class 1, coverage, and explanation-usage percentages.

## Plots

Plots are saved under `plot/`.

- `<dataset>_selector_sensitivity_th_model_conf.png`
  - One-at-a-time view where `th_model_conf` varies and the other thresholds are fixed to `baseline_threshold`.

- `<dataset>_selector_sensitivity_th_enhancer_conf.png`
  - One-at-a-time view where `th_enhancer_conf` varies and the other thresholds are fixed to `baseline_threshold`.

- `<dataset>_selector_sensitivity_th_rbo.png`
  - One-at-a-time view where `th_rbo` varies and the other thresholds are fixed to `baseline_threshold`.

- `<dataset>_selector_sensitivity_diagonal.png`
  - Diagonal view where all three thresholds have the same value.

- `selector_sensitivity_metrics_legend.png`
  - Shared legend for all sensitivity line charts.

Each plot contains three lines: selector F1 macro, selector F1 for class 1, and coverage.
The plotting method uses `comparison_scope == "accepted_subset_bb"` by default to avoid duplicated selector rows.

- `<dataset>_selector_sensitivity_explanation_usage_th_model_conf.png`
  - Explanation-usage one-at-a-time view where `th_model_conf` varies.

- `<dataset>_selector_sensitivity_explanation_usage_th_enhancer_conf.png`
  - Explanation-usage one-at-a-time view where `th_enhancer_conf` varies.

- `<dataset>_selector_sensitivity_explanation_usage_th_rbo.png`
  - Explanation-usage one-at-a-time view where `th_rbo` varies.

- `<dataset>_selector_sensitivity_explanation_usage_diagonal.png`
  - Explanation-usage diagonal view where all thresholds have the same value.

- `selector_sensitivity_explanation_usage_legend.png`
  - Shared legend for explanation-usage line charts.

Each explanation-usage plot contains four percentages: both, explainer, enhancer, and abstain.

Each threshold setting has two comparison rows:

- `comparison_scope == "full_dataset_bb"` compares selector metrics on the accepted selector subset against black-box metrics on the full dataset.
- `comparison_scope == "accepted_subset_bb"` compares selector metrics against black-box metrics computed only on the same accepted subset.

## Important Columns

- `analysis_type`: `full_grid`, `one_at_a_time`, or `diagonal`.
- `comparison_scope`: black-box comparison scope.
- `varied_threshold`: threshold varied in the one-at-a-time view; `all_combinations` for the full grid; `all_equal` for the diagonal view.
- `dataset_prefix`: dataset name.
- `n_total`: total selector input rows.
- `n_non_abstain`: rows accepted by the selector.
- `n_abstain`: rows rejected by the selector.
- `coverage`: `n_non_abstain / n_total`.
- `abstain_rate`: `n_abstain / n_total`.
- `selector_*`: classification-report metric for selector predictions on accepted rows.
- `bb_*`: classification-report metric for the black-box baseline.
- `pct_change_*`: percentage change of selector metric relative to the selected black-box comparison.
- `explanation_case`: explanation-usage category in the explanation-usage CSVs.
- `percentage`: percentage of rows in each explanation-usage category.
- `n_evaluated`: number of rows available to the selector in the fixed-RBO two-dimensional confidence grid.
- `n_retained`: number of non-abstained selector predictions in that grid.
- `selective_risk`: `1 - selective_accuracy` on retained rows.
"""
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)
