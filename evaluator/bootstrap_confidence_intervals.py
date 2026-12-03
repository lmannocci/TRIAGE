import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from selector.selector import Selector
from utils.checkpoint.checkpoint import Checkpoint
from utils.common_variables import dataset_test_sizes_dict, df_info, dtype, ind
from utils.decorator_definition import log_method
from utils.directory_manager.directory_manager import DirectoryManager
from utils.integrity_constraint_manager.integrity_constraint_manager import IntegrityConstraintManager
from utils.log_manager.log_manager import LogManager


absolute_path = os.path.dirname(__file__)
results_path = os.path.join(absolute_path, f"..{os.sep}results{os.sep}")


class ClassificationBootstrapCI:
    """
    Stratified bootstrap confidence intervals for test classification metrics.

    The class supports black-box, enhancer, and selector prediction files. The
    selector bootstrap also estimates uncertainty for abstention and coverage.
    """

    METRIC_COLUMNS = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1-score_macro",
        "precision_weighted",
        "recall_weighted",
        "f1-score_weighted",
        "precision_0",
        "recall_0",
        "f1-score_0",
        "precision_1",
        "recall_1",
        "f1-score_1",
    ]

    SELECTOR_EXTRA_METRIC_COLUMNS = [
        "coverage",
        "abstain_rate",
        "abstain_rate_0",
        "abstain_rate_1",
    ]

    PAIRED_SELECTOR_METRICS = [
        "accuracy",
        "f1-score_macro",
        "precision_0",
        "recall_0",
        "f1-score_0",
        "precision_1",
        "recall_1",
        "f1-score_1",
    ]

    def __init__(
        self,
        ch: Checkpoint,
        lm: LogManager,
        dataset_prefix: str,
        n_bootstrap: int = 2000,
        random_state: int = 42,
    ):
        self.ch = ch
        self.lm = lm
        self.icm = IntegrityConstraintManager(lm)
        self.icm.check_dataset(dataset_prefix)

        self.dataset_prefix = dataset_prefix
        self.info = df_info[dataset_prefix]
        self.n_bootstrap = int(n_bootstrap)
        self.random_state = int(random_state)
        self.dm = DirectoryManager(lm, results_path, dataset_prefix=dataset_prefix)

    @log_method
    def run_blackbox(
        self,
        model_name: str,
        model_prefix: str,
        save_global_evaluator: bool = False,
    ) -> pd.DataFrame:
        self.icm.check_model(model_name)
        dm = DirectoryManager(
            self.lm,
            results_path,
            dataset_prefix=self.dataset_prefix,
            model_name=model_name,
            model_prefix=model_prefix,
        )
        df = self.ch.read_dataframe(f"{dm.model_path}{model_name}_predicted.csv", dtype=dtype)
        target_col = self.info["target"]
        pred_col = f"{model_name}_pred"

        row = self._build_ci_row(
            df=df,
            target_col=target_col,
            pred_col=pred_col,
            system_type="blackbox",
            model_abbr=model_name,
            model_name=model_name,
            model_prefix=model_prefix,
            enhancer_name=None,
            llm_name=None,
            rag=None,
            retriever_name=None,
            corpus_name=None,
            error_rate=np.nan,
            errors=np.nan,
        )
        out_df = pd.DataFrame([row])
        self._save_report(out_df, save_global_evaluator)
        return out_df

    @log_method
    def run_selector(
        self,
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
        th_model_conf: float = 0.7,
        th_enhancer_conf: float = 0.7,
        th_rbo: float = 0.7,
        save_global_evaluator: bool = False,
    ) -> pd.DataFrame:
        selector = Selector(
            ch=self.ch,
            lm=self.lm,
            dataset_prefix=self.dataset_prefix,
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
            th_model_conf=th_model_conf,
            th_enhancer_conf=th_enhancer_conf,
            th_rbo=th_rbo,
        )
        df = self.ch.read_dataframe(selector._selector_df_path(), dtype=dtype)
        row = self._build_selector_ci_row(
            df=df,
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
            th_model_conf=th_model_conf,
            th_enhancer_conf=th_enhancer_conf,
            th_rbo=th_rbo,
        )
        out_df = pd.DataFrame([row])
        self._save_report(out_df, save_global_evaluator)
        return out_df

    @log_method
    def run_selector_blackbox_baselines(
        self,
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
        th_model_conf: float = 0.7,
        th_enhancer_conf: float = 0.7,
        th_rbo: float = 0.7,
        save_global_evaluator: bool = False,
    ) -> pd.DataFrame:
        """
        Bootstrap the two blackbox baselines used by selector reporting.

        The produced rows correspond to:
        - `accepted_subset`: blackbox performance on rows accepted by selector.
        - `matched_coverage`: blackbox performance on its highest-confidence
          rows, with the same number of rows accepted by the selector.
        """
        selector = Selector(
            ch=self.ch,
            lm=self.lm,
            dataset_prefix=self.dataset_prefix,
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
            th_model_conf=th_model_conf,
            th_enhancer_conf=th_enhancer_conf,
            th_rbo=th_rbo,
        )
        df_selector = self.ch.read_dataframe(selector._selector_df_path(), dtype=dtype)
        df_bb = self.ch.read_dataframe(f"{selector.dm.model_path}{model_name}_predicted.csv", dtype=dtype)

        abstain_col = f"{selector_name}_is_abstain"
        n_total = len(df_selector)
        n_abstain = int(self._as_bool(df_selector[abstain_col]).sum())
        n_non_abstain = n_total - n_abstain
        coverage = n_non_abstain / n_total if n_total > 0 else np.nan

        accepted_indices = df_selector.loc[~self._as_bool(df_selector[abstain_col]), ind].tolist()
        accepted_df = df_bb[df_bb[ind].isin(accepted_indices)].copy()
        matched_df = self._matched_coverage_blackbox_subset(
            df_selector=df_selector,
            df_bb=df_bb,
            model_conf_col=f"{model_name}_conf",
            n_non_abstain=n_non_abstain,
        )

        rows = [
            self._build_selector_blackbox_baseline_ci_row(
                df=accepted_df,
                baseline_type="accepted_subset",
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
                synthesizer_name=synthesizer_name,
                epochs=epochs,
                n_samples_synthesizer=n_samples_synthesizer,
                n_neighbors=n_neighbors,
                metric_neighbors=metric_neighbors,
                aggregation_method=aggregation_method,
                th_model_conf=th_model_conf,
                th_enhancer_conf=th_enhancer_conf,
                th_rbo=th_rbo,
                n_total=n_total,
                n_abstain=n_abstain,
                n_non_abstain=n_non_abstain,
                coverage=coverage,
            ),
            self._build_selector_blackbox_baseline_ci_row(
                df=matched_df,
                baseline_type="matched_coverage",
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
                synthesizer_name=synthesizer_name,
                epochs=epochs,
                n_samples_synthesizer=n_samples_synthesizer,
                n_neighbors=n_neighbors,
                metric_neighbors=metric_neighbors,
                aggregation_method=aggregation_method,
                th_model_conf=th_model_conf,
                th_enhancer_conf=th_enhancer_conf,
                th_rbo=th_rbo,
                n_total=n_total,
                n_abstain=n_abstain,
                n_non_abstain=n_non_abstain,
                coverage=coverage,
            ),
        ]
        out_df = pd.DataFrame(rows)
        self._save_selector_blackbox_baseline_report(out_df, save_global_evaluator)
        return out_df

    @log_method
    def run_selector_paired_baseline_comparisons(
        self,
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
        th_model_conf: float = 0.7,
        th_enhancer_conf: float = 0.7,
        th_rbo: float = 0.7,
    ) -> pd.DataFrame:
        """
        Compute paired bootstrap confidence intervals for TRIAGE versus black-box baselines.

        Each stratified bootstrap replicate is sampled once from the selector
        evaluation population and reused for TRIAGE and the corresponding
        black-box baseline.  The instance-matched baseline evaluates both systems
        on TRIAGE-retained copies.  The matched-coverage baseline is reconstructed
        inside every replicate by selecting the highest-confidence black-box copies
        at TRIAGE's replicate-specific retained count.

        Args:
            selector_name: Name of the selector implementation.
            model_name: Name of the black-box model.
            model_prefix: Black-box training configuration prefix.
            explainer_name: Name of the local explainer.
            top_k: Number of features used by the explainer-ranking metric.
            metric_exp_ranking: Explainer-ranking metric name.
            enhancer_name: Name of the enhancer interface.
            llm_name: Enhancer LLM identifier.
            rag: Whether the enhancer uses retrieval augmentation.
            retriever_name: Retriever identifier for RAG configurations.
            corpus_name: Retrieval corpus identifier for RAG configurations.
            return_options: Whether enhancer answer options are returned.
            rag_K_documents: Number of retrieved documents used by RAG.
            synthesizer_name: Synthetic-data generator identifier.
            epochs: Synthetic-data generator training epochs.
            n_samples_synthesizer: Number of generated synthetic samples.
            n_neighbors: Number of synthetic neighbours used for confidence.
            metric_neighbors: Neighbour-search metric identifier.
            aggregation_method: Enhancer-confidence aggregation method.
            th_model_conf: Black-box confidence threshold.
            th_enhancer_conf: Enhancer confidence threshold.
            th_rbo: Explanation-agreement threshold.

        Returns:
            pandas.DataFrame: One row per baseline and predictive metric, with
            point estimates, paired absolute and percentage differences, 95% CIs,
            and valid/invalid bootstrap replicate counts.
        """
        selector = Selector(
            ch=self.ch,
            lm=self.lm,
            dataset_prefix=self.dataset_prefix,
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
            th_model_conf=th_model_conf,
            th_enhancer_conf=th_enhancer_conf,
            th_rbo=th_rbo,
        )
        comparison_df = self._build_selector_comparison_dataframe(selector)
        metadata = self._selector_comparison_metadata(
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
            th_model_conf=th_model_conf,
            th_enhancer_conf=th_enhancer_conf,
            th_rbo=th_rbo,
        )
        point_metrics = self._selector_baseline_point_metrics(comparison_df)
        bootstrap_distributions = self._paired_selector_bootstrap_distributions(comparison_df)
        report_rows = self._build_paired_selector_comparison_rows(
            point_metrics=point_metrics,
            bootstrap_distributions=bootstrap_distributions,
            metadata=metadata,
            bootstrap_population_n=len(comparison_df),
        )
        out_df = pd.DataFrame(report_rows)
        self._save_selector_paired_comparison_report(out_df)
        return out_df

    def _build_selector_comparison_dataframe(self, selector: Selector) -> pd.DataFrame:
        """
        Align selector decisions with black-box predictions for paired resampling.

        Args:
            selector: Fully configured selector whose saved output defines the
                evaluation population.

        Returns:
            pandas.DataFrame: One aligned row per selector-evaluable test instance,
            containing true labels, TRIAGE predictions and abstention flags, black-box
            predictions and confidence, and stable ordering columns for tie-breaking.

        Raises:
            ValueError: If original indices are duplicated, selector rows are missing
                black-box predictions, or selector and black-box true labels disagree.
        """
        df_selector = self.ch.read_dataframe(selector._selector_df_path(), dtype=dtype).copy()
        df_bb = self.ch.read_dataframe(
            f"{selector.dm.model_path}{selector.ctx.model_name}_predicted.csv",
            dtype=dtype,
        ).copy()

        target_col = selector.ctx.target_col
        bb_pred_col = selector.ctx.model_pred_col
        bb_conf_col = selector.ctx.model_conf_col
        selector_pred_col = selector.ctx.selector_prediction_col
        abstain_col = selector.ctx.selector_is_abstain_col
        required_selector_cols = [ind, target_col, selector_pred_col, abstain_col]
        required_bb_cols = [ind, target_col, bb_pred_col, bb_conf_col]
        missing_selector = [col for col in required_selector_cols if col not in df_selector.columns]
        missing_bb = [col for col in required_bb_cols if col not in df_bb.columns]
        if missing_selector or missing_bb:
            raise ValueError(
                "Missing columns for paired selector bootstrap: "
                f"selector={missing_selector}, blackbox={missing_bb}."
            )
        if df_selector[ind].duplicated().any() or df_bb[ind].duplicated().any():
            raise ValueError("Paired selector bootstrap requires unique original_index values.")

        bb_view = df_bb[[ind, target_col, bb_pred_col, bb_conf_col]].copy()
        bb_view["_bb_source_order"] = np.arange(len(bb_view))
        bb_view = bb_view.rename(columns={
            target_col: "_bb_true_label",
            bb_pred_col: "_bb_prediction",
            bb_conf_col: "_bb_confidence",
        })
        comparison_df = df_selector.merge(bb_view, on=ind, how="left", validate="one_to_one")
        if comparison_df["_bb_prediction"].isna().any():
            missing = int(comparison_df["_bb_prediction"].isna().sum())
            raise ValueError(
                "Paired selector bootstrap cannot align selector and black-box "
                f"predictions for {missing} selector-evaluable rows."
            )

        comparison_df[target_col] = pd.to_numeric(comparison_df[target_col], errors="coerce")
        comparison_df["_bb_true_label"] = pd.to_numeric(comparison_df["_bb_true_label"], errors="coerce")
        comparison_df["_triage_prediction"] = pd.to_numeric(
            comparison_df[selector_pred_col], errors="coerce"
        )
        comparison_df["_bb_prediction"] = pd.to_numeric(comparison_df["_bb_prediction"], errors="coerce")
        comparison_df["_bb_confidence"] = pd.to_numeric(comparison_df["_bb_confidence"], errors="coerce")
        comparison_df["_triage_is_abstain"] = self._as_bool(comparison_df[abstain_col])
        comparison_df["_source_order"] = np.arange(len(comparison_df))

        comparable_labels = comparison_df[target_col].notna() & comparison_df["_bb_true_label"].notna()
        label_mismatch = comparison_df.loc[comparable_labels, target_col] != comparison_df.loc[
            comparable_labels, "_bb_true_label"
        ]
        if label_mismatch.any():
            raise ValueError(
                "Selector and black-box true labels disagree for "
                f"{int(label_mismatch.sum())} aligned rows."
            )
        if comparison_df[target_col].isna().any():
            raise ValueError("Paired selector bootstrap requires non-missing true labels.")
        return comparison_df

    def _selector_comparison_metadata(
        self,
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
        th_model_conf: float,
        th_enhancer_conf: float,
        th_rbo: float,
    ) -> Dict:
        """
        Build configuration metadata shared by paired-comparison output rows.

        Args:
            selector_name: Selector implementation name.
            model_name: Black-box model name.
            model_prefix: Black-box training configuration prefix.
            explainer_name: Explainer name.
            top_k: Explainer-ranking cutoff.
            metric_exp_ranking: Explainer-ranking metric.
            enhancer_name: Enhancer interface name.
            llm_name: Enhancer LLM name.
            rag: Whether the enhancer uses RAG.
            retriever_name: RAG retriever name.
            corpus_name: RAG corpus name.
            return_options: Whether enhancer answer options are returned.
            rag_K_documents: Number of RAG documents used by the enhancer.
            synthesizer_name: Synthetic-data generator name.
            epochs: Synthetic-data generator training epochs.
            n_samples_synthesizer: Number of generated synthetic samples.
            n_neighbors: Number of neighbours used for enhancer confidence.
            metric_neighbors: Neighbour similarity metric.
            aggregation_method: Enhancer-confidence aggregation method.
            th_model_conf: Black-box confidence threshold.
            th_enhancer_conf: Enhancer confidence threshold.
            th_rbo: Explanation-agreement threshold.

        Returns:
            dict: Metadata columns identifying one TRIAGE configuration.
        """
        return {
            "dataset_prefix": self.dataset_prefix,
            "model_name": model_name,
            "model_prefix": model_prefix,
            "explainer_name": explainer_name,
            "enhancer_name": enhancer_name,
            "llm_name": llm_name,
            "rag": rag,
            "retriever_name": retriever_name,
            "corpus_name": corpus_name,
            "return_options": return_options,
            "rag_K_documents": rag_K_documents,
            "selector_name": selector_name,
            "top_k": top_k,
            "metric_exp_ranking": metric_exp_ranking,
            "synthesizer_name": synthesizer_name,
            "epochs": epochs,
            "n_samples_synthesizer": n_samples_synthesizer,
            "n_neighbors": n_neighbors,
            "metric_neighbors": metric_neighbors,
            "aggregation_method": aggregation_method,
            "th_model_conf": th_model_conf,
            "th_enhancer_conf": th_enhancer_conf,
            "th_rbo": th_rbo,
        }

    def _selector_baseline_point_metrics(self, comparison_df: pd.DataFrame) -> Dict[str, Dict[str, Dict]]:
        """
        Compute TRIAGE and black-box point metrics for both selector baselines.

        Args:
            comparison_df: Aligned selector and black-box evaluation rows.

        Returns:
            dict: Nested mapping from baseline name to TRIAGE and black-box metric
            dictionaries for the point-estimate evaluation.
        """
        triage_df = self._triage_retained_rows(comparison_df)
        matched_df = self._matched_coverage_rows_from_comparison(
            comparison_df,
            n_retained=len(triage_df),
        )
        return {
            "instance_matched": {
                "triage": self._strict_predictive_metrics(triage_df, "_triage_prediction"),
                "blackbox": self._strict_predictive_metrics(triage_df, "_bb_prediction"),
            },
            "matched_coverage": {
                "triage": self._strict_predictive_metrics(triage_df, "_triage_prediction"),
                "blackbox": self._strict_predictive_metrics(matched_df, "_bb_prediction"),
            },
        }

    def _paired_selector_bootstrap_distributions(self, comparison_df: pd.DataFrame) -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
        """
        Generate paired bootstrap difference distributions for both baselines.

        Args:
            comparison_df: Aligned selector and black-box evaluation rows.

        Returns:
            dict: Per-baseline and per-metric arrays for absolute differences and
            percentage changes across ``n_bootstrap`` paired replicates.
        """
        distributions = {
            baseline: {
                metric: {"absolute": [], "percentage": []}
                for metric in self.PAIRED_SELECTOR_METRICS
            }
            for baseline in ["instance_matched", "matched_coverage"]
        }

        for sample_idx in self._iter_stratified_bootstrap_indices(comparison_df):
            sample_df = comparison_df.iloc[sample_idx].copy().reset_index(drop=True)
            sample_df["_bootstrap_sample_order"] = np.arange(len(sample_df))
            triage_df = self._triage_retained_rows(sample_df)
            matched_df = self._matched_coverage_rows_from_comparison(
                sample_df,
                n_retained=len(triage_df),
                sample_order_col="_bootstrap_sample_order",
            )
            baseline_frames = {
                "instance_matched": triage_df,
                "matched_coverage": matched_df,
            }
            triage_metrics = self._strict_predictive_metrics(triage_df, "_triage_prediction")

            for baseline, blackbox_df in baseline_frames.items():
                blackbox_metrics = self._strict_predictive_metrics(blackbox_df, "_bb_prediction")
                for metric in self.PAIRED_SELECTOR_METRICS:
                    triage_value = triage_metrics[metric]
                    blackbox_value = blackbox_metrics[metric]
                    absolute = (
                        triage_value - blackbox_value
                        if np.isfinite(triage_value) and np.isfinite(blackbox_value)
                        else np.nan
                    )
                    percentage = (
                        100.0 * absolute / blackbox_value
                        if np.isfinite(absolute) and blackbox_value != 0
                        else np.nan
                    )
                    distributions[baseline][metric]["absolute"].append(absolute)
                    distributions[baseline][metric]["percentage"].append(percentage)

        return {
            baseline: {
                metric: {
                    quantity: np.asarray(values, dtype=float)
                    for quantity, values in quantities.items()
                }
                for metric, quantities in metrics.items()
            }
            for baseline, metrics in distributions.items()
        }

    def _iter_stratified_bootstrap_indices(self, comparison_df: pd.DataFrame):
        """
        Yield stratified bootstrap row indices for the aligned evaluation population.

        Args:
            comparison_df: Aligned selector and black-box rows whose dataset target
                column defines bootstrap strata.

        Yields:
            numpy.ndarray: A single resampled index array that preserves the original
            class counts while sampling with replacement inside each class.
        """
        target = self.info["target"]
        y_true = comparison_df[target].to_numpy()
        class_indices = {
            class_label: np.flatnonzero(y_true == class_label)
            for class_label in sorted(pd.unique(y_true))
        }
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.n_bootstrap):
            sampled_indices = [
                rng.choice(indices, size=len(indices), replace=True)
                for indices in class_indices.values()
                if len(indices) > 0
            ]
            yield np.concatenate(sampled_indices)

    @staticmethod
    def _triage_retained_rows(comparison_df: pd.DataFrame) -> pd.DataFrame:
        """
        Return the rows retained by TRIAGE in a point estimate or bootstrap sample.

        Args:
            comparison_df: Aligned dataframe containing the normalized
                ``_triage_is_abstain`` column.

        Returns:
            pandas.DataFrame: Rows for which TRIAGE does not abstain.
        """
        return comparison_df.loc[~comparison_df["_triage_is_abstain"]].copy()

    def _matched_coverage_rows_from_comparison(
        self,
        comparison_df: pd.DataFrame,
        n_retained: int,
        sample_order_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Select a confidence-only black-box subset with TRIAGE-matched coverage.

        Args:
            comparison_df: Aligned selector and black-box rows.  It may contain
                repeated original rows when called inside a bootstrap replicate.
            n_retained: Number of rows to retain after confidence ranking.
            sample_order_col: Optional column used as the final deterministic
                tie-breaker for repeated rows in a bootstrap replicate.

        Returns:
            pandas.DataFrame: The first ``n_retained`` rows after sorting by
            descending black-box confidence, ascending original index, black-box
            source order, and optional bootstrap sample order.
        """
        if n_retained < 0 or n_retained > len(comparison_df):
            raise ValueError(
                f"Matched-coverage retained count {n_retained} is invalid for "
                f"{len(comparison_df)} rows."
            )
        tie_columns = ["_bb_confidence", ind, "_bb_source_order"]
        ascending = [False, True, True]
        if sample_order_col is not None:
            tie_columns.append(sample_order_col)
            ascending.append(True)
        return comparison_df.sort_values(
            by=tie_columns,
            ascending=ascending,
            na_position="last",
            kind="mergesort",
        ).head(n_retained).copy()

    def _strict_predictive_metrics(self, df: pd.DataFrame, prediction_col: str) -> Dict[str, float]:
        """
        Compute requested predictive metrics without replacing undefined values by zero.

        Args:
            df: Evaluation rows containing the dataset target and one prediction
                column.
            prediction_col: Name of the prediction column to evaluate.

        Returns:
            dict: Accuracy, macro-F1, and precision/recall/F1 for classes 0 and 1.
            A metric is ``NaN`` when its denominator is undefined, allowing caller
            code to record invalid bootstrap replicates explicitly.
        """
        target_col = self.info["target"]
        y_true = pd.to_numeric(df[target_col], errors="coerce")
        y_pred = pd.to_numeric(df[prediction_col], errors="coerce")
        valid_mask = y_true.notna() & y_pred.notna()
        y_true = y_true.loc[valid_mask].astype(int).to_numpy()
        y_pred = y_pred.loc[valid_mask].astype(int).to_numpy()
        metrics = {metric: np.nan for metric in self.PAIRED_SELECTOR_METRICS}
        if len(y_true) == 0:
            return metrics

        metrics["accuracy"] = float(np.mean(y_true == y_pred))
        class_f1 = []
        for class_label in (0, 1):
            true_positive = int(np.sum((y_true == class_label) & (y_pred == class_label)))
            false_positive = int(np.sum((y_true != class_label) & (y_pred == class_label)))
            false_negative = int(np.sum((y_true == class_label) & (y_pred != class_label)))
            precision_denominator = true_positive + false_positive
            recall_denominator = true_positive + false_negative
            f1_denominator = 2 * true_positive + false_positive + false_negative

            precision = true_positive / precision_denominator if precision_denominator else np.nan
            recall = true_positive / recall_denominator if recall_denominator else np.nan
            f1_score = 2 * true_positive / f1_denominator if f1_denominator else np.nan
            metrics[f"precision_{class_label}"] = precision
            metrics[f"recall_{class_label}"] = recall
            metrics[f"f1-score_{class_label}"] = f1_score
            class_f1.append(f1_score)

        if all(np.isfinite(value) for value in class_f1):
            metrics["f1-score_macro"] = float(np.mean(class_f1))
        return metrics

    def _build_paired_selector_comparison_rows(
        self,
        point_metrics: Dict[str, Dict[str, Dict]],
        bootstrap_distributions: Dict[str, Dict[str, Dict[str, np.ndarray]]],
        metadata: Dict,
        bootstrap_population_n: int,
    ) -> List[Dict]:
        """
        Summarize paired bootstrap distributions into output rows and validate points.

        Args:
            point_metrics: Point-estimate TRIAGE and black-box metrics by baseline.
            bootstrap_distributions: Paired absolute and percentage distributions by
                baseline and metric.
            metadata: Configuration metadata to attach to every output row.
            bootstrap_population_n: Number of selector-evaluable rows sampled by the
                paired bootstrap.

        Returns:
            list[dict]: Tidy CSV rows containing point estimates, confidence intervals,
            and valid/invalid replicate counts for each comparison metric.
        """
        report_paths = {
            "instance_matched": (
                f"{self.dm.selector_path}selector_classification_reports_on_accepted_subset.csv"
            ),
            "matched_coverage": (
                f"{self.dm.selector_path}selector_classification_reports_matched_coverage_bb.csv"
            ),
        }
        rows = []
        for baseline, report_path in report_paths.items():
            existing_row = self._load_existing_selector_report_row(report_path, metadata)
            triage_metrics = point_metrics[baseline]["triage"]
            blackbox_metrics = point_metrics[baseline]["blackbox"]
            triage_retained_n = int(existing_row["n_non_abstain"])

            for metric in self.PAIRED_SELECTOR_METRICS:
                triage_value = triage_metrics[metric]
                blackbox_value = blackbox_metrics[metric]
                absolute_difference = (
                    triage_value - blackbox_value
                    if np.isfinite(triage_value) and np.isfinite(blackbox_value)
                    else np.nan
                )
                percentage_change = (
                    100.0 * absolute_difference / blackbox_value
                    if np.isfinite(absolute_difference) and blackbox_value != 0
                    else np.nan
                )
                absolute_values = bootstrap_distributions[baseline][metric]["absolute"]
                percentage_values = bootstrap_distributions[baseline][metric]["percentage"]
                absolute_valid = absolute_values[np.isfinite(absolute_values)]
                percentage_valid = percentage_values[np.isfinite(percentage_values)]
                match, max_discrepancy = self._validate_existing_point_estimate(
                    existing_row=existing_row,
                    metric=metric,
                    triage_value=triage_value,
                    blackbox_value=blackbox_value,
                    percentage_change=percentage_change,
                )
                if not match:
                    self.lm.printl(
                        "[Warning] Paired bootstrap point estimate differs from the "
                        f"existing selector report for {self.dataset_prefix}, "
                        f"{baseline}, {metric}: max discrepancy={max_discrepancy}."
                    )

                rows.append({
                    **metadata,
                    "baseline": baseline,
                    "metric": metric,
                    "triage_point_estimate": triage_value,
                    "blackbox_point_estimate": blackbox_value,
                    "absolute_difference": absolute_difference,
                    "absolute_ci_lower": float(np.percentile(absolute_valid, 2.5)) if len(absolute_valid) else np.nan,
                    "absolute_ci_upper": float(np.percentile(absolute_valid, 97.5)) if len(absolute_valid) else np.nan,
                    "absolute_valid_replicates": int(len(absolute_valid)),
                    "absolute_invalid_replicates": int(self.n_bootstrap - len(absolute_valid)),
                    "percentage_change": percentage_change,
                    "percentage_ci_lower": float(np.percentile(percentage_valid, 2.5)) if len(percentage_valid) else np.nan,
                    "percentage_ci_upper": float(np.percentile(percentage_valid, 97.5)) if len(percentage_valid) else np.nan,
                    "percentage_valid_replicates": int(len(percentage_valid)),
                    "percentage_invalid_replicates": int(self.n_bootstrap - len(percentage_valid)),
                    "bootstrap_population_n": bootstrap_population_n,
                    "triage_retained_n": triage_retained_n,
                    "n_bootstrap": self.n_bootstrap,
                    "random_state": self.random_state,
                    "point_estimate_matches_existing": match,
                    "point_estimate_max_abs_discrepancy": max_discrepancy,
                    "existing_report_file": os.path.basename(report_path),
                })
        return rows

    def _load_existing_selector_report_row(self, report_path: str, metadata: Dict) -> pd.Series:
        """
        Load the existing selector report row for a specific TRIAGE configuration.

        Args:
            report_path: Path to an existing instance-matched or matched-coverage
                selector report CSV.
            metadata: Configuration metadata used to identify the expected report row.

        Returns:
            pandas.Series: The unique existing report row for the configuration.

        Raises:
            FileNotFoundError: If the existing selector report has not been created.
            ValueError: If the report lacks exactly one matching configuration row.
        """
        if not os.path.exists(report_path):
            raise FileNotFoundError(
                "Paired selector bootstrap requires the existing point-estimate "
                f"report: {report_path}"
            )
        report_df = self.ch.read_dataframe(report_path, dtype=dtype)
        match_columns = [
            "dataset_prefix", "model_name", "model_prefix", "explainer_name",
            "enhancer_name", "llm_name", "rag", "retriever_name", "corpus_name",
            "selector_name", "metric_complete_name",
        ]
        expected = {
            **metadata,
            "metric_complete_name": f"{metadata['metric_exp_ranking']}_{metadata['top_k']}",
        }
        mask = pd.Series(True, index=report_df.index)
        for column in match_columns:
            if column not in report_df.columns:
                raise ValueError(f"Existing selector report is missing column: {column}")
            mask &= report_df[column].astype(str).str.lower().eq(str(expected[column]).lower())
        matches = report_df.loc[mask]
        if len(matches) != 1:
            raise ValueError(
                "Expected exactly one existing selector report row for paired "
                f"bootstrap validation, found {len(matches)} in {report_path}."
            )
        return matches.iloc[0]

    @staticmethod
    def _validate_existing_point_estimate(
        existing_row: pd.Series,
        metric: str,
        triage_value: float,
        blackbox_value: float,
        percentage_change: float,
    ) -> tuple[bool, float]:
        """
        Compare a paired-bootstrap point estimate with the existing selector report.

        Args:
            existing_row: Existing static-report row for the same baseline.
            metric: Metric name being validated.
            triage_value: Recomputed TRIAGE point estimate.
            blackbox_value: Recomputed black-box point estimate.
            percentage_change: Recomputed relative TRIAGE-versus-black-box change.

        Returns:
            tuple[bool, float]: Whether all comparable values match within numerical
            tolerance and the largest absolute discrepancy observed.
        """
        existing_values = [
            pd.to_numeric(existing_row.get(f"selector_{metric}"), errors="coerce"),
            pd.to_numeric(existing_row.get(f"bb_{metric}"), errors="coerce"),
            pd.to_numeric(existing_row.get(f"pct_change_{metric}"), errors="coerce"),
        ]
        computed_values = [triage_value, blackbox_value, percentage_change]
        discrepancies = []
        for existing_value, computed_value in zip(existing_values, computed_values):
            if pd.isna(existing_value) and np.isnan(computed_value):
                discrepancies.append(0.0)
            elif pd.isna(existing_value) or np.isnan(computed_value):
                discrepancies.append(np.inf)
            else:
                discrepancies.append(abs(float(existing_value) - float(computed_value)))
        max_discrepancy = float(max(discrepancies))
        return bool(np.isfinite(max_discrepancy) and max_discrepancy <= 1e-10), max_discrepancy

    def _save_selector_paired_comparison_report(self, new_df: pd.DataFrame) -> None:
        """
        Save paired selector comparison rows in the global selector output directory.

        Args:
            new_df: Tidy paired-bootstrap rows for one dataset and TRIAGE
                configuration.

        Returns:
            None.
        """
        path = f"{self.dm.selector_path}selector_paired_bootstrap_comparisons.csv"
        if os.path.exists(path):
            report_df = self.ch.read_dataframe(path, dtype=dtype)
            report_df = pd.concat([report_df, new_df], ignore_index=True)
        else:
            report_df = new_df

        key_cols = [
            "dataset_prefix", "model_name", "model_prefix", "explainer_name",
            "enhancer_name", "llm_name", "rag", "retriever_name", "corpus_name",
            "return_options", "rag_K_documents", "selector_name", "top_k", "metric_exp_ranking", "synthesizer_name",
            "epochs", "n_samples_synthesizer", "n_neighbors", "metric_neighbors",
            "aggregation_method", "th_model_conf", "th_enhancer_conf", "th_rbo",
            "baseline", "metric", "n_bootstrap", "random_state",
        ]
        report_df = report_df.drop_duplicates(subset=key_cols, keep="last")
        self.ch.save_dataframe(report_df, path)

    @log_method
    def run_enhancer(
        self,
        enhancer_name: str,
        llm_name: str,
        rag: bool,
        retriever_name: str = "MedCPT",
        corpus_name: str = "StatPearls",
        save_global_evaluator: bool = False,
    ) -> pd.DataFrame:
        self.icm.check_enhancer(enhancer_name)
        self.icm.check_llm(llm_name)
        self.icm.check_rag(rag)
        self.icm.check_retriever(retriever_name)
        self.icm.check_corpus(corpus_name)

        dm = DirectoryManager(
            self.lm,
            results_path,
            dataset_prefix=self.dataset_prefix,
            enhancer_name=enhancer_name,
            llm_name=llm_name,
            rag=rag,
            retriever_name=retriever_name,
            corpus_name=corpus_name,
        )
        df = self.ch.read_dataframe(f"{dm.enhancer_path}{enhancer_name}_cleaned_df.csv", dtype=dtype)
        removed_error_df = self.ch.read_dataframe(f"{dm.enhancer_path}{enhancer_name}_removed_error_idx.csv", dtype=dtype)

        target_col = self.info["target"]
        pred_col = f"{enhancer_name}_pred"
        n_test_size = dataset_test_sizes_dict[self.dataset_prefix]
        errors = len(removed_error_df)
        error_rate = (errors / n_test_size) if n_test_size > 0 else np.nan
        enhancer_label = f"{llm_name} RAG" if rag else f"{llm_name} LLM"

        row = self._build_ci_row(
            df=df,
            target_col=target_col,
            pred_col=pred_col,
            system_type="enhancer",
            model_abbr=enhancer_label,
            model_name=None,
            model_prefix=None,
            enhancer_name=enhancer_name,
            llm_name=llm_name,
            rag=rag,
            retriever_name=retriever_name,
            corpus_name=corpus_name,
            error_rate=error_rate,
            errors=errors,
        )
        out_df = pd.DataFrame([row])
        self._save_report(out_df, save_global_evaluator)
        return out_df

    def _build_ci_row(
        self,
        df: pd.DataFrame,
        target_col: str,
        pred_col: str,
        system_type: str,
        model_abbr: str,
        model_name: Optional[str],
        model_prefix: Optional[str],
        enhancer_name: Optional[str],
        llm_name: Optional[str],
        rag: Optional[bool],
        retriever_name: Optional[str],
        corpus_name: Optional[str],
        error_rate,
        errors,
    ) -> Dict:
        y_true = pd.to_numeric(df[target_col], errors="coerce")
        y_pred = pd.to_numeric(df[pred_col], errors="coerce")
        valid_mask = y_true.notna() & y_pred.notna()
        y_true = y_true.loc[valid_mask].astype(int).reset_index(drop=True)
        y_pred = y_pred.loc[valid_mask].astype(int).reset_index(drop=True)

        original_metrics = self._build_report_metrics(y_true, y_pred)
        bootstrap_metrics = self._stratified_bootstrap_metrics(y_true, y_pred)

        row = {
            "system_type": system_type,
            "dataset": self.dataset_prefix,
            "model_abbr": model_abbr,
            "model_name": model_name,
            "model_prefix": model_prefix,
            "enhancer_name": enhancer_name,
            "llm_name": llm_name,
            "rag": rag,
            "retriever_name": retriever_name,
            "corpus_name": corpus_name,
            "n_samples": int(len(y_true)),
            "n_bootstrap": self.n_bootstrap,
            "random_state": self.random_state,
            "error_rate": error_rate,
            "errors": errors,
        }

        for metric in self.METRIC_COLUMNS:
            values = pd.to_numeric(bootstrap_metrics[metric], errors="coerce")
            values = values[~np.isnan(values)]
            row[metric] = original_metrics.get(metric)
            row[f"{metric}_ci_lower"] = float(np.percentile(values, 2.5)) if len(values) else np.nan
            row[f"{metric}_ci_upper"] = float(np.percentile(values, 97.5)) if len(values) else np.nan

        return row

    def _build_selector_blackbox_baseline_ci_row(
        self,
        df: pd.DataFrame,
        baseline_type: str,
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
        synthesizer_name: str,
        epochs: int,
        n_samples_synthesizer: int,
        n_neighbors: int,
        metric_neighbors: str,
        aggregation_method: str,
        th_model_conf: float,
        th_enhancer_conf: float,
        th_rbo: float,
        n_total: int,
        n_abstain: int,
        n_non_abstain: int,
        coverage: float,
    ) -> Dict:
        target_col = self.info["target"]
        pred_col = f"{model_name}_pred"
        y_true = pd.to_numeric(df[target_col], errors="coerce")
        y_pred = pd.to_numeric(df[pred_col], errors="coerce")
        valid_mask = y_true.notna() & y_pred.notna()
        y_true = y_true.loc[valid_mask].astype(int).reset_index(drop=True)
        y_pred = y_pred.loc[valid_mask].astype(int).reset_index(drop=True)

        original_metrics = self._build_report_metrics(y_true, y_pred)
        bootstrap_metrics = self._stratified_bootstrap_metrics(y_true, y_pred)

        row = {
            "system_type": "selector_blackbox_baseline",
            "baseline_type": baseline_type,
            "dataset": self.dataset_prefix,
            "model_abbr": f"{model_name}_{baseline_type}",
            "model_name": model_name,
            "model_prefix": model_prefix,
            "enhancer_name": enhancer_name,
            "llm_name": llm_name,
            "rag": rag,
            "retriever_name": retriever_name,
            "corpus_name": corpus_name,
            "explainer_name": explainer_name,
            "selector_name": selector_name,
            "top_k": top_k,
            "metric_exp_ranking": metric_exp_ranking,
            "synthesizer_name": synthesizer_name,
            "epochs": epochs,
            "n_samples_synthesizer": n_samples_synthesizer,
            "n_neighbors": n_neighbors,
            "metric_neighbors": metric_neighbors,
            "aggregation_method": aggregation_method,
            "th_model_conf": th_model_conf,
            "th_enhancer_conf": th_enhancer_conf,
            "th_rbo": th_rbo,
            "n_total": n_total,
            "n_non_abstain": n_non_abstain,
            "n_abstain": n_abstain,
            "coverage": coverage,
            "n_samples": int(len(y_true)),
            "n_bootstrap": self.n_bootstrap,
            "random_state": self.random_state,
        }
        for metric in self.METRIC_COLUMNS:
            values = pd.to_numeric(bootstrap_metrics[metric], errors="coerce")
            values = values[~np.isnan(values)]
            row[metric] = original_metrics.get(metric)
            row[f"{metric}_ci_lower"] = float(np.percentile(values, 2.5)) if len(values) else np.nan
            row[f"{metric}_ci_upper"] = float(np.percentile(values, 97.5)) if len(values) else np.nan
        return row

    def _build_selector_ci_row(
        self,
        df: pd.DataFrame,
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
        synthesizer_name: str,
        epochs: int,
        n_samples_synthesizer: int,
        n_neighbors: int,
        metric_neighbors: str,
        aggregation_method: str,
        th_model_conf: float,
        th_enhancer_conf: float,
        th_rbo: float,
    ) -> Dict:
        target_col = self.info["target"]
        pred_col = f"{selector_name}_prediction"
        abstain_col = f"{selector_name}_is_abstain"

        work_df = df.copy()
        work_df[target_col] = pd.to_numeric(work_df[target_col], errors="coerce")
        work_df[pred_col] = pd.to_numeric(work_df[pred_col], errors="coerce")
        work_df[abstain_col] = self._as_bool(work_df[abstain_col])
        work_df = work_df[work_df[target_col].notna()].copy().reset_index(drop=True)
        work_df[target_col] = work_df[target_col].astype(int)

        original_metrics = self._build_selector_metrics(work_df, target_col, pred_col, abstain_col)
        bootstrap_metrics = self._stratified_bootstrap_selector_metrics(
            work_df=work_df,
            target_col=target_col,
            pred_col=pred_col,
            abstain_col=abstain_col,
        )

        selector_label = (
            f"{selector_name}_{model_name}_{explainer_name}_{enhancer_name}_"
            f"{llm_name}_{str(rag)}_{retriever_name}_{corpus_name}"
        )
        row = {
            "system_type": "selector",
            "dataset": self.dataset_prefix,
            "model_abbr": selector_label,
            "model_name": model_name,
            "model_prefix": model_prefix,
            "enhancer_name": enhancer_name,
            "llm_name": llm_name,
            "rag": rag,
            "retriever_name": retriever_name,
            "corpus_name": corpus_name,
            "explainer_name": explainer_name,
            "selector_name": selector_name,
            "top_k": top_k,
            "metric_exp_ranking": metric_exp_ranking,
            "synthesizer_name": synthesizer_name,
            "epochs": epochs,
            "n_samples_synthesizer": n_samples_synthesizer,
            "n_neighbors": n_neighbors,
            "metric_neighbors": metric_neighbors,
            "aggregation_method": aggregation_method,
            "th_model_conf": th_model_conf,
            "th_enhancer_conf": th_enhancer_conf,
            "th_rbo": th_rbo,
            "n_samples": int(len(work_df)),
            "n_bootstrap": self.n_bootstrap,
            "random_state": self.random_state,
            "error_rate": np.nan,
            "errors": np.nan,
        }

        for metric in self.METRIC_COLUMNS + self.SELECTOR_EXTRA_METRIC_COLUMNS:
            values = pd.to_numeric(bootstrap_metrics[metric], errors="coerce")
            values = values[~np.isnan(values)]
            row[metric] = original_metrics.get(metric)
            row[f"{metric}_ci_lower"] = float(np.percentile(values, 2.5)) if len(values) else np.nan
            row[f"{metric}_ci_upper"] = float(np.percentile(values, 97.5)) if len(values) else np.nan
        return row

    def _stratified_bootstrap_metrics(self, y_true: pd.Series, y_pred: pd.Series) -> pd.DataFrame:
        rng = np.random.default_rng(self.random_state)
        class_indices = {
            class_label: np.flatnonzero(y_true.to_numpy() == class_label)
            for class_label in sorted(y_true.unique())
        }

        rows = []
        for _ in range(self.n_bootstrap):
            sampled_indices = [
                rng.choice(indices, size=len(indices), replace=True)
                for indices in class_indices.values()
                if len(indices) > 0
            ]
            sample_idx = np.concatenate(sampled_indices)
            rows.append(self._build_report_metrics(y_true.iloc[sample_idx], y_pred.iloc[sample_idx]))
        return pd.DataFrame(rows)

    def _stratified_bootstrap_selector_metrics(
        self,
        work_df: pd.DataFrame,
        target_col: str,
        pred_col: str,
        abstain_col: str,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(self.random_state)
        y_true = work_df[target_col].to_numpy()
        class_indices = {
            class_label: np.flatnonzero(y_true == class_label)
            for class_label in sorted(pd.unique(y_true))
        }

        rows = []
        for _ in range(self.n_bootstrap):
            sampled_indices = [
                rng.choice(indices, size=len(indices), replace=True)
                for indices in class_indices.values()
                if len(indices) > 0
            ]
            sample_idx = np.concatenate(sampled_indices)
            rows.append(self._build_selector_metrics(work_df.iloc[sample_idx], target_col, pred_col, abstain_col))
        return pd.DataFrame(rows)

    def _build_selector_metrics(
        self,
        df: pd.DataFrame,
        target_col: str,
        pred_col: str,
        abstain_col: str,
    ) -> Dict:
        n_total = len(df)
        abstain = self._as_bool(df[abstain_col])
        accepted_df = df.loc[~abstain].copy()
        n_abstain = int(abstain.sum())
        n_non_abstain = len(accepted_df)

        y_true_all = pd.to_numeric(df[target_col], errors="coerce")
        mask_0 = y_true_all == 0
        mask_1 = y_true_all == 1
        n_true_0 = int(mask_0.sum())
        n_true_1 = int(mask_1.sum())

        y_true = pd.to_numeric(accepted_df[target_col], errors="coerce")
        y_pred = pd.to_numeric(accepted_df[pred_col], errors="coerce")
        valid_mask = y_true.notna() & y_pred.notna()
        metrics = self._build_report_metrics(
            y_true.loc[valid_mask].astype(int),
            y_pred.loc[valid_mask].astype(int),
        )
        metrics.update({
            "coverage": n_non_abstain / n_total if n_total > 0 else np.nan,
            "abstain_rate": n_abstain / n_total if n_total > 0 else np.nan,
            "abstain_rate_0": float((abstain & mask_0).sum() / n_true_0) if n_true_0 > 0 else np.nan,
            "abstain_rate_1": float((abstain & mask_1).sum() / n_true_1) if n_true_1 > 0 else np.nan,
        })
        return metrics

    def _matched_coverage_blackbox_subset(
        self,
        df_selector: pd.DataFrame,
        df_bb: pd.DataFrame,
        model_conf_col: str,
        n_non_abstain: int,
    ) -> pd.DataFrame:
        selector_indices = df_selector[ind].tolist()
        df_bb_scope = df_bb[df_bb[ind].isin(selector_indices)].copy()
        if len(df_bb_scope) != len(df_selector):
            missing = set(selector_indices) - set(df_bb_scope[ind].tolist())
            raise ValueError(
                f"Cannot build matched-coverage blackbox bootstrap baseline: "
                f"{len(missing)} selector rows are missing from blackbox predictions."
            )
        if model_conf_col not in df_bb_scope.columns:
            raise ValueError(f"Missing blackbox confidence column: {model_conf_col}")

        df_bb_scope["_matched_coverage_original_order"] = np.arange(len(df_bb_scope))
        df_bb_scope[model_conf_col] = pd.to_numeric(df_bb_scope[model_conf_col], errors="coerce")
        df_bb_scope[ind] = pd.to_numeric(df_bb_scope[ind], errors="coerce")
        ranked_df = df_bb_scope.sort_values(
            by=[model_conf_col, ind, "_matched_coverage_original_order"],
            ascending=[False, True, True],
            na_position="last",
            kind="mergesort",
        )
        return ranked_df.head(n_non_abstain).drop(columns=["_matched_coverage_original_order"])

    @staticmethod
    def _safe_class_metrics(report_dict: dict, class_label: int) -> dict:
        possible_keys = [str(class_label), str(float(class_label)), class_label, float(class_label)]
        cls = {}
        for key in possible_keys:
            if key in report_dict:
                cls = report_dict[key]
                break
        return {
            f"precision_{class_label}": cls.get("precision"),
            f"recall_{class_label}": cls.get("recall"),
            f"f1-score_{class_label}": cls.get("f1-score"),
        }

    def _build_report_metrics(self, y_true: pd.Series, y_pred: pd.Series) -> dict:
        if len(y_true) == 0:
            return {metric: np.nan for metric in self.METRIC_COLUMNS}

        report = classification_report(
            y_true,
            y_pred,
            output_dict=True,
            zero_division=0,
        )
        macro = report.get("macro avg", {})
        weighted = report.get("weighted avg", {})

        row = {
            "accuracy": report.get("accuracy"),
            "precision_macro": macro.get("precision"),
            "recall_macro": macro.get("recall"),
            "f1-score_macro": macro.get("f1-score"),
            "precision_weighted": weighted.get("precision"),
            "recall_weighted": weighted.get("recall"),
            "f1-score_weighted": weighted.get("f1-score"),
        }
        row.update(self._safe_class_metrics(report, 0))
        row.update(self._safe_class_metrics(report, 1))
        return row

    @staticmethod
    def _as_bool(series: pd.Series) -> pd.Series:
        if series.dtype == bool:
            return series
        return series.astype(str).str.lower().isin(["true", "1", "yes"])

    def _save_report(self, new_df: pd.DataFrame, save_global_evaluator: bool) -> None:
        if save_global_evaluator:
            path = f"{self.dm.global_evaluator_path}classification_bootstrap_ci.csv"
        else:
            path = f"{self.dm.ev_report_path}classification_bootstrap_ci.csv"

        if os.path.exists(path):
            report_df = self.ch.read_dataframe(path, dtype=dtype)
            report_df = pd.concat([report_df, new_df], ignore_index=True)
        else:
            report_df = new_df

        bb_key = ["system_type", "dataset", "model_name", "model_prefix", "n_bootstrap", "random_state"]
        enh_key = [
            "system_type",
            "dataset",
            "enhancer_name",
            "llm_name",
            "rag",
            "retriever_name",
            "corpus_name",
            "n_bootstrap",
            "random_state",
        ]

        bb_df = report_df[report_df["system_type"] == "blackbox"].copy()
        enh_df = report_df[report_df["system_type"] == "enhancer"].copy()
        selector_df = report_df[report_df["system_type"] == "selector"].copy()

        if not bb_df.empty:
            bb_df = bb_df.drop_duplicates(subset=bb_key, keep="last")
        if not enh_df.empty:
            enh_df = enh_df.drop_duplicates(subset=enh_key, keep="last")
        if not selector_df.empty:
            selector_key = [
                "system_type",
                "dataset",
                "model_name",
                "model_prefix",
                "explainer_name",
                "enhancer_name",
                "llm_name",
                "rag",
                "retriever_name",
                "corpus_name",
                "selector_name",
                "top_k",
                "metric_exp_ranking",
                "synthesizer_name",
                "epochs",
                "n_samples_synthesizer",
                "n_neighbors",
                "metric_neighbors",
                "aggregation_method",
                "th_model_conf",
                "th_enhancer_conf",
                "th_rbo",
                "n_bootstrap",
                "random_state",
            ]
            selector_df = selector_df.drop_duplicates(subset=selector_key, keep="last")

        report_df = pd.concat([bb_df, enh_df, selector_df], ignore_index=True)
        self.ch.save_dataframe(report_df, path)

    def _save_selector_blackbox_baseline_report(self, new_df: pd.DataFrame, save_global_evaluator: bool) -> None:
        if save_global_evaluator:
            path = f"{self.dm.selector_path}selector_blackbox_baseline_bootstrap_ci.csv"
        else:
            path = f"{self.dm.ev_report_path}selector_blackbox_baseline_bootstrap_ci.csv"

        if os.path.exists(path):
            report_df = self.ch.read_dataframe(path, dtype=dtype)
            report_df = pd.concat([report_df, new_df], ignore_index=True)
        else:
            report_df = new_df

        key_cols = [
            "system_type",
            "baseline_type",
            "dataset",
            "model_name",
            "model_prefix",
            "explainer_name",
            "enhancer_name",
            "llm_name",
            "rag",
            "retriever_name",
            "corpus_name",
            "selector_name",
            "top_k",
            "metric_exp_ranking",
            "synthesizer_name",
            "epochs",
            "n_samples_synthesizer",
            "n_neighbors",
            "metric_neighbors",
            "aggregation_method",
            "th_model_conf",
            "th_enhancer_conf",
            "th_rbo",
            "n_bootstrap",
            "random_state",
        ]
        report_df = report_df.drop_duplicates(subset=key_cols, keep="last")
        self.ch.save_dataframe(report_df, path)
