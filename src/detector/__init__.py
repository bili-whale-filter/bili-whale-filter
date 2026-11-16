"""Dynamic FIFO vector pool, contrastive k-NN scorer, drift detector, and ablation evaluator."""

from .evaluator import (
    AblationEvaluator,
    CVPredictionItem,
    EvalMetrics,
    calibrate_low_fpr_thresholds,
    compute_z_score_stats,
    find_low_fpr_threshold,
    fit_standardized_oof_logistic_regression,
)
from .knn_scorer import ContrastiveKNNScorer, ScoreBreakdown
from .reporter import (
    export_cv_predictions_csv,
    export_evaluation_markdown,
    export_gray_predictions_csv,
)
from .vector_pool import DriftReport, DynamicDualVectorPool

__all__ = [
    "AblationEvaluator",
    "CVPredictionItem",
    "ContrastiveKNNScorer",
    "DriftReport",
    "DynamicDualVectorPool",
    "EvalMetrics",
    "ScoreBreakdown",
    "calibrate_low_fpr_thresholds",
    "compute_z_score_stats",
    "export_cv_predictions_csv",
    "export_evaluation_markdown",
    "export_gray_predictions_csv",
    "find_low_fpr_threshold",
    "fit_standardized_oof_logistic_regression",
]
