"""Extraction layer - TLink extraction and result handling."""

# Re-export from domain layer for backwards compatibility
from tre.domain.tlink_closure import (
    TlinkClosure,
    Chain,
    Trace,
    Relations_union,
)

from tre.extraction.results import (
    DocumentResult,
    ExperimentResults,
    IsolatedDocumentResult,
    IsolatedExperimentResults,
    compute_confusion_matrix,
    compute_metrics_from_matrix,
    calculate_metrics_with_sklearn,
    get_aligned_lists,
    aggregate_confusion_matrices,
    calculate_documents_difficulty,
)

from tre.extraction.dspy_tlinks import (
    configure_dspy_llm,
    IterativeTLinkExtractor,
    BatchTLinkClassificationSignature,
    BatchStartPointClassificationSignature,
    BatchIsolationClassificationSignature,
)

__all__ = [
    # TLink Closure
    "TlinkClosure",
    "Chain",
    "Trace",
    "Relations_union",
    # Results
    "DocumentResult",
    "ExperimentResults",
    "IsolatedDocumentResult",
    "IsolatedExperimentResults",
    "compute_confusion_matrix",
    "compute_metrics_from_matrix",
    "calculate_metrics_with_sklearn",
    "get_aligned_lists",
    "aggregate_confusion_matrices",
    "calculate_documents_difficulty",
    # DSPy TLinks
    "configure_dspy_llm",
    "IterativeTLinkExtractor",
    "BatchTLinkClassificationSignature",
    "BatchStartPointClassificationSignature",
    "BatchIsolationClassificationSignature",
]
