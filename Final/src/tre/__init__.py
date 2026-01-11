"""
Temporal Relation Extraction (TRE) Package.

A research system for extracting and analyzing temporal relationships (TLinks)
between events and time expressions using LLMs through the DSPy framework.
"""

__version__ = "0.1.0"

# Re-export key classes for convenient access
from tre.domain import (
    # Entities
    Entity,
    Event,
    EventInstance,
    Timex,
    Signal,
    TLink,
    # Document
    Document,
    # Temporal relations
    Relations,
    all_relations,
    get_relation,
    get_inverse_relation,
)

from tre.extraction import (
    # TLink Closure
    TlinkClosure,
    # Results
    DocumentResult,
    ExperimentResults,
    # DSPy
    configure_dspy_llm,
    IterativeTLinkExtractor,
)

from tre.utils import (
    load_dataset,
    OpenRouterClient,
)

__all__ = [
    # Version
    "__version__",
    # Domain - Entities
    "Entity",
    "Event",
    "EventInstance",
    "Timex",
    "Signal",
    "TLink",
    # Domain - Document
    "Document",
    # Domain - Relations
    "Relations",
    "all_relations",
    "get_relation",
    "get_inverse_relation",
    # Extraction
    "TlinkClosure",
    "DocumentResult",
    "ExperimentResults",
    "configure_dspy_llm",
    "IterativeTLinkExtractor",
    # Utils
    "load_dataset",
    "OpenRouterClient",
]
