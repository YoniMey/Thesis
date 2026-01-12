"""Domain layer - Core data structures and document handling."""

from tre.domain.entities import (
    Entity,
    Event,
    EventInstance,
    Timex,
    Signal,
    TLink,
)

from tre.domain.tlink_closure import (
    TlinkClosure,
    Chain,
    Trace,
    Relations_union,
)

from tre.domain.document import Document

from tre.domain.temporal_relations import (
    Relations,
    all_relations,
    get_relation,
    get_relation_string,
    get_relation_from_string,
    get_relations_names,
    get_separate_relations,
    get_inverse_relation,
    is_sub_relation,
    RELATION_STRING_TO_ENUM,
    RELATION_STRING_TO_ENUM_START_POINT,
)

from tre.domain import parser

__all__ = [
    # Entities
    "Entity",
    "Event",
    "EventInstance",
    "Timex",
    "Signal",
    "TLink",
    # TLink Closure
    "TlinkClosure",
    "Chain",
    "Trace",
    "Relations_union",
    # Document
    "Document",
    # Temporal relations
    "Relations",
    "all_relations",
    "get_relation",
    "get_relation_string",
    "get_relation_from_string",
    "get_relations_names",
    "get_separate_relations",
    "get_inverse_relation",
    "is_sub_relation",
    "RELATION_STRING_TO_ENUM",
    "RELATION_STRING_TO_ENUM_START_POINT",
    # Parser
    "parser",
]
