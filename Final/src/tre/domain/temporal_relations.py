import enum
from typing import List, Union
import tieval.temporal_relation
import numpy as np

# enum.Flag allows to use bitwise operators directly on the members.
# enum.auto() automatically assigns powers of two (1, 2, 4, 8, 16).
class Relations(enum.Flag):
    CONTRADICTION = 0
    BEFORE = enum.auto() # 1
    AFTER = enum.auto() # 2
    SIMULTANEOUS = enum.auto() # 4
    INCLUDES = enum.auto() # 8
    IS_INCLUDED = enum.auto() # 16
    
    # A special member for a set of all possible relations
    UNKNOWN = BEFORE | AFTER | INCLUDES | IS_INCLUDED | SIMULTANEOUS

    # --- Start Point Mode Definitions ---
    # Value: 7 (111) - Excludes INCLUDES/IS_INCLUDED
    UNKNOWN_START_POINT = BEFORE | AFTER | SIMULTANEOUS

    def __hash__(self) -> int:
        return hash(self.value)
    
    def __eq__(self, other: 'Relations') -> bool:
        if not isinstance(other, Relations):
            return False
        return self.value == other.value
    
    def __lt__(self, other):
        if not isinstance(other, Relations):
            return False
        return self.value < other.value
    
    def __gt__(self, other):
        if not isinstance(other, Relations):
            return False
        return self.value > other.value
    
    
    
    def is_single_relation(self):
        """Check if this relation represents a single temporal relationship (not a combination)."""
        return self in [Relations.BEFORE, Relations.AFTER, Relations.INCLUDES, 
                       Relations.IS_INCLUDED, Relations.SIMULTANEOUS]

def all_relations(include_unknown: bool = False, start_point: bool = False):
    if include_unknown:
        if start_point:
            return [Relations.BEFORE, Relations.AFTER, Relations.SIMULTANEOUS, Relations.UNKNOWN_START_POINT]
        else:
            return [Relations.BEFORE, Relations.AFTER, Relations.INCLUDES, Relations.IS_INCLUDED, Relations.SIMULTANEOUS, Relations.UNKNOWN]

    else:
        if start_point:
            return [Relations.BEFORE, Relations.AFTER, Relations.SIMULTANEOUS]
        else:
            return [Relations.BEFORE, Relations.AFTER, Relations.INCLUDES, Relations.IS_INCLUDED, Relations.SIMULTANEOUS]

RELATION_STRING_TO_ENUM = {
    "BEFORE": Relations.BEFORE,
    "AFTER": Relations.AFTER,
    "INCLUDES": Relations.INCLUDES,
    "IS_INCLUDED": Relations.IS_INCLUDED,
    "SIMULTANEOUS": Relations.SIMULTANEOUS,
    "VAGUE": Relations.UNKNOWN, # Map VAGUE to UNKNOWN as it's not in this logic
    # Additional TimeBank 1.2 relations - map to closest equivalents
    "DURING": Relations.IS_INCLUDED,  # A is contained within B (same as IS_INCLUDED).
    "DURING_INV": Relations.INCLUDES,  # A contains B (same as INCLUDES).
    "ENDED_BY": Relations.IS_INCLUDED,  # A and B end at the same time, but B starts later.
    "BEGINS": Relations.IS_INCLUDED,   # A and B start at the same time, but A finishes first.
    "ENDS": Relations.INCLUDES, # A and B end at the same time, but A starts later.
    "BEGUN_BY": Relations.IS_INCLUDED, # A and B start at the same time, but B finishes first.
    "IBEFORE": Relations.BEFORE,   # A finishes at the exact moment B starts.
    "IAFTER": Relations.AFTER,     # A starts at the exact moment B finishes.
    "IDENTITY": Relations.SIMULTANEOUS, # A and B refer to the same event (same as SIMULTANEOUS).
    "UNKNOWN": Relations.UNKNOWN,
    "CONTRADICTION": Relations.CONTRADICTION,
    "OVERLAP": Relations.BEFORE,
}
RELATION_STRING_TO_ENUM_START_POINT = {
    "BEFORE": Relations.BEFORE,
    "AFTER": Relations.AFTER,
    "SIMULTANEOUS": Relations.SIMULTANEOUS,
    "UNKNOWN": Relations.UNKNOWN_START_POINT, # was Relations.UNKNOWN - can cause problems
    "VAGUE": Relations.UNKNOWN_START_POINT,
    "UNKNOWN_START_POINT": Relations.UNKNOWN_START_POINT,
}

RELATION_ENUM_TO_STRING = {v: k for k, v in RELATION_STRING_TO_ENUM.items()}
def get_relation_string(relation: Relations) -> str:
    return RELATION_ENUM_TO_STRING[relation]

def get_relation_from_string(relation: str, start_point: bool = False) -> Relations:
    str_relations = ["BEFORE", "AFTER", "INCLUDES", "IS_INCLUDED", "SIMULTANEOUS", "VAGUE","DURING", "DURING_INV", "ENDED_BY", "BEGINS", "ENDS", "BEGUN_BY", "IBEFORE", "IAFTER", "IDENTITY", "OVERLAP","CONTRADICTION", "UNKNOWN"]
    if relation.upper() in str_relations:
        if start_point:
            return RELATION_STRING_TO_ENUM_START_POINT[relation.upper()]
        return RELATION_STRING_TO_ENUM[relation.upper()]
    raise ValueError(f"Invalid relation string: {relation}")

def get_relation(relation: Union[str, int, tieval.temporal_relation.TemporalRelation]) -> Relations:
    if isinstance(relation, str):
        return get_relation_from_string(relation)
    elif isinstance(relation, int):
        return Relations(relation)
    elif isinstance(relation, tieval.temporal_relation.TemporalRelation):
        return get_relation_from_string(str(relation))
    else:
        raise ValueError(f"Invalid relation type: {type(relation)}")

def get_relations_names(val: Union[int, np.int8, Relations]) -> List[str]:
    """Helper to convert an integer flag back to a list of names."""
    if isinstance(val, Relations):
        if val == Relations.CONTRADICTION:
            return ["CONTRADICTION"]
        elif val == Relations.UNKNOWN:
            return ["UNKNOWN"]
        return [r.name for r in all_relations() if r in val]
    elif isinstance(val, int) or isinstance(val, np.int8):
        if val == Relations.CONTRADICTION.value:
            return ["CONTRADICTION"]
        elif val == Relations.UNKNOWN.value:
            return ["UNKNOWN"]
        flag = Relations(val)
        return [r.name for r in all_relations() if r in flag and r != Relations.CONTRADICTION]
    else:
        raise ValueError(f"Invalid relation type: {type(val)}")

def get_separate_relations(relation: Relations, exclude_unknown: bool = True, start_point: bool = False):
    if (relation == Relations.UNKNOWN or relation == Relations.UNKNOWN_START_POINT) and not exclude_unknown:
        return [relation]
    return [r for r in all_relations(start_point=start_point) if r in relation]

def is_sub_relation(sub: Relations, container: Relations) -> bool:
    return (container & sub) == sub

def get_inverse_relation(relation: Relations):
    inverse_map = {
        Relations.BEFORE: Relations.AFTER,
        Relations.AFTER: Relations.BEFORE,
        Relations.INCLUDES: Relations.IS_INCLUDED,
        Relations.IS_INCLUDED: Relations.INCLUDES,
        Relations.SIMULTANEOUS: Relations.SIMULTANEOUS,
        Relations.UNKNOWN: Relations.UNKNOWN,
        Relations.UNKNOWN_START_POINT: Relations.UNKNOWN_START_POINT,
        Relations.CONTRADICTION: Relations.CONTRADICTION,
    }
    inverse_relation = Relations.CONTRADICTION
    
    for r in all_relations():
        if r in relation:
            inverse_relation |= inverse_map[r]
    return inverse_relation