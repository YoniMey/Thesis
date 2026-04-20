"""
Feature Extraction for Difficulty Estimation

Extracts features from entity pairs for predicting temporal relation difficulty.
Features include distance metrics, entity type combinations, metadata, and contextual information.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple, Union
import re

from tre.domain.entities import Entity, Event, Timex, Signal


# =============================================================================
# Constants for Categorical Feature Encoding
# =============================================================================

# TimeML Event Classes (7 classes)
EVENT_CLASSES = [
    'OCCURRENCE', 'REPORTING', 'I_ACTION', 'I_STATE',
    'STATE', 'ASPECTUAL', 'PERCEPTION'
]

# TimeML Tense Values (7 tenses)
TENSE_VALUES = [
    'PAST', 'PRESENT', 'FUTURE', 'NONE',
    'INFINITIVE', 'PRESPART', 'PASTPART'
]

# TimeML Aspect Values (4 aspects)
ASPECT_VALUES = ['NONE', 'PERFECTIVE', 'PROGRESSIVE', 'PERFECTIVE_PROGRESSIVE']

# TimeML Polarity Values
POLARITY_VALUES = ['POS', 'NEG']

# TimeML POS Values (4 categories)
POS_VALUES = ['VERB', 'NOUN', 'ADJECTIVE', 'OTHER']

# TimeML Timex Types (4 types)
TIMEX_TYPES = ['DATE', 'TIME', 'DURATION', 'SET']

# Pair Typology (3 combinations)
PAIR_TYPES = ['EVENT_EVENT', 'EVENT_TIMEX', 'TIMEX_TIMEX']

# Common temporal signal words
SIGNAL_WORDS = {
    'before', 'after', 'during', 'while', 'when', 'until', 'since',
    'then', 'later', 'earlier', 'previously', 'subsequently', 'meanwhile',
    'simultaneously', 'following', 'preceding', 'prior', 'next', 'finally',
    'initially', 'eventually', 'immediately', 'once', 'already', 'still', 'yet'
}


@dataclass
class PairFeatures:
    """
    Container for all features extracted from an entity pair.

    Features are organized into categories:
    - Distance features: token_distance, sentence_distance
    - Typology features: pair_type, is_event_event, is_event_timex, is_timex_timex
    - Entity A metadata: a_* features
    - Entity B metadata: b_* features
    - Contextual features: same_sentence, has_signal_between, signal_count
    """

    # Identification
    entity_a_id: str = None
    entity_b_id: str = None

    # Distance features
    token_distance: int = 0
    sentence_distance: int = 0
    char_distance: int = 0

    # Typology features (one-hot style)
    pair_type: str = None  # 'EVENT_EVENT', 'EVENT_TIMEX', 'TIMEX_TIMEX'
    is_event_event: bool = False
    is_event_timex: bool = False
    is_timex_timex: bool = False

    # Entity A metadata (Event)
    a_is_event: bool = False
    a_class: str = None
    a_tense: str = None
    a_aspect: str = None
    a_polarity: str = None
    a_pos: str = None
    a_modality: str = None
    a_nt_type: str = None

    # Entity A metadata (Timex)
    a_is_timex: bool = False
    a_timex_type: str = None
    a_is_dct: bool = False
    a_has_value: bool = False
    a_value_pattern: str = None  # e.g., 'YYYY-MM-DD', 'YYYY-MM', 'relative', etc.

    # Entity B metadata (Event)
    b_is_event: bool = False
    b_class: str = None
    b_tense: str = None
    b_aspect: str = None
    b_polarity: str = None
    b_pos: str = None
    b_modality: str = None
    b_nt_type: str = None

    # Entity B metadata (Timex)
    b_is_timex: bool = False
    b_timex_type: str = None
    b_is_dct: bool = False
    b_has_value: bool = False
    b_value_pattern: str = None

    # Contextual features
    same_sentence: bool = False
    has_signal_between: bool = False
    signal_count: int = 0
    signals_between: List[str] = field(default_factory=list)

    # Ordering
    a_appears_first: bool = True

    # Combined features (comparing A and B metadata)
    same_tense: bool = False           # For Event-Event pairs: both have same tense
    same_aspect: bool = False          # For Event-Event pairs: both have same aspect
    same_class: bool = False           # For Event-Event pairs: both have same event class
    same_polarity: bool = False        # For Event-Event pairs: both have same polarity
    same_pos: bool = False             # For Event-Event pairs: both have same POS
    same_timex_type: bool = False      # For Timex-Timex pairs: both have same timex type
    involves_dct: bool = False         # True if either entity is DCT
    both_have_values: bool = False     # For Timex pairs: both have normalized values
    tense_shift: str = None            # e.g., 'PAST_PRESENT', 'PRESENT_FUTURE', None if same

    def to_dict(self) -> Dict[str, Any]:
        """Convert features to dictionary format."""
        return {
            'entity_a_id': self.entity_a_id,
            'entity_b_id': self.entity_b_id,
            'token_distance': self.token_distance,
            'sentence_distance': self.sentence_distance,
            'char_distance': self.char_distance,
            'pair_type': self.pair_type,
            'is_event_event': self.is_event_event,
            'is_event_timex': self.is_event_timex,
            'is_timex_timex': self.is_timex_timex,
            'a_is_event': self.a_is_event,
            'a_class': self.a_class,
            'a_tense': self.a_tense,
            'a_aspect': self.a_aspect,
            'a_polarity': self.a_polarity,
            'a_pos': self.a_pos,
            'a_modality': self.a_modality,
            'a_nt_type': self.a_nt_type,
            'a_is_timex': self.a_is_timex,
            'a_timex_type': self.a_timex_type,
            'a_is_dct': self.a_is_dct,
            'a_has_value': self.a_has_value,
            'a_value_pattern': self.a_value_pattern,
            'b_is_event': self.b_is_event,
            'b_class': self.b_class,
            'b_tense': self.b_tense,
            'b_aspect': self.b_aspect,
            'b_polarity': self.b_polarity,
            'b_pos': self.b_pos,
            'b_modality': self.b_modality,
            'b_nt_type': self.b_nt_type,
            'b_is_timex': self.b_is_timex,
            'b_timex_type': self.b_timex_type,
            'b_is_dct': self.b_is_dct,
            'b_has_value': self.b_has_value,
            'b_value_pattern': self.b_value_pattern,
            'same_sentence': self.same_sentence,
            'has_signal_between': self.has_signal_between,
            'signal_count': self.signal_count,
            'signals_between': self.signals_between,
            'a_appears_first': self.a_appears_first,
            # Combined features
            'same_tense': self.same_tense,
            'same_aspect': self.same_aspect,
            'same_class': self.same_class,
            'same_polarity': self.same_polarity,
            'same_pos': self.same_pos,
            'same_timex_type': self.same_timex_type,
            'involves_dct': self.involves_dct,
            'both_have_values': self.both_have_values,
            'tense_shift': self.tense_shift,
        }

    def to_feature_vector(self, include_categorical: bool = True) -> Dict[str, float]:
        """
        Convert features to a numeric feature vector for ML models.

        Categorical features are one-hot encoded.
        Boolean features are converted to 0/1.

        Args:
            include_categorical: Whether to include one-hot encoded categorical features

        Returns:
            Dictionary mapping feature names to numeric values
        """
        vector = {}

        # Numeric features
        vector['token_distance'] = float(self.token_distance)
        vector['sentence_distance'] = float(self.sentence_distance)
        vector['char_distance'] = float(self.char_distance)

        # Boolean features -> 0/1
        vector['is_event_event'] = 1.0 if self.is_event_event else 0.0
        vector['is_event_timex'] = 1.0 if self.is_event_timex else 0.0
        vector['is_timex_timex'] = 1.0 if self.is_timex_timex else 0.0
        vector['a_is_event'] = 1.0 if self.a_is_event else 0.0
        vector['a_is_timex'] = 1.0 if self.a_is_timex else 0.0
        vector['a_is_dct'] = 1.0 if self.a_is_dct else 0.0
        vector['a_has_value'] = 1.0 if self.a_has_value else 0.0
        vector['b_is_event'] = 1.0 if self.b_is_event else 0.0
        vector['b_is_timex'] = 1.0 if self.b_is_timex else 0.0
        vector['b_is_dct'] = 1.0 if self.b_is_dct else 0.0
        vector['b_has_value'] = 1.0 if self.b_has_value else 0.0
        vector['same_sentence'] = 1.0 if self.same_sentence else 0.0
        vector['has_signal_between'] = 1.0 if self.has_signal_between else 0.0
        vector['signal_count'] = float(self.signal_count)
        vector['a_appears_first'] = 1.0 if self.a_appears_first else 0.0

        if include_categorical:
            # One-hot encode categorical features

            # Entity A class (Event)
            for cls in EVENT_CLASSES:
                vector[f'a_class_{cls}'] = 1.0 if self.a_class == cls else 0.0
            vector['a_class_UNKNOWN'] = 1.0 if self.a_class is None and self.a_is_event else 0.0

            # Entity A tense
            for tense in TENSE_VALUES:
                vector[f'a_tense_{tense}'] = 1.0 if self.a_tense == tense else 0.0
            vector['a_tense_UNKNOWN'] = 1.0 if self.a_tense is None and self.a_is_event else 0.0

            # Entity A aspect
            for aspect in ASPECT_VALUES:
                vector[f'a_aspect_{aspect}'] = 1.0 if self.a_aspect == aspect else 0.0
            vector['a_aspect_UNKNOWN'] = 1.0 if self.a_aspect is None and self.a_is_event else 0.0

            # Entity A polarity
            for pol in POLARITY_VALUES:
                vector[f'a_polarity_{pol}'] = 1.0 if self.a_polarity == pol else 0.0
            vector['a_polarity_UNKNOWN'] = 1.0 if self.a_polarity is None and self.a_is_event else 0.0

            # Entity A POS
            for pos in POS_VALUES:
                vector[f'a_pos_{pos}'] = 1.0 if self.a_pos == pos else 0.0
            vector['a_pos_UNKNOWN'] = 1.0 if self.a_pos is None and self.a_is_event else 0.0

            # Entity A timex type
            for ttype in TIMEX_TYPES:
                vector[f'a_timex_type_{ttype}'] = 1.0 if self.a_timex_type == ttype else 0.0
            vector['a_timex_type_UNKNOWN'] = 1.0 if self.a_timex_type is None and self.a_is_timex else 0.0

            # Entity B class (Event)
            for cls in EVENT_CLASSES:
                vector[f'b_class_{cls}'] = 1.0 if self.b_class == cls else 0.0
            vector['b_class_UNKNOWN'] = 1.0 if self.b_class is None and self.b_is_event else 0.0

            # Entity B tense
            for tense in TENSE_VALUES:
                vector[f'b_tense_{tense}'] = 1.0 if self.b_tense == tense else 0.0
            vector['b_tense_UNKNOWN'] = 1.0 if self.b_tense is None and self.b_is_event else 0.0

            # Entity B aspect
            for aspect in ASPECT_VALUES:
                vector[f'b_aspect_{aspect}'] = 1.0 if self.b_aspect == aspect else 0.0
            vector['b_aspect_UNKNOWN'] = 1.0 if self.b_aspect is None and self.b_is_event else 0.0

            # Entity B polarity
            for pol in POLARITY_VALUES:
                vector[f'b_polarity_{pol}'] = 1.0 if self.b_polarity == pol else 0.0
            vector['b_polarity_UNKNOWN'] = 1.0 if self.b_polarity is None and self.b_is_event else 0.0

            # Entity B POS
            for pos in POS_VALUES:
                vector[f'b_pos_{pos}'] = 1.0 if self.b_pos == pos else 0.0
            vector['b_pos_UNKNOWN'] = 1.0 if self.b_pos is None and self.b_is_event else 0.0

            # Entity B timex type
            for ttype in TIMEX_TYPES:
                vector[f'b_timex_type_{ttype}'] = 1.0 if self.b_timex_type == ttype else 0.0
            vector['b_timex_type_UNKNOWN'] = 1.0 if self.b_timex_type is None and self.b_is_timex else 0.0

        # Combined features (boolean -> 0/1)
        vector['same_tense'] = 1.0 if self.same_tense else 0.0
        vector['same_aspect'] = 1.0 if self.same_aspect else 0.0
        vector['same_class'] = 1.0 if self.same_class else 0.0
        vector['same_polarity'] = 1.0 if self.same_polarity else 0.0
        vector['same_pos'] = 1.0 if self.same_pos else 0.0
        vector['same_timex_type'] = 1.0 if self.same_timex_type else 0.0
        vector['involves_dct'] = 1.0 if self.involves_dct else 0.0
        vector['both_have_values'] = 1.0 if self.both_have_values else 0.0

        # Tense shift (one-hot encode common combinations)
        tense_shift_patterns = [
            'PAST_PRESENT', 'PRESENT_PAST', 'PAST_FUTURE', 'FUTURE_PAST',
            'PRESENT_FUTURE', 'FUTURE_PRESENT', 'PAST_NONE', 'NONE_PAST',
            'PRESENT_NONE', 'NONE_PRESENT', 'FUTURE_NONE', 'NONE_FUTURE'
        ]
        for pattern in tense_shift_patterns:
            vector[f'tense_shift_{pattern}'] = 1.0 if self.tense_shift == pattern else 0.0
        vector['tense_shift_OTHER'] = 1.0 if self.tense_shift is not None and self.tense_shift not in tense_shift_patterns else 0.0

        return vector


# =============================================================================
# Distance Calculations
# =============================================================================

def get_token_distance(entity_a: Entity, entity_b: Entity, text: str) -> int:
    """
    Calculate the token distance between two entities.

    Token distance is the number of tokens (words) between the end of the
    first entity and the start of the second entity.

    Args:
        entity_a: First entity
        entity_b: Second entity
        text: Document text

    Returns:
        Number of tokens between entities (0 if adjacent or overlapping)
    """
    if entity_a.offsets is None or entity_b.offsets is None:
        return -1  # Unknown distance

    # Determine which entity appears first
    if entity_a.offsets[0] <= entity_b.offsets[0]:
        first, second = entity_a, entity_b
    else:
        first, second = entity_b, entity_a

    # Get text between entities
    start = first.offsets[1]
    end = second.offsets[0]

    if start >= end:
        return 0  # Overlapping or adjacent

    between_text = text[start:end]

    # Count tokens (simple whitespace tokenization)
    tokens = between_text.split()
    return len(tokens)


def get_sentence_distance(entity_a: Entity, entity_b: Entity, text: str) -> int:
    """
    Calculate the sentence distance between two entities.

    Sentence distance is the number of sentence boundaries between the entities.
    Returns 0 if both entities are in the same sentence.

    Args:
        entity_a: First entity
        entity_b: Second entity
        text: Document text

    Returns:
        Number of sentences between entities (0 if same sentence)
    """
    if entity_a.offsets is None or entity_b.offsets is None:
        return -1  # Unknown distance

    # Determine which entity appears first
    if entity_a.offsets[0] <= entity_b.offsets[0]:
        first, second = entity_a, entity_b
    else:
        first, second = entity_b, entity_a

    # Get text between entities
    start = first.offsets[1]
    end = second.offsets[0]

    if start >= end:
        return 0  # Overlapping or adjacent (same sentence)

    between_text = text[start:end]

    # Count sentence boundaries (simple heuristic: ., !, ?)
    # This is a simplified approach; could use nltk or spacy for better accuracy
    sentence_endings = re.findall(r'[.!?]+\s+[A-Z]', between_text)
    return len(sentence_endings)


def get_char_distance(entity_a: Entity, entity_b: Entity) -> int:
    """
    Calculate the character distance between two entities.

    Args:
        entity_a: First entity
        entity_b: Second entity

    Returns:
        Number of characters between entities (0 if adjacent or overlapping)
    """
    if entity_a.offsets is None or entity_b.offsets is None:
        return -1  # Unknown distance

    # Determine which entity appears first
    if entity_a.offsets[0] <= entity_b.offsets[0]:
        first, second = entity_a, entity_b
    else:
        first, second = entity_b, entity_a

    distance = second.offsets[0] - first.offsets[1]
    return max(0, distance)


# =============================================================================
# Pair Typology
# =============================================================================

def get_pair_typology(entity_a: Entity, entity_b: Entity) -> str:
    """
    Determine the typology of an entity pair.

    Args:
        entity_a: First entity
        entity_b: Second entity

    Returns:
        One of: 'EVENT_EVENT', 'EVENT_TIMEX', 'TIMEX_TIMEX'
    """
    a_is_event = isinstance(entity_a, Event)
    b_is_event = isinstance(entity_b, Event)

    if a_is_event and b_is_event:
        return 'EVENT_EVENT'
    elif not a_is_event and not b_is_event:
        return 'TIMEX_TIMEX'
    else:
        return 'EVENT_TIMEX'


# =============================================================================
# Entity Metadata Extraction
# =============================================================================

def _extract_event_metadata(event: Event) -> Dict[str, Any]:
    """Extract metadata features from an Event entity."""
    metadata = {
        'is_event': True,
        'is_timex': False,
        'class': event.class_,
        'tense': event.tense,
        'pos': event.pos,
        'nt_type': getattr(event, 'nt_type', None),
        'aspect': None,
        'polarity': None,
        'modality': None,
    }

    # Try to get aspect/polarity/modality from first instance
    if event.instances:
        inst = event.instances[0]
        metadata['aspect'] = inst.aspect
        metadata['polarity'] = inst.polarity
        metadata['modality'] = inst.modality
        # Prefer instance tense if available
        if inst.tense is not None:
            metadata['tense'] = inst.tense
        if inst.pos is not None:
            metadata['pos'] = inst.pos

    return metadata


def _classify_timex_value_pattern(value: str) -> str:
    """
    Classify a timex value into a pattern category.

    Args:
        value: The timex value string (e.g., '1998-01-15', 'P3D', 'XXXX-WXX')

    Returns:
        Pattern category: 'FULL_DATE', 'YEAR_MONTH', 'YEAR', 'DURATION',
        'RELATIVE', 'TIME', 'SET', 'OTHER'
    """
    if value is None:
        return None

    value = str(value).upper()

    # Full date: YYYY-MM-DD
    if re.match(r'^\d{4}-\d{2}-\d{2}$', value):
        return 'FULL_DATE'

    # Year-month: YYYY-MM
    if re.match(r'^\d{4}-\d{2}$', value):
        return 'YEAR_MONTH'

    # Year only: YYYY
    if re.match(r'^\d{4}$', value):
        return 'YEAR'

    # Duration: PnD, PnM, PnY, PT...
    if value.startswith('P'):
        return 'DURATION'

    # Time: contains T followed by time
    if re.match(r'.*T\d{2}', value):
        return 'TIME'

    # Relative/underspecified: contains X
    if 'X' in value:
        return 'RELATIVE'

    # Reference words
    if value in ['PAST_REF', 'PRESENT_REF', 'FUTURE_REF']:
        return 'RELATIVE'

    return 'OTHER'


def _extract_timex_metadata(timex: Timex) -> Dict[str, Any]:
    """Extract metadata features from a Timex entity."""
    value = timex.value
    return {
        'is_event': False,
        'is_timex': True,
        'timex_type': getattr(timex, 'timex_type', None),
        'is_dct': timex.is_dct,
        'has_value': value is not None,
        'value_pattern': _classify_timex_value_pattern(value),
    }


# =============================================================================
# Contextual Features
# =============================================================================

def _find_signals_between(
    entity_a: Entity,
    entity_b: Entity,
    text: str,
    signals: set = None
) -> Tuple[List[str], int]:
    """
    Find signal words between two entities.

    Args:
        entity_a: First entity
        entity_b: Second entity
        text: Document text
        signals: Set of Signal objects from the document (optional)

    Returns:
        Tuple of (list of signal words found, count)
    """
    if entity_a.offsets is None or entity_b.offsets is None:
        return [], 0

    # Determine which entity appears first
    if entity_a.offsets[0] <= entity_b.offsets[0]:
        first, second = entity_a, entity_b
    else:
        first, second = entity_b, entity_a

    start = first.offsets[1]
    end = second.offsets[0]

    if start >= end:
        return [], 0

    found_signals = []

    # Check document signals if provided
    if signals:
        for sig in signals:
            if sig.offsets and start <= sig.offsets[0] < end:
                found_signals.append(sig.text.lower())

    # Also check for common signal words in text
    between_text = text[start:end].lower()
    for word in SIGNAL_WORDS:
        # Match whole words only
        if re.search(r'\b' + re.escape(word) + r'\b', between_text):
            if word not in found_signals:
                found_signals.append(word)

    return found_signals, len(found_signals)


def _check_same_sentence(entity_a: Entity, entity_b: Entity, text: str) -> bool:
    """
    Check if two entities are in the same sentence.

    Args:
        entity_a: First entity
        entity_b: Second entity
        text: Document text

    Returns:
        True if entities are in the same sentence
    """
    return get_sentence_distance(entity_a, entity_b, text) == 0


# =============================================================================
# Main Feature Extraction Function
# =============================================================================

def extract_pair_features(
    entity_a: Entity,
    entity_b: Entity,
    document: 'Document' = None,
    text: str = None,
    signals: set = None,
) -> PairFeatures:
    """
    Extract all features for an entity pair.

    Args:
        entity_a: First entity (Event or Timex)
        entity_b: Second entity (Event or Timex)
        document: Optional Document object (provides text and signals)
        text: Document text (required if document not provided)
        signals: Set of Signal objects (optional, can be from document)

    Returns:
        PairFeatures object containing all extracted features
    """
    # Get text and signals from document if not provided
    if document is not None:
        text = document.text if text is None else text
        signals = document.signals if signals is None else signals

    if text is None:
        text = ""

    if signals is None:
        signals = set()

    features = PairFeatures()

    # Identification
    features.entity_a_id = entity_a.id
    features.entity_b_id = entity_b.id

    # Distance features
    features.token_distance = get_token_distance(entity_a, entity_b, text)
    features.sentence_distance = get_sentence_distance(entity_a, entity_b, text)
    features.char_distance = get_char_distance(entity_a, entity_b)

    # Typology features
    pair_type = get_pair_typology(entity_a, entity_b)
    features.pair_type = pair_type
    features.is_event_event = (pair_type == 'EVENT_EVENT')
    features.is_event_timex = (pair_type == 'EVENT_TIMEX')
    features.is_timex_timex = (pair_type == 'TIMEX_TIMEX')

    # Entity A metadata
    if isinstance(entity_a, Event):
        meta_a = _extract_event_metadata(entity_a)
        features.a_is_event = True
        features.a_class = meta_a['class']
        features.a_tense = meta_a['tense']
        features.a_aspect = meta_a['aspect']
        features.a_polarity = meta_a['polarity']
        features.a_pos = meta_a['pos']
        features.a_modality = meta_a['modality']
        features.a_nt_type = meta_a['nt_type']
    elif isinstance(entity_a, Timex):
        meta_a = _extract_timex_metadata(entity_a)
        features.a_is_timex = True
        features.a_timex_type = meta_a['timex_type']
        features.a_is_dct = meta_a['is_dct']
        features.a_has_value = meta_a['has_value']
        features.a_value_pattern = meta_a['value_pattern']

    # Entity B metadata
    if isinstance(entity_b, Event):
        meta_b = _extract_event_metadata(entity_b)
        features.b_is_event = True
        features.b_class = meta_b['class']
        features.b_tense = meta_b['tense']
        features.b_aspect = meta_b['aspect']
        features.b_polarity = meta_b['polarity']
        features.b_pos = meta_b['pos']
        features.b_modality = meta_b['modality']
        features.b_nt_type = meta_b['nt_type']
    elif isinstance(entity_b, Timex):
        meta_b = _extract_timex_metadata(entity_b)
        features.b_is_timex = True
        features.b_timex_type = meta_b['timex_type']
        features.b_is_dct = meta_b['is_dct']
        features.b_has_value = meta_b['has_value']
        features.b_value_pattern = meta_b['value_pattern']

    # Contextual features
    features.same_sentence = _check_same_sentence(entity_a, entity_b, text)
    signals_found, signal_count = _find_signals_between(entity_a, entity_b, text, signals)
    features.has_signal_between = signal_count > 0
    features.signal_count = signal_count
    features.signals_between = signals_found

    # Ordering
    if entity_a.offsets and entity_b.offsets:
        features.a_appears_first = entity_a.offsets[0] <= entity_b.offsets[0]
    else:
        features.a_appears_first = True

    # Combined features (comparing A and B metadata)
    _compute_combined_features(features)

    return features


def _compute_combined_features(features: PairFeatures) -> None:
    """
    Compute combined features that compare metadata between entity A and B.

    Modifies the features object in place.
    """
    # Event-Event comparisons
    if features.a_is_event and features.b_is_event:
        # Same tense (only if both have tense defined)
        if features.a_tense is not None and features.b_tense is not None:
            features.same_tense = (features.a_tense == features.b_tense)
            # Compute tense shift
            if not features.same_tense:
                features.tense_shift = f"{features.a_tense}_{features.b_tense}"

        # Same aspect
        if features.a_aspect is not None and features.b_aspect is not None:
            features.same_aspect = (features.a_aspect == features.b_aspect)

        # Same class
        if features.a_class is not None and features.b_class is not None:
            features.same_class = (features.a_class == features.b_class)

        # Same polarity
        if features.a_polarity is not None and features.b_polarity is not None:
            features.same_polarity = (features.a_polarity == features.b_polarity)

        # Same POS
        if features.a_pos is not None and features.b_pos is not None:
            features.same_pos = (features.a_pos == features.b_pos)

    # Timex-Timex comparisons
    if features.a_is_timex and features.b_is_timex:
        # Same timex type
        if features.a_timex_type is not None and features.b_timex_type is not None:
            features.same_timex_type = (features.a_timex_type == features.b_timex_type)

        # Both have values
        features.both_have_values = features.a_has_value and features.b_has_value

    # DCT involvement (any pair type)
    features.involves_dct = features.a_is_dct or features.b_is_dct


def extract_all_pair_features(
    document: 'Document',
    pairs: List[Tuple[Entity, Entity]] = None,
) -> List[PairFeatures]:
    """
    Extract features for all entity pairs in a document.

    Args:
        document: Document object
        pairs: Optional list of entity pairs. If None, uses document.get_pairs_for_classification()

    Returns:
        List of PairFeatures objects
    """
    if pairs is None:
        pairs = document.get_pairs_for_classification(all_pairs=False)

    features_list = []
    for entity_a, entity_b in pairs:
        features = extract_pair_features(entity_a, entity_b, document)
        features_list.append(features)

    return features_list
