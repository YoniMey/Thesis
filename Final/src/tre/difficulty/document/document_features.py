"""
Document-Level Feature Extraction for Difficulty Analysis

This module extracts document-level features that correlate with extraction difficulty.
Features include structural metrics (token/sentence counts), entity composition,
relation type distributions, and ambiguity scores (UNKNOWN ratio, linearity).

Adapted from BaseLine/Features_analysis/DocumentFeatures.py
"""

from typing import Dict, List, Optional
import re
import json
import pickle
import os

from tre.domain.document import Document
from tre.domain.entities import Timex, TLink
from tre.domain.temporal_relations import Relations


class DocumentFeatures:
    """
    Extract document-level features for difficulty analysis.

    Features extracted:
    - Base counts: tokens, sentences, events, timexes, tlinks
    - Timex type composition: DATE, TIME, DURATION ratios
    - Ambiguity scores: UNKNOWN count/ratio, linearity score
    - Density metrics: entities per sentence, tlinks per token
    """

    def __init__(self, doc: Document, difficulty_score: float = None):
        """
        Initialize DocumentFeatures with a Document object.

        Args:
            doc: The Document object to extract features from.
            difficulty_score: The target variable (Y) - Document Difficulty.
                             Computed as -Z_score where Z = (doc_f1 - mean_f1) / std_f1
        """
        self.doc = doc
        self.doc_name = doc.name
        self.difficulty_score = difficulty_score
        self.features: Dict[str, float] = {}

        # Pre-calculated values
        self.tokens = self._tokenize(doc.text)
        self.sentences = self._split_sentences(doc.text)

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization by whitespace and punctuation."""
        if not text:
            return []
        return re.findall(r'\w+|[^\w\s]', text, re.UNICODE)

    def _split_sentences(self, text: str) -> List[str]:
        """Simple sentence splitting."""
        if not text:
            return []
        # Split by ., !, ? followed by space or end of string
        return re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s', text)

    def compute_base_counts(self):
        """Extract base count features."""
        # Text metrics
        self.features['token_count'] = len(self.tokens)
        self.features['sentence_count'] = len(self.sentences)

        # Entity counts
        self.features['event_count'] = len(self.doc.events)
        self.features['timex_count'] = len(self.doc.timexs)

        # TLink count (from closure if available)
        if self.doc.tlink_closure is not None:
            self.features['tlink_count'] = len(self.doc.tlink_closure.all_tlinks)
        else:
            self.features['tlink_count'] = len(self.doc.tlinks)

        # Timex type composition
        timex_types = {
            'DATE': 0,
            'TIME': 0,
            'DURATION': 0,
            'SET': 0
        }

        for timex in self.doc.timexs:
            t_type = getattr(timex, 'timex_type', None)
            if t_type and t_type.upper() in timex_types:
                timex_types[t_type.upper()] += 1

        self.features['count_type_date'] = timex_types['DATE']
        self.features['count_type_time'] = timex_types['TIME']
        self.features['count_type_duration'] = timex_types['DURATION']
        self.features['count_type_set'] = timex_types['SET']

    def compute_ambiguity_scores(self):
        """Extract ambiguity and linearity scores from TLinks."""
        unknown_count = 0
        linear_count = 0  # BEFORE/AFTER
        simultaneous_count = 0

        # Get tlinks from closure or direct
        if self.doc.tlink_closure is not None:
            tlinks = self.doc.tlink_closure.all_tlinks.values()
        else:
            tlinks = self.doc.tlinks

        for tlink in tlinks:
            rel = tlink.relation
            rel_name = rel.name if hasattr(rel, 'name') else str(rel)

            # Check for UNKNOWN variants
            if 'UNKNOWN' in rel_name or 'VAGUE' in rel_name:
                unknown_count += 1

            # Check for Linear (BEFORE, AFTER)
            if rel_name in ['BEFORE', 'AFTER']:
                linear_count += 1

            # Check for SIMULTANEOUS
            if rel_name == 'SIMULTANEOUS':
                simultaneous_count += 1

        self.features['count_unknown'] = unknown_count
        self.features['count_linear'] = linear_count
        self.features['count_simultaneous'] = simultaneous_count

    def compute_interaction_features(self):
        """Extract ratio and density features."""

        def safe_div(n, d):
            return n / d if d > 0 else 0.0

        # Timex composition ratios
        total_timex = self.features.get('timex_count', 0)
        self.features['date_ratio'] = safe_div(self.features.get('count_type_date', 0), total_timex)
        self.features['time_ratio'] = safe_div(self.features.get('count_type_time', 0), total_timex)
        self.features['duration_ratio'] = safe_div(self.features.get('count_type_duration', 0), total_timex)

        # Graph density metrics
        self.features['events_per_timex'] = safe_div(self.features.get('event_count', 0), total_timex)
        self.features['tlink_density'] = safe_div(
            self.features.get('tlink_count', 0),
            self.features.get('token_count', 1)
        )

        # Structural complexity
        self.features['avg_sentence_len'] = safe_div(
            self.features.get('token_count', 0),
            self.features.get('sentence_count', 1)
        )

        # Entity density
        all_entities_count = self.features.get('event_count', 0) + self.features.get('timex_count', 0)
        self.features['entity_count'] = all_entities_count
        self.features['entity_density_sent'] = safe_div(
            all_entities_count,
            self.features.get('sentence_count', 1)
        )

        # Ambiguity ratios
        total_tlinks = self.features.get('tlink_count', 0)
        self.features['unknown_ratio'] = safe_div(self.features.get('count_unknown', 0), total_tlinks)
        self.features['linearity_score'] = safe_div(self.features.get('count_linear', 0), total_tlinks)
        self.features['simultaneous_ratio'] = safe_div(self.features.get('count_simultaneous', 0), total_tlinks)

    def compute_isolation_features(self):
        """Extract isolation-related features."""
        if not hasattr(self.doc, 'isolated_entities'):
            self.features['isolated_count'] = 0
            self.features['isolation_ratio'] = 0.0
            return

        isolated_count = len(self.doc.isolated_entities)
        total_entities = self.features.get('entity_count', len(self.doc.entities))

        self.features['isolated_count'] = isolated_count
        self.features['isolation_ratio'] = isolated_count / total_entities if total_entities > 0 else 0.0

    def calculate_all(self) -> Dict[str, float]:
        """Run all feature extraction methods."""
        self.compute_base_counts()
        self.compute_ambiguity_scores()
        self.compute_interaction_features()
        self.compute_isolation_features()
        return self.features

    def to_dict(self) -> Dict:
        """Return dict representation suitable for JSON serialization."""
        return {
            "doc_name": self.doc_name,
            "difficulty_score": self.difficulty_score,
            "features": self.features
        }

    # Alias for backwards compatibility
    def to_json(self) -> Dict:
        """Alias for to_dict()."""
        return self.to_dict()

    def save(self, output_dir: str):
        """Save features to JSON and Pickle files."""
        os.makedirs(output_dir, exist_ok=True)
        base_path = os.path.join(output_dir, f"{self.doc_name}_features")

        # Save JSON
        with open(f"{base_path}.json", 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

        # Save Pickle
        with open(f"{base_path}.pkl", 'wb') as f:
            pickle.dump(self, f)


def extract_all_document_features(
    docs: Dict[str, Document],
    difficulty_scores: Dict[str, float] = None
) -> List[DocumentFeatures]:
    """
    Extract features from all documents.

    Args:
        docs: Dict mapping doc_name to Document objects
        difficulty_scores: Optional dict mapping doc_name to difficulty score

    Returns:
        List of DocumentFeatures objects
    """
    results = []
    for doc_name, doc in docs.items():
        diff_score = difficulty_scores.get(doc_name) if difficulty_scores else None
        extractor = DocumentFeatures(doc, difficulty_score=diff_score)
        extractor.calculate_all()
        results.append(extractor)
    return results
