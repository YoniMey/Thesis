from typing import Dict, Any, List
import re
from Document import Document
from entities import Timex, TLink
from temporal_relations import Relations

class DocumentFeatures:
    def __init__(self, doc: Document, difficulty_score: float = None):
        """
        Initialize DocumentFeatures with a Document object.
        
        Args:
            doc: The Document object to extract features from.
            difficulty_score: The target variable (Y) - Document Difficulty.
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
        """Extract Base Counts (Raw)."""
        # A. Base Counts
        self.features['token_count'] = len(self.tokens)
        self.features['sentence_count'] = len(self.sentences)
        
        # Entities
        self.features['event_count'] = len(self.doc.events)
        self.features['timex_count'] = len(self.doc.timexs)
        self.features['tlink_count'] = len(self.doc.tlink_closure.all_tlinks.values())
        
        # Timex Types
        timex_types = {
            'DATE': 0,
            'TIME': 0,
            'DURATION': 0,
            'SET': 0
        }
        
        for timex in self.doc.timexs:
            # Check timex_type attribute (handling variations seen in entities.py)
            t_type = getattr(timex, 'timex_type', None)
            if t_type and t_type.upper() in timex_types:
                timex_types[t_type.upper()] += 1
                
        self.features['count_type_date'] = timex_types['DATE']
        self.features['count_type_time'] = timex_types['TIME']
        self.features['count_type_duration'] = timex_types['DURATION']

    def compute_ambiguity_scores(self):
        """Extract Ambiguity and Linearity scores."""
        unknown_count = 0
        linear_count = 0 # Before/After
        
        for tlink in self.doc.tlink_closure.all_tlinks.values():
            rel = tlink.relation
            # Check for UNKNOWN
            if rel == Relations.UNKNOWN or rel.name == 'UNKNOWN':
                unknown_count += 1
            
            # Check for Linear (BEFORE, AFTER)
            if rel.name in ['BEFORE', 'AFTER']:
                linear_count += 1
                
        self.features['count_unknown'] = unknown_count
        self.features['count_linear'] = linear_count

    def compute_interaction_features(self):
        """Extract Ratios and Density features."""
        
        def safe_div(n, d):
            return n / d if d > 0 else 0.0

        # Timex Composition
        total_timex = self.features.get('timex_count', 0)
        self.features['date_ratio'] = safe_div(self.features.get('count_type_date', 0), total_timex)
        self.features['time_ratio'] = safe_div(self.features.get('count_type_time', 0), total_timex)
        self.features['duration_ratio'] = safe_div(self.features.get('count_type_duration', 0), total_timex)

        # Graph Density
        self.features['events_per_timex'] = safe_div(self.features.get('event_count', 0), total_timex)
        self.features['tlink_density'] = safe_div(self.features.get('tlink_count', 0), self.features.get('token_count', 1)) 

        # Structural Complexity
        self.features['avg_sentence_len'] = safe_div(self.features.get('token_count', 0), self.features.get('sentence_count', 1))
        
        # Interpreting 'entities_count' as all entities (Events + Timexs)
        all_entities_count = self.features.get('event_count', 0) + self.features.get('timex_count', 0)
        self.features['entity_density_sent'] = safe_div(all_entities_count, self.features.get('sentence_count', 1))

        # Ambiguity Scores
        total_tlinks = self.features.get('tlink_count', 0)
        self.features['unknown_ratio'] = safe_div(self.features.get('count_unknown', 0), total_tlinks)
        self.features['linearity_score'] = safe_div(self.features.get('count_linear', 0), total_tlinks)

    def calculate_all(self):
        """Run all extraction methods."""
        self.compute_base_counts()
        self.compute_ambiguity_scores()
        self.compute_interaction_features()
        return self.features

    def to_json(self):
        """Return dict representation suitable for JSON serialization."""
        return {
            "doc_name": self.doc_name,
            "difficulty_score": self.difficulty_score,
            "features": self.features
        }

    def save(self, output_dir: str):
        """Save features to JSON and Pickle files."""
        import json
        import pickle
        import os
        
        os.makedirs(output_dir, exist_ok=True)
        base_path = os.path.join(output_dir, f"{self.doc_name}_features")
        
        # Save JSON
        with open(f"{base_path}.json", 'w') as f:
            json.dump(self.to_json(), f, indent=2)
            
        # Save Pickle
        with open(f"{base_path}.pkl", 'wb') as f:
            pickle.dump(self, f)
