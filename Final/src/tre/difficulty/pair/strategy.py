"""
Difficulty Scoring Strategies for Batch Ordering

Provides a unified DifficultyStrategy class that computes per-pair difficulty
scores for TlinkClosure batch ordering. Supports three modes:

- oracle: Derives difficulty from known experiment results (upper-bound validation)
- model: Uses a trained CombinedDifficultyModel for prediction
- precomputed: Uses a pre-loaded scores dictionary

Each strategy is per-document and tightly coupled to its TlinkClosure instance.
"""

from typing import Dict, List, Literal, Tuple, TYPE_CHECKING

from tre.domain.entities import EventInstance

if TYPE_CHECKING:
    from tre.extraction.results import DocumentResult
    from tre.domain.document import Document
    from tre.difficulty.pair.embedding_model import CombinedDifficultyModel, EntityEmbedder


class DifficultyStrategy:
    """
    Per-document pair difficulty scorer for batch ordering in TlinkClosure.

    Computes difficulty scores in the TlinkClosure's index space: Dict[(i, j), float].
    Scores range from 0.0 (easy) to 1.0 (hard). Both (i, j) and (j, i) are populated
    for each unique pair.

    Args:
        mode: Scoring mode — "oracle", "model", or "precomputed".
        doc_result: (oracle mode) DocumentResult with predicted_tlinks and gold_tlinks.
        model: (model mode) Trained CombinedDifficultyModel.
        embedder: (model mode) EntityEmbedder for entity embeddings.
        features: (model mode) List of selected feature names.
        document: (model mode) Document object for embedding context.
        scores: (precomputed mode) Dict mapping (Entity, Entity) tuples to difficulty scores.
        default_score: Fallback score for pairs not found in precomputed/oracle data.
    """

    def __init__(
        self,
        mode: Literal["oracle", "model", "precomputed"],
        # Oracle mode
        doc_result: "DocumentResult" = None,
        # Model mode
        model: "CombinedDifficultyModel" = None,
        embedder: "EntityEmbedder" = None,
        features: List[str] = None,
        document: "Document" = None,
        # Precomputed mode
        scores: Dict = None,
        # Shared
        default_score: float = 0.5,
    ):
        self.mode = mode
        self.doc_result = doc_result
        self.model = model
        self.embedder = embedder
        self.features = features
        self.document = document
        self.scores = scores
        self.default_score = default_score

    def compute_scores(self, tlinks_closure) -> Dict[Tuple[int, int], float]:
        """
        Compute difficulty scores for all unlabeled pairs in the closure.

        Args:
            tlinks_closure: TlinkClosure instance with entity index mappings.

        Returns:
            Dict mapping (i, j) index pairs to difficulty scores.
            Contains both (i, j) and (j, i) for each unique pair.
        """
        if self.mode == "oracle":
            return self._compute_oracle(tlinks_closure)
        elif self.mode == "model":
            return self._compute_model(tlinks_closure)
        elif self.mode == "precomputed":
            return self._compute_precomputed(tlinks_closure)
        else:
            raise ValueError(f"Unknown difficulty mode: {self.mode}")

    def _compute_oracle(self, tlinks_closure) -> Dict[Tuple[int, int], float]:
        """
        Derive difficulty from prediction correctness and calibrated confidence.

        For each predicted TLink in the DocumentResult:
        - Correct prediction: difficulty = 1.0 - calibrated_confidence_score
        - Incorrect prediction: difficulty = 1.0
        - None calibrated confidence: difficulty = default_score

        Uses the same entity normalization as get_aligned_lists() to match
        predicted TLinks against gold TLinks.
        """
        if self.doc_result is None:
            raise ValueError("doc_result must be provided for oracle mode")

        # Build gold lookup: (Event/Timex, Event/Timex) -> relation
        gold_lookup = {}
        for tlink in self.doc_result.gold_tlinks:
            src = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
            tgt = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
            if tlink.relation.is_single_relation():
                gold_lookup[(src, tgt)] = tlink.relation

        # Compute oracle scores from predicted TLinks
        entity_scores = {}  # (Event/Timex, Event/Timex) -> difficulty
        for tlink in self.doc_result.predicted_tlinks:
            src = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
            tgt = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target

            gold_rel = gold_lookup.get((src, tgt))
            is_correct = gold_rel is not None and gold_rel == tlink.relation

            if is_correct:
                cal_conf = tlink.calibrated_confidence_score
                difficulty = (1.0 - cal_conf) if cal_conf is not None else self.default_score
            else:
                difficulty = 1.0

            entity_scores[(src, tgt)] = difficulty

        # Translate to index-based scores
        return self._entity_scores_to_index(entity_scores, tlinks_closure)

    def _compute_model(self, tlinks_closure) -> Dict[Tuple[int, int], float]:
        """
        Use trained CombinedDifficultyModel to predict difficulty scores.

        Delegates to precompute_difficulty_scores() which handles entity embedding,
        feature extraction, batched model inference, and index-based score generation.
        """
        if self.model is None or self.embedder is None or self.features is None:
            raise ValueError("model, embedder, and features must be provided for model mode")
        if self.document is None:
            raise ValueError("document must be provided for model mode")

        from tre.difficulty.pair.precompute import precompute_difficulty_scores
        return precompute_difficulty_scores(
            tlinks_closure, self.document,
            self.model, self.embedder, self.features,
        )

    def _compute_precomputed(self, tlinks_closure) -> Dict[Tuple[int, int], float]:
        """
        Translate pre-loaded entity-keyed scores to index-based scores.

        Accepts scores keyed by (Entity, Entity) object tuples.
        """
        if self.scores is None:
            raise ValueError("scores must be provided for precomputed mode")

        return self._entity_scores_to_index(self.scores, tlinks_closure)

    def _entity_scores_to_index(
        self,
        entity_scores: Dict,
        tlinks_closure,
    ) -> Dict[Tuple[int, int], float]:
        """
        Convert entity-object-keyed scores to index-based scores.

        Iterates all unlabeled pairs in the closure, looks up each pair's
        score in entity_scores, and assigns the default_score if not found.

        Args:
            entity_scores: Dict mapping (Entity, Entity) to difficulty score.
            tlinks_closure: TlinkClosure with entity_to_idx and unlabeled_pairs.

        Returns:
            Dict mapping (i, j) index pairs to difficulty scores (bidirectional).
        """
        index_scores = {}

        # Deduplicate unlabeled pairs to canonical form
        canonical_seen = set()
        for (i, j) in tlinks_closure.unlabeled_pairs:
            canonical = (min(i, j), max(i, j))
            if canonical in canonical_seen:
                continue
            canonical_seen.add(canonical)

            entity_a = tlinks_closure.idx_to_entity[i]
            entity_b = tlinks_closure.idx_to_entity[j]

            # Look up score — try both orderings
            score = entity_scores.get((entity_a, entity_b))
            if score is None:
                score = entity_scores.get((entity_b, entity_a))
            if score is None:
                score = self.default_score

            index_scores[(i, j)] = score
            index_scores[(j, i)] = score

        return index_scores
