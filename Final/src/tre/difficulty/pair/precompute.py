"""
Difficulty Precomputation for Closure-Based Extraction

Bridges the difficulty model (CombinedDifficultyModel + EntityEmbedder)
with the TlinkClosure index system. Computes difficulty scores for all
unlabeled entity pairs in a single batched forward pass, returning
index-based scores ready for get_next_batch(mode="difficulty").
"""

import numpy as np
import torch
from typing import Dict, List, Tuple

from tre.domain.document import Document
from tre.difficulty.pair.embedding_model import CombinedDifficultyModel, EntityEmbedder
from tre.difficulty.pair.feature_extraction import extract_pair_features


def precompute_difficulty_scores(
    tlinks_closure,
    document: Document,
    model: CombinedDifficultyModel,
    embedder: EntityEmbedder,
    selected_features: List[str],
) -> Dict[Tuple[int, int], float]:
    """
    Compute difficulty scores for all unlabeled entity pairs in a closure.

    Batch-embeds all entities, extracts structural features for all unique
    unlabeled pairs, runs the CombinedDifficultyModel in a single batched
    forward pass, and returns bidirectional index-based scores.

    Args:
        tlinks_closure: TlinkClosure instance with entity index mappings
            and unlabeled_pairs set.
        document: Document object for embedding context and feature extraction.
        model: Trained CombinedDifficultyModel.
        embedder: EntityEmbedder (caches embeddings internally).
        selected_features: Feature names matching the model's training config.

    Returns:
        Dict mapping (i, j) index tuples to difficulty scores (0.0=easy, 1.0=hard).
        Contains both (i, j) and (j, i) for each unique pair.
    """
    # 1. Embed all entities (cached — each entity embedded once)
    for entity in tlinks_closure.entities:
        embedder.embed_entity(entity, document)

    # 2. Deduplicate unlabeled pairs: unlabeled_pairs contains both (i,j) and (j,i),
    #    use canonical form (min, max) to process each pair only once
    canonical_seen = set()
    unique_pairs = []
    for (i, j) in tlinks_closure.unlabeled_pairs:
        canonical = (min(i, j), max(i, j))
        if canonical not in canonical_seen:
            canonical_seen.add(canonical)
            unique_pairs.append((i, j))

    if not unique_pairs:
        return {}

    # 3. Build aligned arrays: embeddings + structural features.
    #    All three lists are appended together per pair, maintaining alignment.
    #    Pairs with missing embeddings are skipped in all lists simultaneously.
    emb_a_list = []
    emb_b_list = []
    struct_list = []
    valid_pairs = []

    for (i, j) in unique_pairs:
        entity_a = tlinks_closure.idx_to_entity[i]
        entity_b = tlinks_closure.idx_to_entity[j]

        # Embeddings from cache (populated in step 1)
        ea = embedder.cache.get((document.name, entity_a.id))
        eb = embedder.cache.get((document.name, entity_b.id))
        if ea is None or eb is None:
            continue

        # Structural features (selected subset matching training)
        features = extract_pair_features(entity_a, entity_b, document)
        vector = features.to_feature_vector()
        struct_vec = [vector.get(f, 0.0) for f in selected_features]

        emb_a_list.append(ea)
        emb_b_list.append(eb)
        struct_list.append(struct_vec)
        valid_pairs.append((i, j))

    if not valid_pairs:
        return {}

    # 4. Batched model forward pass
    t_emb_a = torch.FloatTensor(np.array(emb_a_list))
    t_emb_b = torch.FloatTensor(np.array(emb_b_list))
    t_struct = torch.FloatTensor(np.array(struct_list))

    model.eval()
    with torch.no_grad():
        final_pred, _, _ = model(t_emb_a, t_emb_b, t_struct)

    # scores[k] corresponds to valid_pairs[k] because lists were built in lockstep
    scores = final_pred.cpu().numpy().flatten()

    # 5. Build bidirectional dict
    difficulty_scores: Dict[Tuple[int, int], float] = {}
    for (i, j), score in zip(valid_pairs, scores):
        s = float(score)
        difficulty_scores[(i, j)] = s
        difficulty_scores[(j, i)] = s

    print(f"Precomputed difficulty scores for {len(valid_pairs)} unique pairs")
    return difficulty_scores
