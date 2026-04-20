import pickle
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import dspy
import random
from tre.domain.entities import EventInstance, TLink
from tre.domain.document import Document
from tre.domain.temporal_relations import Relations
from collections import defaultdict


def align_tlinks_across_documents(
    docs: Dict[str, Document],
) -> Dict[tuple, Dict[str, TLink]]:
    """
    Given the same document from multiple datasets, align TLinks by entity identity.

    Different datasets assign different IDs, offsets, and surrounding text to the
    same entities (due to different source files and parsers). This function uses
    (normalized_text, rank) as a dataset-agnostic canonical entity key, where rank
    is the 0-based position among all entities sharing the same normalized text,
    sorted by character offset within the document.

    This approach is valid because all 4 datasets derive their entity annotations
    from the same underlying TimeBank 1.2 source: each dataset's entity set is a
    subset of the others (verified empirically), so rank ordering is consistent.

    Args:
        docs: {"dataset_name": Document} — same article from different datasets

    Returns:
        Dict mapping canonical_pair_key -> {"dataset_name": TLink}
        canonical_pair_key = ((src_norm_text, src_rank), (tgt_norm_text, tgt_rank))
        Only datasets that annotated a given pair appear in the inner dict.
    """

    def _norm(text: Optional[str]) -> str:
        return " ".join(text.split()) if text else ""

    def _build_entity_rank_map(doc: Document) -> Dict:
        """Map each entity object -> (norm_text, rank) sorted by offset."""
        # Sort entities by offset; entities without offsets go last
        sorted_entities = sorted(
            doc.entities,
            key=lambda e: e.offsets[0] if e.offsets else float("inf"),
        )
        counts: Dict[str, int] = defaultdict(int)
        rank_map = {}
        for entity in sorted_entities:
            nt = _norm(entity.text)
            rank_map[id(entity)] = (nt, counts[nt])
            counts[nt] += 1
        return rank_map

    mapping: Dict[tuple, Dict[str, TLink]] = defaultdict(dict)

    for dataset_name, doc in docs.items():
        rank_map = _build_entity_rank_map(doc)

        for tlink in doc.tlinks:
            src = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
            tgt = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target

            src_key = rank_map.get(id(src))
            tgt_key = rank_map.get(id(tgt))

            if src_key is None or tgt_key is None:
                continue

            pair_key = (src_key, tgt_key)
            mapping[pair_key][dataset_name] = tlink

    return dict(mapping)


class LegacyUnpickler(pickle.Unpickler):
    """Custom unpickler that redirects old module names to tre.domain package.

    This handles pickle files created before the project restructuring,
    where classes like Document, Entity, TLink etc. were in top-level modules.
    """

    # Map old module names to new locations
    MODULE_MAPPING = {
        'Document': 'tre.domain.document',
        'entities': 'tre.domain.entities',
        'temporal_relations': 'tre.domain.temporal_relations',
        'tlink_closure': 'tre.domain.tlink_closure',
        'parser': 'tre.domain.parser',
    }

    def find_class(self, module: str, name: str):
        # Check if module needs remapping
        if module in self.MODULE_MAPPING:
            module = self.MODULE_MAPPING[module]
        return super().find_class(module, name)


def load_dataset(path: str = "data/datasets/timebankNT_start_point.pkl"):
    """Load the timebank dataset and split into train/val/test."""
    print("\n" + "="*80)
    print("Loading Dataset")
    print("="*80)

    dataset_path = Path(path)
    if not dataset_path.is_absolute():
        project_root = Path(__file__).resolve().parents[3]
        dataset_path = project_root / dataset_path

    with open(dataset_path, "rb") as f:
        timebank_docs = LegacyUnpickler(f).load()
    
    print(f"Total documents: {len(timebank_docs)}")
    # timebank_docs_dict = {doc.name: doc for doc in timebank_docs}
    
   
    return timebank_docs

def split_dataset(
    docs,
    val_size: int = 10,
    seed: int = 42,
    max_tlinks: int = 50000,
    excluded_names: List[str] = None,
    small_threshold: int = 1500,
) -> Dict[str, List]:
    """
    Split documents into val / big_test / small_test sets.

    - Excludes docs with >max_tlinks or whose name is in excluded_names
    - Not-small docs (>small_threshold TLinks): randomly pick val_size -> val, rest -> big_test
    - Small docs (<=small_threshold): all -> small_test

    Args:
        docs: dict (name->doc) or list of Document objects
        val_size: number of not-small docs to put in val set
        seed: random seed for reproducible splits
        max_tlinks: docs exceeding this are excluded
        excluded_names: list of doc names to always exclude
        small_threshold: TLink count boundary between small and not-small

    Returns:
        dict with keys "val", "big_test", "small_test", "excluded" (each a list of Documents)
    """
    if excluded_names is None:
        excluded_names = ["ed980111.1130.0089"]

    doc_list = list(docs.values()) if isinstance(docs, dict) else list(docs)

    excluded = []
    small = []
    not_small = []

    for doc in doc_list:
        if doc.name in excluded_names or len(doc.tlinks) > max_tlinks:
            excluded.append(doc)
        elif len(doc.tlinks) <= small_threshold:
            small.append(doc)
        else:
            not_small.append(doc)

    # Sort not-small by name for deterministic ordering before shuffle
    not_small.sort(key=lambda d: d.name)
    rng = random.Random(seed)
    rng.shuffle(not_small)

    if val_size > len(not_small):
        print(f"Warning: val_size={val_size} exceeds not-small pool ({len(not_small)}), using all")
        val_size = len(not_small)

    val = not_small[:val_size]
    big_test = not_small[val_size:]

    print(f"Dataset split (seed={seed}, small_threshold={small_threshold}, max_tlinks={max_tlinks}):")
    print(f"  Val set:        {len(val)} docs ({sum(len(d.tlinks) for d in val)} TLinks)")
    print(f"  Big test set:   {len(big_test)} docs ({sum(len(d.tlinks) for d in big_test)} TLinks)")
    print(f"  Small test set: {len(small)} docs ({sum(len(d.tlinks) for d in small)} TLinks)")
    print(f"  Excluded:       {len(excluded)} docs")
    print(f"  Total:          {len(val) + len(big_test) + len(small) + len(excluded)} docs")

    return {
        "val": val,
        "big_test": big_test,
        "small_test": small,
        "excluded": excluded,
    }


def create_batch_examples(documents: Dict, batch_size: int = 20, max_batches_per_doc: int = float('inf'), only_known_pairs: bool = False) -> Dict[str, List[dspy.Example]]:
    """
    Create batch-level training examples from documents.

    Each example contains a batch of entity pairs with their marked text and gold relations.

    Args:
        documents: Dictionary of document_name -> Document objects
        batch_size: Number of entity pairs per batch
        max_batches_per_doc: Maximum number of batches to create per document
        only_known_pairs: If True, skip pairs whose gold relation is UNKNOWN/UNKNOWN_START_POINT.
            Useful for datasets like MATRES where ~95% of pairs are unlabeled.
            Filtering happens before batching so batch_size applies to known pairs.

    Returns:
        Dictionary of document_name -> List of dspy.Example objects for training
    """
    print(f"Creating batch examples with batch_size={batch_size}, max_batches_per_doc={max_batches_per_doc}, only_known_pairs={only_known_pairs}")
    
    # Load guidelines (resolve relative to project root, not CWD)
    from pathlib import Path
    project_root = Path(__file__).resolve().parents[3]
    guidelines_path = project_root / "data" / "guidelines" / "tlinks_guidelines.txt"
    try:
        with open(guidelines_path, "r") as f:
            guidelines = f.read()
    except FileNotFoundError:
        print(f"Warning: {guidelines_path} not found, using default guidelines")
        guidelines = "Classify temporal relations between events and time expressions."
    
    batch_examples = defaultdict(list)
    
    for doc_name, doc in documents.items():
        try:
            # Get document data
            full_example = doc.to_dspy_format(task="tlink", guidelines=guidelines)
            marked_text = full_example.marked_text
            all_pairs = full_example.entities_pairs
            tlink_closure = full_example.tlink_closure
            
            if not all_pairs or not tlink_closure:
                print(f"Warning: Document {doc_name} has no entity pairs or tlinks, skipping")
                continue
            
            # Create gold tlinks lookup
            gold_tlinks_dict = {}
            for tlink in tlink_closure:
                # Handle EventInstance vs Event
                source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
                target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
                gold_tlinks_dict[(source, target)] = tlink.relation
            
            # Filter pairs before batching so batch_size applies to the kept set.
            unknown_relations = {Relations.UNKNOWN, Relations.UNKNOWN_START_POINT}
            if only_known_pairs:
                filtered_pairs = [
                    pair for pair in all_pairs
                    if pair in gold_tlinks_dict and gold_tlinks_dict[pair] not in unknown_relations
                ]
            else:
                filtered_pairs = [pair for pair in all_pairs if pair in gold_tlinks_dict]

            if not filtered_pairs:
                continue

            # Create multiple batches from this document
            random.seed(42)  # For reproducible batches
            shuffled_pairs = list(filtered_pairs)
            random.shuffle(shuffled_pairs)
            
            batches_created = 0
            for i in range(0, len(shuffled_pairs), batch_size):

                if batches_created >= max_batches_per_doc:
                    break
                    
                batch_pairs = shuffled_pairs[i:i + batch_size]
                
                # Get gold relations for this batch
                batch_gold_tlinks = []
                valid_batch_pairs = []
                
                for pair in batch_pairs:
                    gold_relation = gold_tlinks_dict[pair]
                    gold_tlink = TLink(pair[0], pair[1], gold_relation)
                    batch_gold_tlinks.append(gold_tlink)
                    valid_batch_pairs.append(pair)
                
                if not valid_batch_pairs:
                    continue
                
                # Create batch example
                batch_example = dspy.Example({
                    "marked_text": marked_text,
                    "entity_pairs": valid_batch_pairs,
                    "guidelines": guidelines,
                    "gold_tlinks": batch_gold_tlinks,
                    "doc_name": doc_name,
                    "batch_id": f"{doc_name}_batch_{batches_created + 1}"
                }).with_inputs("marked_text", "entity_pairs", "guidelines")
                
                batch_examples[doc_name].append(batch_example)
                batches_created += 1
                
        except Exception as e:
            print(f"Warning: Failed to process document {doc_name}: {e}")
            continue
    num_examples = sum(len(batch_examples) for batch_examples in batch_examples.values())
    print(f"Created {num_examples} batch examples from {len(documents)} documents")
    return batch_examples


def split_batch_examples(batch_examples: List[dspy.Example], train_ratio: float = 0.8) -> Tuple[List[dspy.Example], List[dspy.Example]]:
    """
    Split batch examples into training and validation sets.
    
    Args:
        batch_examples: List of batch examples
        train_ratio: Ratio of examples to use for training
    
    Returns:
        Tuple of (train_examples, val_examples)
    """
    random.seed(42)  # For reproducible splits
    shuffled_examples = list(batch_examples)
    random.shuffle(shuffled_examples)
    
    split_idx = int(len(shuffled_examples) * train_ratio)
    train_examples = shuffled_examples[:split_idx]
    val_examples = shuffled_examples[split_idx:]
    
    print(f"Split {len(batch_examples)}  {len(train_examples)} train, {len(val_examples)} val")
    return train_examples, val_examples

