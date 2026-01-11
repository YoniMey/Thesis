import pickle
from typing import Dict, List, Tuple
import dspy
import random
from tre.domain.entities import EventInstance, TLink
from collections import defaultdict

def load_dataset(path: str = "data/TimebankNT/timebankNT_docs.pkl"):
    """Load the timebank dataset and split into train/val/test."""
    print("\n" + "="*80)
    print("Loading Dataset")
    print("="*80)
    
    with open(path, "rb") as f:
        timebank_docs = pickle.load(f)
    
    print(f"Total documents: {len(timebank_docs)}")
    # timebank_docs_dict = {doc.name: doc for doc in timebank_docs}
    
   
    return timebank_docs

def create_batch_examples(documents: Dict, batch_size: int = 20, max_batches_per_doc: int = float('inf')) -> Dict[str, List[dspy.Example]]:
    """
    Create batch-level training examples from documents.
    
    Each example contains a batch of entity pairs with their marked text and gold relations.
    
    Args:
        documents: Dictionary of document_name -> Document objects
        batch_size: Number of entity pairs per batch
        max_batches_per_doc: Maximum number of batches to create per document
    
    Returns:
        Dictionary of document_name -> List of dspy.Example objects for training
    """
    print(f"Creating batch examples with batch_size={batch_size}, max_batches_per_doc={max_batches_per_doc}")
    
    # Load guidelines
    try:
        with open("data/guidelines/tlinks_guidelines.txt", "r") as f:
            guidelines = f.read()
    except FileNotFoundError:
        print("Warning: data/guidelines/tlinks_guidelines.txt not found, using default guidelines")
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
            
            # Create multiple batches from this document
            random.seed(42)  # For reproducible batches
            shuffled_pairs = list(all_pairs)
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
                    if pair in gold_tlinks_dict:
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

