from typing import List, Tuple, Dict
import hashlib
from Document import Document, Entity, TLink
import numpy as np
from typing import List, Dict, Tuple
from entities import TLink, EventInstance
from temporal_relations import Relations, all_relations
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import pickle

ALL_RELATIONS = sorted(all_relations() + [Relations.UNKNOWN])

def compute_confusion_matrix(predicted_tlinks: List[TLink], gold_tlinks: List[TLink]) -> Dict[Tuple[str, str], int]:
    """
    Compute confusion matrix for temporal link predictions.
    
    Args:
        predicted_tlinks: List of predicted TLink objects
        gold_tlinks: List of gold standard TLink objects
    
    Returns:
        Dictionary mapping (gold_relation_name, predicted_relation_name) -> count
    """
    # Build gold and predicted pairs dictionaries
    gold_pairs = {}
    for tlink in gold_tlinks:
        # Handle EventInstance vs Event
        source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
        target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
        relation = tlink.relation if tlink.relation.is_single_relation() else Relations.UNKNOWN
        gold_pairs[(source, target)] = relation
    
    predicted_pairs = {}
    for tlink in predicted_tlinks:
        source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
        target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
        relation = tlink.relation if tlink.relation.is_single_relation() else Relations.UNKNOWN
        predicted_pairs[(source, target)] = relation
    
    all_pairs = set(gold_pairs.keys()) | set(predicted_pairs.keys())

    confusion_matrix = {g_rel: {p_rel: 0 for p_rel in ALL_RELATIONS} for g_rel in ALL_RELATIONS}
    for pair in all_pairs:
        if pair not in gold_pairs:
            print(f"Pair {pair} not in gold pairs")
            continue
        if pair not in predicted_pairs:
            print(f"Pair {pair} not in predicted pairs")
            continue
        gold_relation = gold_pairs[pair]
        pred_relation = predicted_pairs[pair]
        confusion_matrix[gold_relation][pred_relation] += 1
    
    return confusion_matrix

    
def format_confusion_matrix_for_feedback(confusion_matrix: Dict) -> str:
    """
    Format confusion matrix as text for GEPA feedback.
    
    Args:
        confusion_matrix: Nested dictionary mapping gold_relation -> pred_relation -> count
    
    Returns:
        Formatted string representation of confusion matrix
    """
    if not confusion_matrix:
        return "No confusion matrix data available."
    
    # Get all relations (keys of the outer dict)
    relations = sorted(list(confusion_matrix.keys()), key=lambda x: x.name)
    
    # Format as text table
    output = ["\nCONFUSION MATRIX (rows=gold, cols=predicted):"]
    
    # Header row
    header = " "*14 + "".join([f"{rel.name:<14}" for rel in relations])
    output.append(header)
    output.append("-" * len(header))
    
    # Data rows
    for gold_rel in relations:
        row = f"{gold_rel.name:<12} |"
        for pred_rel in relations:
            count = confusion_matrix[gold_rel].get(pred_rel, 0)
            row += f"{count:<14} "
        output.append(row)
    
    return "\n".join(output)

def plot_confusion_matrix(confusion_matrix: Dict, 
                         save_path: str = None,
                         title: str = "Confusion Matrix") -> None:
    """
    Create and save a heatmap visualization of the confusion matrix.
    
    Args:
        confusion_matrix: Nested dictionary mapping gold_relation -> pred_relation -> count
        save_path: Path where to save the plot
        title: Title for the plot
    """
    if not confusion_matrix:
        print(f"Warning: Empty confusion matrix, skipping plot {save_path}")
        return
    
    # Get all relations (keys of the outer dict)
    relations = sorted(list(confusion_matrix.keys()), key=lambda x: x.name)
    relation_names = [rel.name for rel in relations]
    
    # Build matrix as 2D array
    matrix = np.zeros((len(relations), len(relations)), dtype=int)
    
    for i, gold_rel in enumerate(relations):
        for j, pred_rel in enumerate(relations):
            matrix[i, j] = confusion_matrix[gold_rel].get(pred_rel, 0)
    
    # Create heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=relation_names, yticklabels=relation_names,
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted Relation', fontsize=12)
    plt.ylabel('Gold Relation', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save plot
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    # plt.close()
    
    if save_path:
        print(f"Saved confusion matrix plot to {save_path}")
    else:
        print("Confusion matrix plot not saved")


def get_n_common_mistakes(matrix: Dict[str, Dict[str, int]], n: int = 3, format_for_feedback: bool = False) -> List[str]:
    """Finds the top N most common mistakes from a confusion matrix."""
    mistakes = []
    for gold_label in ALL_RELATIONS:
        for pred_label in ALL_RELATIONS:
            if gold_label != pred_label:
                count = matrix[gold_label][pred_label]
                if count > 0:
                    mistakes.append((count, gold_label, pred_label))
    
    # Sort by count descending
    mistakes.sort(key=lambda x: x[0], reverse=True)
    
    # Format for feedback
    if format_for_feedback:
        formatted_mistakes = [
            f"**{count} times:** Gold was \"{gold.name}\" but Predicted as \"{pred.name}\""
            for count, gold, pred in mistakes[:n]
        ]
        return formatted_mistakes
    else:
        return mistakes[:n]



def compute_metrics_from_matrix(confusion_matrix: Dict[Tuple[str, str], int]) -> Dict[str, float]:
    """
    Calculates Accuracy, Precision, Recall, and F1 (micro, macro, per-class)
    from a confusion matrix dictionary.

    Args:
        confusion_matrix: Nested dictionary mapping gold_relation -> pred_relation -> count

    Returns:
        A dictionary of computed metrics.
    """
    
    # Helper for safe division
    def _safe_divide(numerator, denominator):
        return numerator / denominator if denominator > 0 else 0.0

    results = {}
    per_relation_metrics = {}
    macro_p_total = 0.0
    macro_r_total = 0.0
    macro_f1_total = 0.0

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for relation in ALL_RELATIONS:
        tp = confusion_matrix[relation][relation]
        fp = sum(confusion_matrix[r][relation] for r in ALL_RELATIONS if r != relation)
        fn = sum(confusion_matrix[relation][r] for r in ALL_RELATIONS if r != relation)

        
        p = _safe_divide(tp, tp + fp)
        r = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2 * p * r, p + r)
        per_relation_metrics[relation] = {
            'precision': p,
            'recall': r,
            'f1': f1
        }
        macro_p_total += p
        macro_r_total += r
        macro_f1_total += f1
        total_tp += tp
        total_fp += fp
        total_fn += fn
    
    results['per_relation'] = per_relation_metrics
    results['macro_precision'] = _safe_divide(macro_p_total, len(ALL_RELATIONS))
    results['macro_recall'] = _safe_divide(macro_r_total, len(ALL_RELATIONS))
    results['macro_f1'] = _safe_divide(macro_f1_total, len(ALL_RELATIONS))

    results['micro_precision'] = _safe_divide(total_tp, total_tp + total_fp)
    results['micro_recall'] = _safe_divide(total_tp, total_tp + total_fn)
    results['micro_f1'] = _safe_divide(2 * results['micro_precision'] * results['micro_recall'], 
                                        results['micro_precision'] + results['micro_recall'])

    total_samples = 0
    for relation in ALL_RELATIONS:
        total_samples += sum(confusion_matrix[relation].values())
    results['accuracy'] = _safe_divide(total_tp, total_samples)
    return results


def aggregate_confusion_matrices(doc_results: list['DocumentResult']) -> Dict:
    """Aggregate confusion matrices across all documents."""
    
    aggregated = {g_rel: {p_rel: 0 for p_rel in ALL_RELATIONS} for g_rel in ALL_RELATIONS}
    
    for result in doc_results:
        cm = result.confusion_matrix
        for gold_rel, pred_dict in cm.items():
            for pred_rel, count in pred_dict.items():
                aggregated[gold_rel][pred_rel] += count

    return aggregated

class DocumentResult:
    def __init__(self, doc: Document, model: str, batch_size: int, optimized_path: str = None, save_dir_path: str = None):
        self.id: str = f"{model}_bs{batch_size}_{'opt' if optimized_path else 'unopt'}_{doc.name}"
        self.model: str = model
        self.batch_size: int = batch_size
        self.optimized_path: str = optimized_path
        self.save_dir_path: str = save_dir_path
        self.doc_name: str = doc.name
        self.text_content: str = doc.text
        self.marked_text: str = doc.marked_text
        self.all_entities: List[Entity] = doc.tlink_closure.entities
        self.all_pairs: List[Tuple[Entity, Entity]] = [(e1, e2) for e1 in self.all_entities for e2 in self.all_entities if e1 != e2]
        self.gold_tlinks: List[TLink] = doc.tlink_closure.get_tlinks(relation_mode="all")
        self.predicted_tlinks: List[TLink] = list()
        self.running_time: float = 0.0
        self.confusion_matrix: Dict[str, Dict[str, int]] = dict() 
        self.accuracy: float = 0.0 
        self.f1_macro: float = 0.0 
        self.f1_micro: float = 0.0 
        self.precision_macro: float = 0.0 
        self.recall_macro: float = 0.0 
        self.per_relation_metrics: Dict[str, Dict[str, float]] = dict() 
        self.num_iterations: int = 0
        self.num_contradictions: int = 0
        self.direct_predictions: List[TLink] = list()
        self.inferred_tlinks: List[TLink] = list()
        self.corrected_tlinks: List[TLink] = list()
        self.predictions_responses: Dict[Tuple[Entity, Entity], str] = dict()


    def set_predicted_tlinks(self, predicted_tlinks: List[TLink]):
        self.predicted_tlinks = predicted_tlinks
    def set_running_time(self, running_time: float):
        self.running_time = running_time
    def set_num_iterations(self, num_iterations: int):
        self.num_iterations = num_iterations
    def set_num_contradictions(self, num_contradictions: int):
        self.num_contradictions = num_contradictions
    def set_predictions_responses(self, predictions_responses: Dict[Tuple[Entity, Entity], str]):
        self.predictions_responses = predictions_responses
    def set_direct_predictions(self, direct_predictions: List[TLink]):
        self.direct_predictions = direct_predictions
    def set_corrected_tlinks(self, corrected_tlinks: List[TLink]):
        self.corrected_tlinks = corrected_tlinks

    
    def _compute_confusion_matrix(self):
        self.confusion_matrix = compute_confusion_matrix(self.predicted_tlinks, self.gold_tlinks)

    def _compute_metrics(self):
        metrics = compute_metrics_from_matrix(self.confusion_matrix)
        self.accuracy = metrics['accuracy']
        self.f1_macro = metrics['macro_f1']
        self.f1_micro = metrics['micro_f1']
        self.precision_macro = metrics['macro_precision']
        self.recall_macro = metrics['macro_recall']
        self.per_relation_metrics = metrics['per_relation']

    def _compute_inferred_tlinks(self):
        self.inferred_tlinks = list(set(self.predicted_tlinks) - set(self.direct_predictions))

    def compute_all(self):
        self._compute_confusion_matrix()
        self._compute_metrics()
        self._compute_inferred_tlinks()

    def save_result_object(self):
        if self.save_dir_path is None:
            raise ValueError("save_dir_path is not set")
        save_path = os.path.join(self.save_dir_path, f"{self.id}.pkl")
        with open(save_path, 'wb') as f:
            pickle.dump(self, f)
    
    def to_json(self, save: bool = True) -> Dict:
        # Helper to find relation
        def find_relation(e1, e2, tlinks):
            for tlink in tlinks:
                if tlink.source == e1 and tlink.target == e2:
                    return tlink.relation.name
            return "NONE"
            
        # Helper to find groups
        def find_groups(e1, e2):
            groups = []
            if any(tl.source == e1 and tl.target == e2 for tl in self.direct_predictions):
                groups.append("direct_predictions")
            if any(tl.source == e1 and tl.target == e2 for tl in self.inferred_tlinks):
                groups.append("inferred_tlinks")
            if any(tl.source == e1 and tl.target == e2 for tl in self.corrected_tlinks):
                groups.append("corrected_tlinks")
            return groups

        # Construct unified pairs list
        pairs_data = []
        for i, (e1, e2) in enumerate(self.all_pairs):
            gold_rel = find_relation(e1, e2, self.gold_tlinks)
            pred_rel = find_relation(e1, e2, self.predicted_tlinks)
            
            if gold_rel == "NONE":
                continue

            pairs_data.append({
                "id": f"pair_{e1.id}_{e2.id}",
                "entity1": {
                    "id": e1.id,
                    "text": e1.format_str(),
                    "start": e1.offsets[0] if e1.offsets else -1,
                    "end": e1.offsets[1] if e1.offsets else -1
                },
                "entity2": {
                    "id": e2.id,
                    "text": e2.format_str(),
                    "start": e2.offsets[0] if e2.offsets else -1,
                    "end": e2.offsets[1] if e2.offsets else -1
                },
                "goldRelation": gold_rel,
                "predRelation": pred_rel,
                "sourceGroups": find_groups(e1, e2)
            })

        # Confusion Matrix as 2D array
        relation_names = [r.name for r in ALL_RELATIONS]
        matrix_2d = [[self.confusion_matrix.get(g, {}).get(p, 0) for p in ALL_RELATIONS] for g in ALL_RELATIONS]

        # Metrics
        per_class = {}
        for rel, m in self.per_relation_metrics.items():
             # Find support
             support = 0
             if rel and rel in self.confusion_matrix:
                 support = sum(self.confusion_matrix[rel].values())
             
             per_class[rel.name] = {
                 "p": m['precision'],
                 "r": m['recall'],
                 "f1": m['f1'],
                 "support": support
             }

        metrics = {
            "accuracy": self.accuracy,
            "f1Micro": self.f1_micro,
            "f1Macro": self.f1_macro,
            "precisionMacro": self.precision_macro,
            "recallMacro": self.recall_macro,
            "perClassMetrics": per_class
        }
        
        # Run Data
        run_data = {
            "contradiction_counter": self.num_contradictions,
            "number_of_iterations": self.num_iterations,
            "predictions_responses": {f"({k[0]} -- {k[1]})": v for k, v in self.predictions_responses.items()},
        }

        json_data = {
            "id": self.id,
            "name": self.doc_name,
            "text_content": self.text_content,
            "marked_text": self.marked_text,
            "metrics": metrics,
            "confusionMatrix": matrix_2d,
            "relationLabels": relation_names,
            "pairs": pairs_data,
            "run_data": run_data,
            "metadata": {
                "model": self.model,
                "batchSize": self.batch_size,
                "optimizedPath": self.optimized_path,
                "runningTime": self.running_time
            }
        }

        if save:
            if self.save_dir_path is None:
                raise ValueError("save_dir_path is not set")
            # Ensure directory exists
            os.makedirs(self.save_dir_path, exist_ok=True)
            save_path = os.path.join(self.save_dir_path, f"{self.id}.json")
            with open(save_path, 'w') as f:
                json.dump(json_data, f, indent=2)
        return json_data
           


class ExperimentResults:
    def __init__(self, model: str, batch_size: int, optimized_path: str, save_dir_path: str, docs: List[Document]):
        docs_hash: str = hashlib.sha256(str(docs).encode()).hexdigest()
        self.id: str = f"{model}_bs{batch_size}_{'opt' if optimized_path else 'unopt'}_{docs_hash}"
        self.model: str = model
        self.batch_size: int = batch_size
        self.optimized_path: str = optimized_path
        self.save_dir_path: str = save_dir_path
        self.docs: List[Document] = docs
        self.running_time: float = 0.0
        self.doc_results: Dict[str, DocumentResult] = dict()
        self.confusion_matrix: Dict[str, Dict[str, int]] = dict()
        self.accuracy = 0.0
        self.f1_macro = 0.0
        self.f1_micro = 0.0
        self.precision_macro = 0.0
        self.recall_macro = 0.0
        self.per_relation_metrics = dict()
        self.iterations_per_100_tlinks = 0.0

    def add_doc_result(self, doc_result: DocumentResult):
        self.doc_results[doc_result.doc_name] = doc_result

    def _compute_running_time(self):
        self.running_time = sum(doc_result.running_time for doc_result in self.doc_results.values())
    def _compute_confusion_matrix(self):
        self.confusion_matrix = aggregate_confusion_matrices(list(self.doc_results.values()))

    def _compute_metrics(self):
        metrics = compute_metrics_from_matrix(self.confusion_matrix)
        self.accuracy = metrics['accuracy']
        self.f1_macro = metrics['macro_f1']
        self.f1_micro = metrics['micro_f1']
        self.precision_macro = metrics['macro_precision']
        self.recall_macro = metrics['macro_recall']
        self.per_relation_metrics = metrics['per_relation']

    def _compute_iterations_per_100_tlinks(self):
        self.iterations_per_100_tlinks = (sum(doc_result.num_iterations for doc_result in self.doc_results.values()) / sum(len(doc_result.predicted_tlinks) for doc_result in self.doc_results.values())) * 100

    def compute_all(self):
        self._compute_running_time()
        self._compute_confusion_matrix()
        self._compute_metrics()
        self._compute_iterations_per_100_tlinks()

    def save_result_object(self):
        if self.save_dir_path is None:
            raise ValueError("save_dir_path is not set")
        save_path = os.path.join(self.save_dir_path, f"{self.id}.pkl")
        with open(save_path, 'wb') as f:
            pickle.dump(self, f)
    def to_json(self, save: bool = True) -> Dict:
        # Aggregate global metrics
        relation_names = [r.name for r in ALL_RELATIONS]
        matrix_2d = [[self.confusion_matrix.get(g, {}).get(p, 0) for p in ALL_RELATIONS] for g in ALL_RELATIONS]
        
        per_class = {}
        for rel, m in self.per_relation_metrics.items():
             # Find support
             support = 0
             if rel and rel in self.confusion_matrix:
                 support = sum(self.confusion_matrix[rel].values())
             
             per_class[rel.name] = {
                 "p": m['precision'],
                 "r": m['recall'],
                 "f1": m['f1'],
                 "support": support
             }

        json_data = {
            "id": self.id,
            "modelName": self.model,
            "batchSize": self.batch_size,
            "isOptimized": bool(self.optimized_path),
            "globalMetrics": {
                "accuracy": self.accuracy,
                "f1Micro": self.f1_micro,
                "f1Macro": self.f1_macro,
                "totalDocs": len(self.doc_results),
                "totalTime": self.running_time,
                "confusionMatrix": matrix_2d,
                "relationLabels": relation_names,
                "perClassMetrics": per_class
            },
            "documents": [res.to_json(save=False) for res in self.doc_results.values()]
        }

        if save:
            if self.save_dir_path is None:
                raise ValueError("save_dir_path is not set")
            os.makedirs(self.save_dir_path, exist_ok=True)
            save_path = os.path.join(self.save_dir_path, f"{self.id}.json")
            with open(save_path, 'w') as f:
                json.dump(json_data, f, indent=2)
        
        return json_data



    
# def aggregate_confusion_matrices(doc_results: Dict) -> Dict:
#     """Aggregate confusion matrices across all documents."""
    
#     aggregated = {g_rel: {p_rel: 0 for p_rel in ALL_RELATIONS} for g_rel in ALL_RELATIONS}
    
#     for doc_name, result in doc_results.items():
#         if 'error' in result or 'confusion_matrix' not in result:
#             continue
        
#         cm = result['confusion_matrix']
#         for gold_rel, pred_dict in cm.items():
#             for pred_rel, count in pred_dict.items():
#                 aggregated[gold_rel][pred_rel] += count
    
#     return aggregated