# """
# Confusion Matrix and Evaluation Utilities for Temporal Link Classification

# This module provides utilities for computing confusion matrices, F1 scores,
# and visualizations for temporal relation classification.
# """

# import numpy as np
# from typing import List, Dict, Tuple
# from collections import defaultdict
# from entities import TLink, EventInstance
# from temporal_relations import Relations, all_relations
# import matplotlib.pyplot as plt
# import seaborn as sns

# ALL_RELATIONS = sorted(all_relations() + [Relations.UNKNOWN])

# def compute_confusion_matrix(predicted_tlinks: List[TLink], gold_tlinks: List[TLink]) -> Dict[Tuple[str, str], int]:
#     """
#     Compute confusion matrix for temporal link predictions.
    
#     Args:
#         predicted_tlinks: List of predicted TLink objects
#         gold_tlinks: List of gold standard TLink objects
    
#     Returns:
#         Dictionary mapping (gold_relation_name, predicted_relation_name) -> count
#     """
#     # Build gold and predicted pairs dictionaries
#     gold_pairs = {}
#     for tlink in gold_tlinks:
#         # Handle EventInstance vs Event
#         source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
#         target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
#         relation = tlink.relation if tlink.relation.is_single_relation() else Relations.UNKNOWN
#         gold_pairs[(source, target)] = relation
    
#     predicted_pairs = {}
#     for tlink in predicted_tlinks:
#         source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
#         target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
#         relation = tlink.relation if tlink.relation.is_single_relation() else Relations.UNKNOWN
#         predicted_pairs[(source, target)] = relation
    
#     all_pairs = set(gold_pairs.keys()) | set(predicted_pairs.keys())

#     confusion_matrix = {g_rel: {p_rel: 0 for p_rel in ALL_RELATIONS} for g_rel in ALL_RELATIONS}
#     for pair in all_pairs:
#         if pair not in gold_pairs:
#             print(f"Pair {pair} not in gold pairs")
#             continue
#         if pair not in predicted_pairs:
#             print(f"Pair {pair} not in predicted pairs")
#             continue
#         gold_relation = gold_pairs[pair]
#         pred_relation = predicted_pairs[pair]
#         confusion_matrix[gold_relation][pred_relation] += 1
    
#     return confusion_matrix

    
# def format_confusion_matrix_for_feedback(confusion_matrix: Dict) -> str:
#     """
#     Format confusion matrix as text for GEPA feedback.
    
#     Args:
#         confusion_matrix: Nested dictionary mapping gold_relation -> pred_relation -> count
    
#     Returns:
#         Formatted string representation of confusion matrix
#     """
#     if not confusion_matrix:
#         return "No confusion matrix data available."
    
#     # Get all relations (keys of the outer dict)
#     relations = sorted(list(confusion_matrix.keys()), key=lambda x: x.name)
    
#     # Format as text table
#     output = ["\nCONFUSION MATRIX (rows=gold, cols=predicted):"]
    
#     # Header row
#     header = " "*14 + "".join([f"{rel.name:<14}" for rel in relations])
#     output.append(header)
#     output.append("-" * len(header))
    
#     # Data rows
#     for gold_rel in relations:
#         row = f"{gold_rel.name:<12} |"
#         for pred_rel in relations:
#             count = confusion_matrix[gold_rel].get(pred_rel, 0)
#             row += f"{count:<14} "
#         output.append(row)
    
#     return "\n".join(output)

# def plot_confusion_matrix(confusion_matrix: Dict, 
#                          save_path: str = None,
#                          title: str = "Confusion Matrix") -> None:
#     """
#     Create and save a heatmap visualization of the confusion matrix.
    
#     Args:
#         confusion_matrix: Nested dictionary mapping gold_relation -> pred_relation -> count
#         save_path: Path where to save the plot
#         title: Title for the plot
#     """
#     if not confusion_matrix:
#         print(f"Warning: Empty confusion matrix, skipping plot {save_path}")
#         return
    
#     # Get all relations (keys of the outer dict)
#     relations = sorted(list(confusion_matrix.keys()), key=lambda x: x.name)
#     relation_names = [rel.name for rel in relations]
    
#     # Build matrix as 2D array
#     matrix = np.zeros((len(relations), len(relations)), dtype=int)
    
#     for i, gold_rel in enumerate(relations):
#         for j, pred_rel in enumerate(relations):
#             matrix[i, j] = confusion_matrix[gold_rel].get(pred_rel, 0)
    
#     # Create heatmap
#     plt.figure(figsize=(10, 8))
#     sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues',
#                 xticklabels=relation_names, yticklabels=relation_names,
#                 cbar_kws={'label': 'Count'})
#     plt.xlabel('Predicted Relation', fontsize=12)
#     plt.ylabel('Gold Relation', fontsize=12)
#     plt.title(title, fontsize=14, fontweight='bold')
#     plt.tight_layout()
    
#     # Save plot
#     if save_path:
#         plt.savefig(save_path, dpi=150, bbox_inches='tight')
#     # plt.close()
    
#     if save_path:
#         print(f"Saved confusion matrix plot to {save_path}")
#     else:
#         print("Confusion matrix plot not saved")


# def get_n_common_mistakes(matrix: Dict[str, Dict[str, int]], n: int = 3, format_for_feedback: bool = False) -> List[str]:
#     """Finds the top N most common mistakes from a confusion matrix."""
#     mistakes = []
#     for gold_label in ALL_RELATIONS:
#         for pred_label in ALL_RELATIONS:
#             if gold_label != pred_label:
#                 count = matrix[gold_label][pred_label]
#                 if count > 0:
#                     mistakes.append((count, gold_label, pred_label))
    
#     # Sort by count descending
#     mistakes.sort(key=lambda x: x[0], reverse=True)
    
#     # Format for feedback
#     if format_for_feedback:
#         formatted_mistakes = [
#             f"**{count} times:** Gold was \"{gold.name}\" but Predicted as \"{pred.name}\""
#             for count, gold, pred in mistakes[:n]
#         ]
#         return formatted_mistakes
#     else:
#         return mistakes[:n]



# def compute_metrics_from_matrix(confusion_matrix: Dict[Tuple[str, str], int]) -> Dict[str, float]:
#     """
#     Calculates Accuracy, Precision, Recall, and F1 (micro, macro, per-class)
#     from a confusion matrix dictionary.

#     Args:
#         confusion_matrix: Nested dictionary mapping gold_relation -> pred_relation -> count

#     Returns:
#         A dictionary of computed metrics.
#     """
    
#     # Helper for safe division
#     def _safe_divide(numerator, denominator):
#         return numerator / denominator if denominator > 0 else 0.0

#     results = {}
#     per_relation_metrics = {}
#     macro_p_total = 0.0
#     macro_r_total = 0.0
#     macro_f1_total = 0.0

#     total_tp = 0
#     total_fp = 0
#     total_fn = 0

#     for relation in ALL_RELATIONS:
#         tp = confusion_matrix[relation][relation]
#         fp = sum(confusion_matrix[r][relation] for r in ALL_RELATIONS if r != relation)
#         fn = sum(confusion_matrix[relation][r] for r in ALL_RELATIONS if r != relation)

        
#         p = _safe_divide(tp, tp + fp)
#         r = _safe_divide(tp, tp + fn)
#         f1 = _safe_divide(2 * p * r, p + r)
#         per_relation_metrics[relation] = {
#             'precision': p,
#             'recall': r,
#             'f1': f1
#         }
#         macro_p_total += p
#         macro_r_total += r
#         macro_f1_total += f1
#         total_tp += tp
#         total_fp += fp
#         total_fn += fn
    
#     results['per_relation'] = per_relation_metrics
#     results['macro_precision'] = _safe_divide(macro_p_total, len(ALL_RELATIONS))
#     results['macro_recall'] = _safe_divide(macro_r_total, len(ALL_RELATIONS))
#     results['macro_f1'] = _safe_divide(macro_f1_total, len(ALL_RELATIONS))

#     results['micro_precision'] = _safe_divide(total_tp, total_tp + total_fp)
#     results['micro_recall'] = _safe_divide(total_tp, total_tp + total_fn)
#     results['micro_f1'] = _safe_divide(2 * results['micro_precision'] * results['micro_recall'], 
#                                         results['micro_precision'] + results['micro_recall'])

#     total_samples = 0
#     for relation in ALL_RELATIONS:
#         total_samples += sum(confusion_matrix[relation].values())
#     results['accuracy'] = _safe_divide(total_tp, total_samples)
#     return results


# def aggregate_confusion_matrices(doc_results: list[DocumentResult]) -> Dict:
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
