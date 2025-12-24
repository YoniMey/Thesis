from typing import List, Tuple, Dict, Literal, Optional
import hashlib
from Document import Document, Entity, TLink
import numpy as np
from entities import TLink, EventInstance, Event, Timex
from temporal_relations import Relations, all_relations, get_separate_relations, RELATION_STRING_TO_ENUM
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import pickle
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix as sklearn_confusion_matrix

ALL_RELATIONS = sorted(all_relations(include_unknown=True))
START_POINT_RELATIONS = sorted(all_relations(include_unknown=True, start_point=True))

def calculate_metrics_with_sklearn(y_gold: List[str], y_pred: List[str], labels: List[str]) -> Dict:
    """
    Calculate metrics using Scikit-learn.
    
    Args:
        y_gold: List of gold standard labels
        y_pred: List of predicted labels
        labels: List of all possible labels (classes)
        
    Returns:
        Dictionary of metrics
    """
    if not y_gold or not y_pred:
        return {
            "accuracy": 0.0,
            "f1_micro": 0.0,
            "f1_macro": 0.0,
            "precision_micro": 0.0,
            "precision_macro": 0.0,
            "recall_micro": 0.0,
            "recall_macro": 0.0,
            "per_relation": {}
        }

    # Accuracy
    global_accuracy = accuracy_score(y_gold, y_pred)
    
    # Macro Average
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_gold, y_pred, labels=labels, average='macro', zero_division=0)
    # Micro Average
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(y_gold, y_pred, labels=labels, average='micro', zero_division=0)
    # Per-class metrics
    p_class, r_class, f1_class, support_class = precision_recall_fscore_support(y_gold, y_pred, labels=labels, average=None, zero_division=0)
    
    # Confusion Matrix for per-class accuracy
    cm = sklearn_confusion_matrix(y_gold, y_pred, labels=labels)
    total_samples = len(y_gold)

    per_relation = {}
    for i, label in enumerate(labels):
        # Calculate per-class accuracy (One-vs-Rest)
        tp = cm[i, i]
        # tn = total_samples - (sum(cm[i, :]) + sum(cm[:, i]) - tp)
        tn = total_samples - (cm[i, :].sum() + cm[:, i].sum() - tp)
        
        class_accuracy = (tp + tn) / total_samples if total_samples > 0 else 0.0

        per_relation[label] = {
            "precision": float(p_class[i]),
            "recall": float(r_class[i]),
            "f1": float(f1_class[i]),
            "accuracy": float(class_accuracy),
            "support": int(support_class[i])
        }
        
    return {
        "accuracy": float(global_accuracy),
        "f1_macro": float(f1_macro),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_micro": float(f1_micro),
        "precision_micro": float(p_micro),
        "recall_micro": float(r_micro),
        "per_relation": per_relation
    }

def get_aligned_lists(gold_tlinks: List[TLink], predicted_tlinks: List[TLink], start_point: bool = False) -> Tuple[List[str], List[str]]:
    """Generates aligned y_gold and y_pred lists."""
    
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
        relations = get_separate_relations(tlink.relation, exclude_unknown=False)
        predicted_pairs[(source, target)] = relations
    
    all_pairs = set(gold_pairs.keys()) | set(predicted_pairs.keys())
    
    y_gold = []
    y_pred = []
    
    all_relations = START_POINT_RELATIONS if start_point else ALL_RELATIONS

    for pair in all_pairs:
        if pair not in gold_pairs:
            # Predicted but not gold? Should not happen for closed set, but possible if gold is missing
            continue 
        
        gold_rel_enum = gold_pairs[pair]
        
        pred_rel_enum = Relations.UNKNOWN
        if pair in predicted_pairs:
            pred_relations = predicted_pairs[pair]
            if pred_relations:
                pred_rel_enum = pred_relations[0] # Take Top 1
                
        y_gold.append(gold_rel_enum.name)
        y_pred.append(pred_rel_enum.name)
        
    return y_gold, y_pred

def compute_confusion_matrix(predicted_tlinks: List[TLink], gold_tlinks: List[TLink], top_k: int = 1, subset:bool = False, start_point: bool = False) -> Dict[Tuple[str, str], int]:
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
        # if Relations.UNKNOWN in tlink.relation:
        #     print(f"Found UNKNOWN relation in {tlink}")
        relations = get_separate_relations(tlink.relation, exclude_unknown=False)[:top_k]
        predicted_pairs[(source, target)] = relations
    
    all_pairs = set(gold_pairs.keys()) | set(predicted_pairs.keys())

    all_relations = START_POINT_RELATIONS if start_point else ALL_RELATIONS
    confusion_matrix = {g_rel: {p_rel: 0 for p_rel in all_relations} for g_rel in all_relations}
    for pair in all_pairs:
        if pair not in gold_pairs:
            if pair[0] != pair[1]:
                print(f"Pair {pair} not in gold pairs")
            continue
        if pair not in predicted_pairs:
            if pair[0] != pair[1] and not subset:
                print(f"Pair {pair} not in predicted pairs")
            continue
        gold_relation = gold_pairs[pair]
        pred_relations = predicted_pairs[pair]
        pred_relation = pred_relations[0]
        for pred_rel in pred_relations:
            if pred_rel == gold_relation:
                pred_relation = pred_rel
                break
        confusion_matrix[gold_relation][pred_relation] += 1
    
    return confusion_matrix


def _safe_divide(numerator, denominator):
    return numerator / denominator if denominator > 0 else 0.0

def compute_metrics_from_matrix(confusion_matrix: Dict[Tuple[str, str], int], start_point: bool = False, relations: List = None) -> Dict[str, float]:
    """
    Calculates Accuracy, Precision, Recall, and F1 (micro, macro, per-class)
    from a confusion matrix dictionary.
    Kept for backward compatibility and comparison.
    """
    
    results = {}
    per_relation_metrics = {}
    precision_macro_total = 0.0
    recall_macro_total = 0.0
    f1_macro_total = 0.0

    total_tp = 0
    total_fp = 0
    total_fn = 0

    all_relations = relations if relations else (START_POINT_RELATIONS if start_point else ALL_RELATIONS)
    for relation in all_relations:
        # Use .get() to handle missing keys (default to 0)
        tp = confusion_matrix.get(relation, {}).get(relation, 0)
        fp = sum(confusion_matrix.get(r, {}).get(relation, 0) for r in all_relations if r != relation)
        fn = sum(confusion_matrix.get(relation, {}).get(r, 0) for r in all_relations if r != relation)

        
        p = _safe_divide(tp, tp + fp)
        r = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2 * p * r, p + r)
        
        # Accuracy per relation = (TP + TN) / Total
        # Total samples for this matrix
        total_samples_matrix = sum(sum(row.values()) for row in confusion_matrix.values())
        tn = total_samples_matrix - (tp + fp + fn)
        acc = _safe_divide(tp + tn, total_samples_matrix)

        per_relation_metrics[relation] = {
            'precision': p,
            'recall': r,
            'f1': f1,
            'accuracy': acc,
            'support': sum(confusion_matrix.get(relation, {}).values())
        }
        precision_macro_total += p
        recall_macro_total += r
        f1_macro_total += f1
        total_tp += tp
        total_fp += fp
        total_fn += fn
    
    total_samples = 0
    for relation in all_relations:
        total_samples += sum(confusion_matrix.get(relation, {}).values())
    precision_micro = _safe_divide(total_tp, total_tp + total_fp)
    recall_micro = _safe_divide(total_tp, total_tp + total_fn)
    f1_micro = _safe_divide(2 * precision_micro * recall_micro, precision_micro + recall_micro)
    results = {
        'per_relation': per_relation_metrics,
        'precision_macro': _safe_divide(precision_macro_total, len(all_relations)),
        'recall_macro': _safe_divide(recall_macro_total, len(all_relations)),
        'f1_macro': _safe_divide(f1_macro_total, len(all_relations)),
        'precision_micro': precision_micro,
        'recall_micro': recall_micro,
        'f1_micro': f1_micro,
        'accuracy': _safe_divide(total_tp, total_samples)
    }
    return results


def aggregate_confusion_matrices(doc_results: list['DocumentResult'], top_k: int = 1, start_point: bool = False) -> Dict:
    """Aggregate confusion matrices across all documents."""
    
    all_relations = START_POINT_RELATIONS if start_point else ALL_RELATIONS
    aggregated = {g_rel: {p_rel: 0 for p_rel in all_relations} for g_rel in all_relations}
    
    for result in doc_results:
        cm = result.top_k_confusion_matrix if top_k > 1 else result.confusion_matrix
        for gold_rel, pred_dict in cm.items():
            for pred_rel, count in pred_dict.items():
                aggregated[gold_rel][pred_rel] += count

    return aggregated

def _format_per_relation_metrics(per_relation_metrics: Dict) -> Dict:
    per_relation = {}
    for rel, m in per_relation_metrics.items():
        per_relation[rel] = {
            "p": m['precision'],
            "r": m['recall'],
            "f1": m['f1'],
            "accuracy": m.get('accuracy', 0.0),
            "support": m['support']
        }
    return per_relation
class DocumentResult:
    def __init__(self, doc: Document, model: str, batch_size: int, optimized_path: str = None, save_dir_path: str = None, start_point: bool = False, metrics_mode: Literal["sklearn", "matrix"] = "sklearn"):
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
        
        # Count entity types
        self.num_events: int = sum(1 for e in self.all_entities if isinstance(e, Event))
        self.num_timexes: int = sum(1 for e in self.all_entities if isinstance(e, Timex))

        self.confusion_matrix: Dict[str, Dict[str, int]] = dict() 
        self.accuracy: float = 0.0 
        self.f1_macro: float = 0.0 
        self.f1_micro: float = 0.0 
        self.precision_macro: float = 0.0 
        self.precision_micro: float = 0.0 
        self.recall_macro: float = 0.0 
        self.recall_micro: float = 0.0 
        self.per_relation_metrics: Dict[str, Dict[str, float]] = dict() 

        self.num_iterations: int = 0
        self.num_contradictions: int = 0
        self.direct_predictions: List[TLink] = list()
        self.inferred_tlinks: List[TLink] = list()
        self.corrected_tlinks: List[TLink] = list()
        self.top_k_confusion_matrix: Dict[str, Dict[str, int]] = dict()
        self.start_point: bool = start_point
        self.metrics_mode = metrics_mode
        self.metrics_variants: Dict[str, Dict] = {} # Store included/excluded metrics
        self.y_gold: List[str] = []
        self.y_pred: List[str] = []
        self.z_score: float = 0.0

        # Optimized response storage
        self.unique_responses: List[str] = []
        self.pair_response_map: Dict[Tuple[str, str], int] = dict()

        #for the app view:
        self.view_data = dict()

    def set_predicted_tlinks(self, predicted_tlinks: List[TLink]):
        self.predicted_tlinks = predicted_tlinks
    def set_running_time(self, running_time: float):
        self.running_time = running_time
    def set_num_iterations(self, num_iterations: int):
        self.num_iterations = num_iterations
    def set_num_contradictions(self, num_contradictions: int):
        self.num_contradictions = num_contradictions
    def set_predictions_responses(self, predictions_responses: Dict[Tuple[str, str], str]):
        """
        Store responses efficiently by deduplicating them.
        """
        # Reset storage
        self.unique_responses = []
        self.pair_response_map = {}
        
        response_to_idx = {}
        
        for pair, response in predictions_responses.items():
            
            if response not in response_to_idx:
                response_to_idx[response] = len(self.unique_responses)
                self.unique_responses.append(response)
            
            self.pair_response_map[pair] = response_to_idx[response]

    def set_direct_predictions(self, direct_predictions: Dict[str, TLink]):
        links = []
        for tlink in direct_predictions.values():
            if isinstance(tlink, TLink):
                links.append(tlink)
            elif isinstance(tlink, tuple) and len(tlink) >= 3:
                links.append(TLink(*tlink[:3], explanation=tlink[3] if len(tlink) > 3 else None, confidence_score=tlink[4] if len(tlink) > 4 else None))
        self.direct_predictions = links
    def set_corrected_tlinks(self, corrected_tlinks: Dict[str, TLink]):
        links = []
        for tlink in corrected_tlinks.values():
            if isinstance(tlink, TLink):
                links.append(tlink)
            elif isinstance(tlink, tuple) and len(tlink) >= 3:
                links.append(TLink(*tlink[:3], explanation=tlink[3] if len(tlink) > 3 else None, confidence_score=tlink[4] if len(tlink) > 4 else None))
        self.corrected_tlinks = links
    def set_inferred_tlinks(self, inferred_tlinks: Dict[str, TLink]):
        links = []
        for tlink in inferred_tlinks.values():
            if isinstance(tlink, TLink):
                links.append(tlink)
            elif isinstance(tlink, tuple) and len(tlink) >= 3:
                links.append(TLink(*tlink[:3], explanation=tlink[3] if len(tlink) > 3 else None, confidence_score=tlink[4] if len(tlink) > 4 else None))
        self.inferred_tlinks = links

    def apply_calibration(self, calibrator_path: Optional[str] = None, calibrator_dir: str = "BaseLine/calibrations") -> bool:
        """
        Apply isotonic calibration to all confidence scores in this document result.
        
        Args:
            calibrator_path: Full path to the calibrator pickle file. If None, will construct from model name.
            calibrator_dir: Directory where calibrators are stored (default: "BaseLine")
        
        Returns:
            True if calibration was applied, False if calibrator not found or no confidence scores to calibrate
        """
        try:
            from isotonic_calibration import load_calibrator, _to_probability
        except ImportError:
            print(f"Warning: Could not import isotonic_calibration. Skipping calibration for {self.doc_name}")
            return False
        
        # Determine calibrator path
        if calibrator_path is None:
            calibrator_path = os.path.join(calibrator_dir, f"isotonic_calibrator_{self.model}.pkl")
        
        # Check if calibrator exists
        if not os.path.exists(calibrator_path):
            print(f"Warning: Calibrator not found at {calibrator_path}. Skipping calibration for {self.doc_name}")
            return False
        
        try:
            # Load calibrator
            reg = load_calibrator(calibrator_path)
            
            # Apply calibration to all TLink lists
            calibrated_count = 0
            skipped_count = 0
            for tlink_list in [self.predicted_tlinks, self.direct_predictions, self.inferred_tlinks, self.corrected_tlinks]:
                for tlink in tlink_list:
                    if hasattr(tlink, 'confidence_score') and tlink.confidence_score is not None:
                        # Skip if already calibrated
                        if hasattr(tlink, 'calibrated_confidence_score') and tlink.calibrated_confidence_score is not None:
                            skipped_count += 1
                            continue
                        
                        raw_score = tlink.confidence_score
                        # Only calibrate if score is > 1.0 (raw score in 0-100 range)
                        # If score is <= 1.0, it's already in probability form (possibly from old calibration), skip
                        if raw_score > 1.0:
                            # Convert to probability if needed
                            raw_prob = _to_probability(raw_score)
                            if raw_prob is not None:
                                # Apply calibration
                                calibrated_prob = float(reg.predict([raw_prob])[0])
                                # Store calibrated score in new field, keep raw score in confidence_score
                                tlink.calibrated_confidence_score = calibrated_prob
                                calibrated_count += 1
                        else:
                            # Score is already in 0-1 range, skip calibration
                            skipped_count += 1
            
            if calibrated_count > 0:
                print(f"  Applied calibration to {calibrated_count} confidence scores in {self.doc_name}")
                if skipped_count > 0:
                    print(f"  Skipped {skipped_count} scores that were already calibrated (0-1 range)")
                return True
            else:
                if skipped_count > 0:
                    print(f"  All {skipped_count} confidence scores were already calibrated (0-1 range)")
                else:
                    print(f"  No confidence scores found to calibrate in {self.doc_name}")
                return False
                
        except Exception as e:
            print(f"  Error applying calibration to {self.doc_name}: {e}")
            return False

    
    def _compute_confusion_matrix(self):
        self.confusion_matrix = compute_confusion_matrix(self.predicted_tlinks, self.gold_tlinks, start_point=self.start_point)
        self.top_k_confusion_matrix = compute_confusion_matrix(self.predicted_tlinks, self.gold_tlinks, top_k=2, start_point=self.start_point)

    def _compute_metrics(self):
        # 1. Generate aligned lists (needed for sklearn, but also for consistency if we want)
        self.y_gold, self.y_pred = get_aligned_lists(self.gold_tlinks, self.predicted_tlinks, self.start_point)
        
        all_rels = START_POINT_RELATIONS if self.start_point else ALL_RELATIONS
        
        if self.metrics_mode == 'sklearn':
            all_labels = [r.name for r in all_rels]
            # Included
            self.metrics_variants['included'] = calculate_metrics_with_sklearn(
                self.y_gold, self.y_pred, labels=all_labels
            )
            # Excluded
            excluded_labels = [l for l in all_labels if l != "UNKNOWN"]
            self.metrics_variants['excluded'] = calculate_metrics_with_sklearn(
                self.y_gold, self.y_pred, labels=excluded_labels
            )
        else: # matrix mode (Legacy logic)
            # Included (Standard)
            self.metrics_variants['included'] = compute_metrics_from_matrix(
                self.confusion_matrix, start_point=self.start_point
            )
            
            # Excluded (Simulated by passing excluded relations list)
            # compute_metrics_from_matrix needs to be updated to accept custom relation list or handle filtering
            # I updated compute_metrics_from_matrix to accept 'relations'
            excluded_rels = [r for r in all_rels if r != Relations.UNKNOWN]
            self.metrics_variants['excluded'] = compute_metrics_from_matrix(
                self.confusion_matrix, start_point=self.start_point, relations=excluded_rels
            )

        
        # 4. Map to top-level fields (always default to included for legacy compatibility)
        metrics = self.metrics_variants['included']
        self.accuracy = metrics['accuracy']
        self.f1_macro = metrics['f1_macro']
        self.f1_micro = metrics['f1_micro']
        self.precision_macro = metrics['precision_macro']
        self.precision_micro = metrics['precision_micro']
        self.recall_macro = metrics['recall_macro']
        self.recall_micro = metrics['recall_micro']
        self.per_relation_metrics = metrics['per_relation']

    def _compute_subset_data(self, subset_tlinks: List[TLink]) -> Dict:
        subset_data = dict()
        subset_data['confusion_matrix'] = compute_confusion_matrix(subset_tlinks, self.gold_tlinks, subset=True, start_point=self.start_point)
        
        all_rels = START_POINT_RELATIONS if self.start_point else ALL_RELATIONS
        
        if self.metrics_mode == 'sklearn':
            y_gold, y_pred = get_aligned_lists(self.gold_tlinks, subset_tlinks, self.start_point)
            all_labels = [r.name for r in all_rels]
            excluded_labels = [l for l in all_labels if l != "UNKNOWN"]
            
            metrics_included = calculate_metrics_with_sklearn(y_gold, y_pred, labels=all_labels)
            metrics_excluded = calculate_metrics_with_sklearn(y_gold, y_pred, labels=excluded_labels)
        else: # matrix
            excluded_rels = [r for r in all_rels if r != Relations.UNKNOWN]
            metrics_included = compute_metrics_from_matrix(subset_data['confusion_matrix'], start_point=self.start_point)
            metrics_excluded = compute_metrics_from_matrix(subset_data['confusion_matrix'], start_point=self.start_point, relations=excluded_rels)
        
        subset_data['variants'] = {
            'included': {
                'metrics': {
                    'accuracy': metrics_included['accuracy'],
                    'f1_micro': metrics_included['f1_micro'],
                    'precision_micro': metrics_included['precision_micro'],
                    'recall_micro': metrics_included['recall_micro'],
                    'f1_macro': metrics_included['f1_macro'],
                    'precision_macro': metrics_included['precision_macro'],
                    'recall_macro': metrics_included['recall_macro']
                },
                'per_relation_metrics': _format_per_relation_metrics(metrics_included.get('per_relation', {}))
            },
            'excluded': {
                'metrics': {
                    'accuracy': metrics_excluded['accuracy'],
                    'f1_micro': metrics_excluded['f1_micro'],
                    'precision_micro': metrics_excluded['precision_micro'],
                    'recall_micro': metrics_excluded['recall_micro'],
                    'f1_macro': metrics_excluded['f1_macro'],
                    'precision_macro': metrics_excluded['precision_macro'],
                    'recall_macro': metrics_excluded['recall_macro']
                },
                'per_relation_metrics': _format_per_relation_metrics(metrics_excluded.get('per_relation', {}))
            }
        }
        
        # Legacy structure for view_data logic (default to included)
        subset_data['metrics'] = metrics_included
        subset_data['per_relation_metrics'] = _format_per_relation_metrics(metrics_included.get('per_relation', {}))
        
        return subset_data

    def _compute_view_data(self):
        self.view_data['all_pairs'] = self._compute_subset_data(self.predicted_tlinks)
        self.view_data['direct_predictions'] = self._compute_subset_data(self.direct_predictions) if self.direct_predictions else dict()
        self.view_data['inferred_tlinks'] = self._compute_subset_data(self.inferred_tlinks) if self.inferred_tlinks else dict()
        self.view_data['corrected_tlinks'] = self._compute_subset_data(self.corrected_tlinks) if self.corrected_tlinks else dict()

    def compute_all(self):
        self._compute_confusion_matrix()
        self._compute_metrics()
        self._compute_view_data()
        self.num_events: int = sum(1 for e in self.all_entities if isinstance(e, Event))
        self.num_timexes: int = sum(1 for e in self.all_entities if isinstance(e, Timex))

    def save_result_object(self):
        if self.save_dir_path is None:
            raise ValueError("save_dir_path is not set")
        save_path = os.path.join(self.save_dir_path, f"{self.id}.pkl")
        with open(save_path, 'wb') as f:
            pickle.dump(self, f)
    
    def to_json(self, save: bool = True, mode: Literal["closure", "pairs"] = "closure") -> Dict:
        def _format_metrics_variants(variants: Dict) -> Dict:
            """Convert per_relation keys from enum to string for JSON safety."""
            formatted = {}
            for v_name, v_data in variants.items():
                formatted[v_name] = {k: v for k, v in v_data.items() if k != "per_relation"}
                per_rel = v_data.get("per_relation", {}) if isinstance(v_data, dict) else {}
                formatted[v_name]["per_relation"] = _format_per_relation_metrics(per_rel)
            return formatted

        # Helper to find relation
        def find_tlink_obj(e1, e2, tlinks):
            for tlink in tlinks:
                if tlink.source == e1 and tlink.target == e2:
                    return tlink
            return None

        def find_relation(e1, e2, tlinks):
            tlink = find_tlink_obj(e1, e2, tlinks)
            return tlink.relation.name if tlink else "NONE"
            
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

        # Create lookup maps for speed and access to full TLink objects
        gold_map = {(tl.source, tl.target): tl for tl in self.gold_tlinks}
        pred_map = {(tl.source, tl.target): tl for tl in self.predicted_tlinks}
        corrected_map = {(tl.source, tl.target): tl for tl in self.corrected_tlinks} if self.corrected_tlinks else {}
        direct_map = {(tl.source, tl.target): tl for tl in self.direct_predictions} if self.direct_predictions else {}

        # Construct unified pairs list
        pairs_data = []
        for i, (e1, e2) in enumerate(self.all_pairs):
            gold_tlink = gold_map.get((e1, e2))
            pred_tlink = pred_map.get((e1, e2))
            corrected_tlink = corrected_map.get((e1, e2))
            direct_tlink = direct_map.get((e1, e2))

            gold_rel = gold_tlink.relation.name if gold_tlink else "NONE"
            pred_rel = pred_tlink.relation.name if pred_tlink else "NONE"
            corrected_rel = corrected_tlink.relation.name if corrected_tlink else None
            direct_rel = direct_tlink.relation.name if direct_tlink else None
            
            if gold_rel == "NONE":
                continue
            
            # Extract explanation and confidence
            # Prefer metadata from direct_predictions; fallback to predicted_tlinks
            source_tlink_for_meta = direct_tlink if direct_tlink else pred_tlink
            explanation = getattr(source_tlink_for_meta, 'explanation', None)
            confidence = getattr(source_tlink_for_meta, 'confidence_score', None)
            calibrated_confidence = getattr(source_tlink_for_meta, 'calibrated_confidence_score', None)

            pair_key = (e1.format_str(), e2.format_str())
            response_idx = self.pair_response_map.get(pair_key)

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
                "correctedRelation": corrected_rel,
                "directRelation": direct_rel,
                "sourceGroups": find_groups(e1, e2),
                "responseIdx": response_idx,
                "explanation": explanation,
                "confidenceScore": confidence,
                "calibratedConfidenceScore": calibrated_confidence
            })
        
        all_relations = START_POINT_RELATIONS if self.start_point else ALL_RELATIONS
        relation_names = [r.name for r in all_relations]
        matrix_2d = [[self.confusion_matrix.get(g, {}).get(p, 0) for p in all_relations] for g in all_relations]

        # Structure metrics with variants
        metrics_variants_serializable = _format_metrics_variants(self.metrics_variants)
        metrics_output = {
            "variants": metrics_variants_serializable,
            # Legacy flat fields (defaults to included)
            "accuracy": self.accuracy,
            "f1Micro": self.f1_micro,
            "f1Macro": self.f1_macro,
            "precisionMacro": self.precision_macro,
            "precisionMicro": self.precision_micro,
            "recallMicro": self.recall_micro,
            "recallMacro": self.recall_macro,
            "perClassMetrics": _format_per_relation_metrics(self.per_relation_metrics)
        }

        # Run Data
        run_data = {
            "contradiction_counter": self.num_contradictions,
            "number_of_iterations": self.num_iterations,
            "unique_responses": self.unique_responses,
        }
        
        # Format view data to include variants
        view_data_formatted = {}
        for key in ['all_pairs', 'direct_predictions', 'inferred_tlinks', 'corrected_tlinks']:
             subset_data = self.view_data.get(key, {})
             if not subset_data:
                 view_data_formatted[key] = {}
                 continue
                 
             # Get confusion matrix
             cm = subset_data.get('confusion_matrix', {})
             matrix_2d_subset = [[cm.get(g, {}).get(p, 0) for p in all_relations] for g in all_relations]
             
             # Format variants
             variants_formatted = {}
             if 'variants' in subset_data:
                 for v_name, v_data in subset_data['variants'].items():
                     variants_formatted[v_name] = {
                        "accuracy": v_data['metrics']['accuracy'],
                        "f1Micro": v_data['metrics']['f1_micro'],
                        "f1Macro": v_data['metrics']['f1_macro'],
                        "precisionMacro": v_data['metrics']['precision_macro'],
                        "precisionMicro": v_data['metrics']['precision_micro'],
                        "recallMicro": v_data['metrics']['recall_micro'],
                        "recallMacro": v_data['metrics']['recall_macro'],
                        "perClassMetrics": v_data['per_relation_metrics']
                     }
             
             view_data_formatted[key] = {
                 "confusionMatrix": matrix_2d_subset,
                 "variants": variants_formatted,
                 # Legacy
                 "accuracy": subset_data.get('metrics', {}).get('accuracy', 0),
                 "f1Macro": subset_data.get('metrics', {}).get('f1_macro', 0),
                 "f1Micro": subset_data.get('metrics', {}).get('f1_micro', 0),
                 "precisionMacro": subset_data.get('metrics', {}).get('precision_macro', 0),
                 "precisionMicro": subset_data.get('metrics', {}).get('precision_micro', 0),
                 "recallMicro": subset_data.get('metrics', {}).get('recall_micro', 0),
                 "recallMacro": subset_data.get('metrics', {}).get('recall_macro', 0),
                 "perClassMetrics": subset_data.get('per_relation_metrics', {})
             }

        json_data = {
            "id": self.id,
            "mode": mode,
            "z_score": self.z_score,
            "name": self.doc_name,
            "text_content": self.text_content,
            "marked_text": self.marked_text,
            "metrics": metrics_output,
            "confusionMatrix": matrix_2d,
            "relationLabels": relation_names,
            "pairs": pairs_data,
            "run_data": run_data,
            "metadata": {
                "model": self.model,
                "batchSize": self.batch_size,
                "optimizedPath": self.optimized_path,
                "runningTime": self.running_time,
                "numEvents": self.num_events,
                "numTimexes": self.num_timexes
            },
            "view_data": view_data_formatted,
        }

        if save:
            if self.save_dir_path is None:
                raise ValueError("save_dir_path is not set")
            os.makedirs(self.save_dir_path, exist_ok=True)
            
            base_name = os.path.join(self.save_dir_path, self.id)
            final_path = f"{base_name}.json"
            
            with open(final_path, 'w') as f:
                json.dump(json_data, f, indent=2)
        return json_data

class ExperimentResults:
    def __init__(self, model: str, batch_size: int, optimized_path: str, save_dir_path: str, docs: List[Document], start_point: bool = False, metrics_mode: Literal["sklearn", "matrix"] = "sklearn", name_tag: str = None):
        docs_hash: str = hashlib.sha256(str(docs).encode()).hexdigest()
        self.id: str = f"{model}_bs{batch_size}_{'opt' if optimized_path else 'unopt'}_{docs_hash}"
        if name_tag:
            self.id += f"_{name_tag}"
        self.model: str = model
        self.batch_size: int = batch_size
        self.optimized_path: str = optimized_path
        self.save_dir_path: str = save_dir_path
        self.docs: List[Document] = docs
        self.running_time: float = 0.0
        self.doc_results: Dict[str, DocumentResult] = dict()
        self.confusion_matrix: Dict[str, Dict[str, int]] = dict()
        self.accuracy = 0.0
        self.f1_macro: float = 0.0
        self.f1_micro: float = 0.0
        self.precision_macro: float = 0.0
        self.precision_micro: float = 0.0
        self.recall_micro: float = 0.0
        self.recall_macro = 0.0
        self.per_relation_metrics = dict()
        self.iterations_per_100_tlinks = 0.0
        self.start_point: bool = start_point
        self.metrics_mode = metrics_mode
        self.name_tag = name_tag
        self.mean_score: float = 0.0
        self.std_score: float = 0.0

        self.top_k_confusion_matrix: Dict[str, Dict[str, int]] = dict()
        self.top_k_metrics: Dict[str, Dict[str, float]] = dict()
        
        self.metrics_variants: Dict[str, Dict] = {} # Global variants

        # New metrics
        self.point_biserial = 0.0
        self.avg_dist_correct = 0.0
        self.avg_dist_incorrect = 0.0
        
        self.tlink_count_correlation = []
        self.word_count_correlation = []


    def add_doc_result(self, doc_result: DocumentResult):
        self.doc_results[doc_result.doc_name] = doc_result

    def apply_calibration(self, calibrator_path: Optional[str] = None, calibrator_dir: str = "BaseLine/calibrations") -> int:
        """
        Apply isotonic calibration to all document results.
        
        Args:
            calibrator_path: Full path to the calibrator pickle file. If None, will construct from model name.
            calibrator_dir: Directory where calibrators are stored (default: "calibrations")
        
        Returns:
            Number of documents that were successfully calibrated
        """
        calibrated_count = 0
        for doc_result in self.doc_results.values():
            if doc_result.apply_calibration(calibrator_path=calibrator_path, calibrator_dir=calibrator_dir):
                calibrated_count += 1
        return calibrated_count

    def _compute_running_time(self):
        self.running_time = sum(doc_result.running_time for doc_result in self.doc_results.values())
    def _compute_confusion_matrix(self):
        self.confusion_matrix = aggregate_confusion_matrices(list(self.doc_results.values()), start_point=self.start_point)

    def _compute_metrics(self):
        # Aggregate y_gold and y_pred from all docs
        y_gold_all = []
        y_pred_all = []
        
        for doc_res in self.doc_results.values():
            y_gold_all.extend(doc_res.y_gold)
            y_pred_all.extend(doc_res.y_pred)
            
        all_rels = START_POINT_RELATIONS if self.start_point else ALL_RELATIONS
        
        if self.metrics_mode == 'sklearn':
            all_labels = [r.name for r in all_rels]
            # 1. Included
            self.metrics_variants['included'] = calculate_metrics_with_sklearn(
                y_gold_all, y_pred_all, labels=all_labels
            )
            # 2. Excluded
            excluded_labels = [l for l in all_labels if l != "UNKNOWN"]
            self.metrics_variants['excluded'] = calculate_metrics_with_sklearn(
                y_gold_all, y_pred_all, labels=excluded_labels
            )
        else: # matrix
            # Included
            self.metrics_variants['included'] = compute_metrics_from_matrix(
                self.confusion_matrix, start_point=self.start_point
            )
            # Excluded (simulated)
            excluded_rels = [r for r in all_rels if r != Relations.UNKNOWN]
            self.metrics_variants['excluded'] = compute_metrics_from_matrix(
                self.confusion_matrix, start_point=self.start_point, relations=excluded_rels
            )
        
        # Map legacy
        metrics = self.metrics_variants['included']
        self.accuracy = metrics['accuracy']
        self.f1_macro = metrics['f1_macro']
        self.f1_micro = metrics['f1_micro']
        self.precision_macro = metrics['precision_macro']
        self.recall_macro = metrics['recall_macro']
        self.precision_micro = metrics['precision_micro']
        self.recall_micro = metrics['recall_micro']
        self.per_relation_metrics = metrics['per_relation']

    def _compute_top_k_metrics(self):
        self.top_k_confusion_matrix = aggregate_confusion_matrices(list(self.doc_results.values()), top_k=2, start_point=self.start_point)
        # For Top-K, we might stick to old logic or refactor. 
        # Since sklearn doesn't support Top-K out of box without probs, we stick to old logic or implementation via confusion matrix.
        # But compute_metrics_from_matrix is now deprecated/replaced?
        # I should probably update compute_metrics_from_matrix to use sklearn if I want consistency, OR just keep it for top-K.
        # The plan didn't specify refactoring Top-K to sklearn, but "Calculate metrics using Scikit-learn".
        # I'll keep compute_metrics_from_matrix logic available as legacy.
        
        # Actually, let's just keep using compute_metrics_from_matrix for top-k as I didn't change it.
        self.top_k_metrics = compute_metrics_from_matrix(self.top_k_confusion_matrix, start_point=self.start_point)
        
    def _compute_iterations_per_100_tlinks(self):
        self.iterations_per_100_tlinks = (sum(doc_result.num_iterations for doc_result in self.doc_results.values()) / sum(len(doc_result.predicted_tlinks) for doc_result in self.doc_results.values())) * 100

    def _compute_point_biserial_correlation(self):
        """
        Computes the Point-Biserial Correlation Coefficient between 
        entity distance (continuous) and prediction correctness (binary).
        """
        correct_distances = []
        incorrect_distances = []

        for doc_res in self.doc_results.values():
            # Build map of gold pairs
            gold_pairs = {}
            for tlink in doc_res.gold_tlinks:
                source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
                target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
                relation = tlink.relation if tlink.relation.is_single_relation() else Relations.UNKNOWN
                gold_pairs[(source, target)] = relation

            # Build map of predicted pairs
            predicted_pairs = {}
            for tlink in doc_res.predicted_tlinks:
                source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
                target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
                relations = get_separate_relations(tlink.relation, exclude_unknown=False)
                # Take top 1 relation for correctness check
                pred_rel = relations[0] if relations else Relations.UNKNOWN
                predicted_pairs[(source, target)] = pred_rel
            
            all_pairs = set(gold_pairs.keys()) | set(predicted_pairs.keys())
            
            for source, target in all_pairs:
                # Calculate Distance
                if not source.offsets or not target.offsets:
                    continue
                
                # Using start offset distance
                dist = abs(source.offsets[0] - target.offsets[0])
                
                # Determine Correctness
                gold = gold_pairs.get((source, target), Relations.UNKNOWN) 
                if (source, target) not in predicted_pairs:
                    is_correct = False
                else:
                    pred = predicted_pairs.get((source, target), Relations.UNKNOWN)
                    is_correct = (gold == pred)
                if is_correct:
                    correct_distances.append(dist)
                else:
                    incorrect_distances.append(dist)

        # Calculate Statistics
        all_distances = correct_distances + incorrect_distances
        if not all_distances or not correct_distances or not incorrect_distances:
            self.point_biserial = 0.0
            self.avg_dist_correct = 0.0
            self.avg_dist_incorrect = 0.0
            return

        m1 = np.mean(correct_distances)
        m0 = np.mean(incorrect_distances)
        sn = np.std(all_distances)
        
        # Proportion of correct predictions
        p = len(correct_distances) / len(all_distances)
        q = 1 - p

        self.avg_dist_correct = m1
        self.avg_dist_incorrect = m0
        
        if sn > 0:
            self.point_biserial = ((m1 - m0) / sn) * np.sqrt(p * q)
        else:
            self.point_biserial = 0.0

    def _compute_correlation_histograms(self):
        """
        Computes histograms for:
        1. Performance vs Number of TLinks (Gold)
        2. Performance vs Text Length (Words)
        """
        self.tlink_count_correlation = []
        self.word_count_correlation = []

        # Helper to compute stats for a bucket
        def compute_bucket_stats(docs_in_bucket):
            if not docs_in_bucket:
                return None
            
            avg_acc = np.mean([d.accuracy for d in docs_in_bucket])
            avg_f1 = np.mean([d.f1_macro for d in docs_in_bucket])
            return {
                "count": len(docs_in_bucket),
                "accuracy": avg_acc,
                "f1Macro": avg_f1
            }

        # 1. TLink Count Correlation
        # Determine max TLinks to set bin ranges or just use dynamic buckets
        # Let's use bins of 10
        doc_tlink_counts = [(d, len(d.gold_tlinks)) for d in self.doc_results.values()]
        if not doc_tlink_counts:
            return

        # Bins: 0-9, 10-19, etc.
        tlink_bins = {}
        
        for doc, count in doc_tlink_counts:
            bin_idx = count // 10
            if bin_idx not in tlink_bins:
                tlink_bins[bin_idx] = []
            tlink_bins[bin_idx].append(doc)
            
        for bin_idx in sorted(tlink_bins.keys()):
            stats = compute_bucket_stats(tlink_bins[bin_idx])
            start = bin_idx * 10
            end = (bin_idx + 1) * 10 - 1
            self.tlink_count_correlation.append({
                "binName": f"{start}-{end}",
                "binStart": start,
                **stats
            })

        # 2. Word Count Correlation
        # Bins of 100
        doc_word_counts = [(d, len(d.text_content.split())) for d in self.doc_results.values()]
        word_bins = {}
        
        for doc, count in doc_word_counts:
            bin_idx = count // 100
            if bin_idx not in word_bins:
                word_bins[bin_idx] = []
            word_bins[bin_idx].append(doc)
            
        for bin_idx in sorted(word_bins.keys()):
            stats = compute_bucket_stats(word_bins[bin_idx])
            start = bin_idx * 100
            end = (bin_idx + 1) * 100 - 1
            self.word_count_correlation.append({
                "binName": f"{start}-{end}",
                "binStart": start,
                **stats
            })

    def compute_all(self):
        self._compute_running_time()
        self._compute_confusion_matrix()
        self._compute_metrics()
        self._compute_top_k_metrics()
        self._compute_iterations_per_100_tlinks()
        self._compute_point_biserial_correlation()
        self._compute_correlation_histograms()
        self.apply_calibration()

    def save_result_object(self):
        if self.save_dir_path is None:
            raise ValueError("save_dir_path is not set")
        os.makedirs(self.save_dir_path, exist_ok=True)
        
        base_name = os.path.join(self.save_dir_path, self.id)
        final_path = f"{base_name}.pkl"
        
        with open(final_path, 'wb') as f:
            pickle.dump(self, f)
    def to_json(self, save: bool = True, mode: Literal["closure", "pairs", "start_point_closure", "start_point_pairs"] = "closure") -> Dict:
        # Aggregate global metrics
        all_relations = START_POINT_RELATIONS if self.start_point else ALL_RELATIONS
        relation_names = [r.name for r in all_relations]
        matrix_2d = [[self.confusion_matrix.get(g, {}).get(p, 0) for p in all_relations] for g in all_relations]

        def _format_metrics_variants(variants: Dict) -> Dict:
            """Convert per_relation keys from enum to string for JSON safety."""
            formatted = {}
            for v_name, v_data in (variants or {}).items():
                format_variants = {
                    "accuracy": v_data.get("accuracy", 0.0),
                    "f1Micro": v_data.get("f1_micro", 0.0),
                    "f1Macro": v_data.get("f1_macro", 0.0),
                    "precisionMacro": v_data.get("precision_macro", 0.0),
                    "precisionMicro": v_data.get("precision_micro", 0.0),
                    "recallMacro": v_data.get("recall_macro", 0.0),
                    "recallMicro": v_data.get("recall_micro", 0.0),
                    "perClassMetrics": _format_per_relation_metrics(v_data.get("per_relation", {}))
                }
                formatted[v_name] = format_variants
            
                # formatted[v_name] = {k: v for k, v in v_data.items() if k != "per_relation"}
                # per_rel = v_data.get("per_relation", {}) if isinstance(v_data, dict) else {}
                # formatted[v_name]["per_relation"] = {
                #     rel.name: m for rel, m in per_rel.items()
                # }
            return formatted

        # Calculate total LLM calls with fallback logic
        total_llm_calls = 0
        for doc in self.doc_results.values():
            if doc.num_iterations > 0:
                total_llm_calls += doc.num_iterations
            else:
                # Fallback: len(all_pairs) / batch_size
                # Use ceiling division
                n_pairs = len(doc.all_pairs)
                bs = doc.batch_size if doc.batch_size > 0 else 1 
                total_llm_calls += (n_pairs + bs - 1) // bs

        per_class = {}
        for rel, m in self.per_relation_metrics.items():
             # Find support
             support = 0
             if rel and rel in self.confusion_matrix:
                 support = sum(self.confusion_matrix[rel].values())
             
             if isinstance(rel, Relations):
                 rel = rel.name
             per_class[rel] = {
                 "p": m['precision'],
                 "r": m['recall'],
                 "f1": m['f1'],
                 "support": support
             }

        # Process Top-K Metrics
        per_class_top_k = {}
        top_k_metrics_data = {}
        if self.top_k_metrics:
             # Extract scalar metrics
             top_k_metrics_data = {
                 "accuracy": self.top_k_metrics.get('accuracy', 0.0),
                 "f1Micro": self.top_k_metrics.get('f1_micro', 0.0),
                 "f1Macro": self.top_k_metrics.get('f1_macro', 0.0),
                 "precisionMacro": self.top_k_metrics.get('precision_macro', 0.0),
                 "precisionMicro": self.top_k_metrics.get('precision_micro', 0.0),
                 "recallMacro": self.top_k_metrics.get('recall_macro', 0.0),
                 "recallMicro": self.top_k_metrics.get('recall_micro', 0.0),
             }
             
             # Extract per-class
             for rel, m in self.top_k_metrics.get('per_relation', {}).items():
                 support = sum(self.top_k_confusion_matrix.get(rel, {}).values()) if rel in self.top_k_confusion_matrix else 0
                 if isinstance(rel, Relations):
                    rel = rel.name
                 per_class_top_k[rel] = {
                     "p": m['precision'],
                     "r": m['recall'],
                     "f1": m['f1'],
                     "support": support
                 }
             top_k_metrics_data["perClassMetrics"] = per_class_top_k
             
             # Add Confusion Matrix for Top-K
             matrix_2d_top_k = [[self.top_k_confusion_matrix.get(g, {}).get(p, 0) for p in all_relations] for g in all_relations]
             top_k_metrics_data["confusionMatrix"] = matrix_2d_top_k

        json_data = {
            "id": self.id,
            "mode": mode,
            "modelName": self.model,
            "batchSize": self.batch_size,
            "isOptimized": bool(self.optimized_path),
            "nameTag": self.name_tag,
            "globalMetrics": {
                "variants": _format_metrics_variants(self.metrics_variants), # Added variants
                "accuracy": self.accuracy,
                "f1Micro": self.f1_micro,
                "f1Macro": self.f1_macro,
                "precisionMacro": self.precision_macro,
                "precisionMicro": self.precision_micro,
                "recallMacro": self.recall_macro,
                "recallMicro": self.recall_micro,
                "totalDocs": len(self.doc_results),
                "totalTime": self.running_time,
                "totalLLMCalls": total_llm_calls,
                "confusionMatrix": matrix_2d,
                "relationLabels": relation_names,
                "perClassMetrics": per_class,
                "topKMetrics": top_k_metrics_data,
                "distanceAnalysis": {
                    "pointBiserial": self.point_biserial,
                    "avgDistCorrect": self.avg_dist_correct,
                    "avgDistIncorrect": self.avg_dist_incorrect
                },
                "correlationAnalysis": {
                    "tlinkCount": self.tlink_count_correlation,
                    "wordCount": self.word_count_correlation
                }
            },
            "documents": [res.to_json(save=False, mode=mode) for res in self.doc_results.values()]
        }

        if save:
            if self.save_dir_path is None:
                raise ValueError("save_dir_path is not set")
            os.makedirs(self.save_dir_path, exist_ok=True)
            
            base_name = os.path.join(self.save_dir_path, self.id)
            final_path = f"{base_name}.json"
            
            with open(final_path, 'w') as f:
                json.dump(json_data, f, indent=2)
        
        return json_data

def calculate_documents_difficulty(experiment_result: ExperimentResults):
    """
    Calculate Z-Score for each document based on F1 Macro score.
    Z = (Score - Mean) / Std
    """
    f1_scores = []
    
    # Step A: Collect F1 scores
    for doc_res in experiment_result.doc_results.values():
        f1_scores.append(doc_res.f1_macro)
        
    if not f1_scores:
        print("No documents found to calculate difficulty.")
        return

    # Calculate Mean and Std
    mu = np.mean(f1_scores)
    sigma = np.std(f1_scores)
    
    experiment_result.mean_score = mu
    experiment_result.std_score = sigma
    
    print(f"  Calculating Difficulty: Mean F1={mu:.4f}, Std={sigma:.4f}")

    # Step B: Calculate Z-Score for each document
    for doc_res in experiment_result.doc_results.values():
        if sigma != 0:
            doc_res.z_score = (doc_res.f1_macro - mu) / sigma
        else:
            doc_res.z_score = 0.0 # Default if no variance
