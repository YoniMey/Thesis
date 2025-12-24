import time
import traceback
import os
from datetime import datetime
from typing import Dict, Literal, Any, List
from Results import compute_confusion_matrix, compute_metrics_from_matrix, aggregate_confusion_matrices, ALL_RELATIONS, DocumentResult, ExperimentResults
from DSPy_tlinks import configure_dspy_llm, IterativeTLinkExtractor, BatchTLinkPredictor
from pathlib import Path
import pickle
import json
from entities import TLink, EventInstance
from temporal_relations import Relations

from Document import Document
from data_utils import create_batch_examples
from collections import defaultdict
from isotonic_calibration import calibrate_isotonic_from_train_test
from entities import EventInstance

def get_predictor(mode: Literal["closure", "pairs"] = "closure", optimized_path: str = None, start_point: bool = False):
    if mode == "closure":
        tlink_extractor = IterativeTLinkExtractor(start_point=start_point)
        if optimized_path:
            optimized_predictor = BatchTLinkPredictor(start_point=start_point)
            optimized_predictor.load(optimized_path)
            tlink_extractor.classifier = optimized_predictor.classifier
    elif mode == "pairs":
        tlink_extractor = BatchTLinkPredictor(start_point=start_point)
        if optimized_path:
            tlink_extractor.load(optimized_path)
    else:
        raise ValueError(f"Invalid mode: {mode}")
    return tlink_extractor

def get_safe_model_name(model_label: str) -> str:
    """Convert model label to safe filename."""
    return model_label.replace(" ", "_").replace("/", "_").lower()

def save_pickle(data: Any, filepath: Path):
    """Save data as pickle with proper handling."""
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved: {filepath}")

# def serialize_experiment_result(result: Dict) -> Dict:
#     """
#     Convert the experiment result dictionary to a JSON-serializable format 
#     compatible with the dashboard schema.
#     """
#     def get_entity_info(entity):
#         # Handle EventInstance by getting the underlying Event
#         base_entity = entity.event if hasattr(entity, 'event') else entity
#         return {
#             "id": base_entity.id,
#             "text": base_entity.text,
#             "start": base_entity.offsets[0] if base_entity.offsets else -1,
#             "end": base_entity.offsets[1] if base_entity.offsets else -1,
#         }

#     def get_pair_key(source, target):
#         s_id = source.event.id if hasattr(source, 'event') else source.id
#         t_id = target.event.id if hasattr(target, 'event') else target.id
#         return f"{s_id}_{t_id}"

#     # 1. Global Metrics
#     global_metrics = {
#         "accuracy": result["aggregate_metrics"].get("avg_accuracy", 0.0),
#         "f1Micro": result["aggregate_metrics"].get("avg_f1_micro", 0.0),
#         "f1Macro": result["aggregate_metrics"].get("avg_f1_macro", 0.0),
#         "totalDocs": result["aggregate_metrics"].get("num_docs", 0),
#         "totalTime": result["aggregate_metrics"].get("total_time", 0.0),
#         # Convert per-class metrics if available in aggregate, otherwise aggregate them
#         # aggregate_metrics only has averages. We might need to compute global per-class from global CM
#     }

#     # Recompute global per-class metrics from the aggregated confusion matrix
#     global_cm = result["aggregated_confusion_matrix"]
#     global_metrics_from_cm = compute_metrics_from_matrix(global_cm)
    
#     global_metrics["perClassMetrics"] = {
#         rel_name: {
#             "p": metrics["precision"],
#             "r": metrics["recall"],
#             "f1": metrics["f1"]
#         }
#         for rel_name, metrics in global_metrics_from_cm.get("per_relation", {}).items()
#     }

#     # Confusion Matrix as List of Lists (sorted by ALL_RELATIONS)
#     cm_matrix = []
#     for gold_rel in ALL_RELATIONS:
#         row = []
#         for pred_rel in ALL_RELATIONS:
#             row.append(global_cm[gold_rel].get(pred_rel, 0))
#         cm_matrix.append(row)
#     global_metrics["confusionMatrix"] = cm_matrix
#     global_metrics["relationLabels"] = [r.name for r in ALL_RELATIONS]


#     # 2. Documents
#     documents = []
#     for doc_name, doc_res in result["doc_results"].items():
#         if "error" in doc_res:
#             continue
            
#         doc = doc_res["doc"]
#         run_data = doc_res["run_data"]
        
#         # Build Pairs
#         pairs_list = []
        
#         # Helper to identify group
#         # Create sets of IDs for fast lookup
#         direct_ids = {get_pair_key(tl.source, tl.target) for tl in run_data.get("direct_predictions", [])}
#         inferred_ids = {get_pair_key(tl.source, tl.target) for tl in run_data.get("inferred_tlinks", [])}
#         corrected_ids = {get_pair_key(tl.source, tl.target) for tl in run_data.get("all_corrected_tlinks", [])}
        
#         # Merge gold and predicted
#         # Gold
#         gold_map = {}
#         for tl in doc.tlink_closure.get_tlinks(relation_mode="all"): # Use closure tlinks
#             key = get_pair_key(tl.source, tl.target)
#             gold_map[key] = tl
            
#         # Predicted (use the final list from run_data or reconstruct?)
#         # run_tlinks_extraction returns predicted_tlinks which are used for metrics. 
#         # But it's not stored in doc_results['run_data'] explicitly as "final", 
#         # but the keys in 'confusion_matrix' come from comparing predicted_tlinks vs gold.
#         # We can infer the final predictions from the groups or we should have stored them.
#         # Actually run_tlinks_extraction calculates metrics but doesn't store raw predicted_tlinks list in doc_results
#         # EXCEPT it does! Line 128: "num_predicted": len(predicted_tlinks).
#         # Wait, it doesn't store the list itself in doc_results.
#         # However, run_data['direct_predictions'] + run_data['inferred_tlinks'] ... 
#         # actually tlink_extractor returns list(tlinks_closure.all_tlinks.values()) as the first return value.
#         # We need to grab that. 
#         # EDIT: I will modify run_tlinks_extraction to store 'predicted_tlinks' in doc_results.
        
#         # For now, let's assume we have them or reconstruct from groups. 
#         # (direct + inferred) should be the final set if no corrections, or (direct + inferred + corrected)?
#         # TLinkClosure updates in place.
#         # The returned predicted_tlinks from tlink_extractor IS the final state.
        
#         # Since I can't easily change the past without modifying run_tlinks_extraction to store it,
#         # I will add 'predicted_tlinks' to doc_results in run_tlinks_extraction first.
#         pass 

#     return {
#         "id": f"exp_{result['timestamp']}", # detailed ID
#         "modelName": result["model"],
#         "batchSize": result["batch_size"],
#         "isOptimized": result["optimized_path"] is not None,
#         "globalMetrics": global_metrics,
#         "documents": documents # Populated in the main function
#     }

# def save_dashboard_result(result: Dict, save_dir_path: Path):
#     """
#     Process experiment results and save a JSON file formatted for the React dashboard.
    
#     Args:
#         result: The experiment result dictionary returned by run_tlinks_extraction
#         save_dir_path: Directory where the JSON file should be saved
#     """
#     try:
#         # Generate safe filename from result metadata
#         model_name = result.get("model", "unknown_model")
#         correction_method = result.get("correction_method", "unknown_method")
#         batch_size = result.get("batch_size", 0)
#         is_optimized = result.get("optimized_path") is not None
#         timestamp = result.get("timestamp", datetime.now().isoformat())
        
#         safe_name = (f"{get_safe_model_name(model_name)}_"
#                     f"{correction_method}_"
#                     f"bs{batch_size}_"
#                     f"{'opt' if is_optimized else 'unopt'}")
        
#         # Initial JSON structure with serialized global metrics
#         json_data = serialize_experiment_result(result)
        
#         # Fill in documents detail
#         docs_list = []
#         doc_results = result.get("doc_results", {})
        
#         for doc_name, doc_res in doc_results.items():
#             if "error" in doc_res:
#                 continue
            
#             doc = doc_res["doc"]
#             run_data = doc_res["run_data"]
#             predicted_tlinks = doc_res.get("predicted_tlinks", [])
#             gold_tlinks = doc_res.get("gold_tlinks", [])
            
#             # 1. Build Pairs List
#             def get_pair_key(source, target):
#                 s_id = source.event.id if hasattr(source, 'event') else source.id
#                 t_id = target.event.id if hasattr(target, 'event') else target.id
#                 return f"{s_id}_{t_id}"
            
#             # Identify groups
#             direct_keys = {get_pair_key(tl.source, tl.target) for tl in run_data.get("direct_predictions", [])}
#             inferred_keys = {get_pair_key(tl.source, tl.target) for tl in run_data.get("inferred_tlinks", [])}
#             corrected_keys = {get_pair_key(tl.source, tl.target) for tl in run_data.get("all_corrected_tlinks", [])}
            
#             all_pair_keys = set()
#             gold_map = {}
#             pred_map = {}
            
#             for tl in gold_tlinks:
#                 key = get_pair_key(tl.source, tl.target)
#                 gold_map[key] = tl
#                 all_pair_keys.add(key)
                
#             for tl in predicted_tlinks:
#                 key = get_pair_key(tl.source, tl.target)
#                 pred_map[key] = tl
#                 all_pair_keys.add(key)
                
#             pairs_output = []
#             for key in all_pair_keys:
#                 # Get entities from either gold or pred
#                 ref_tlink = gold_map.get(key) or pred_map.get(key)
#                 if not ref_tlink: continue
                
#                 # Determine Source Group
#                 grp = "unknown"
#                 if key in corrected_keys: grp = "corrected_tlinks"
#                 elif key in inferred_keys: grp = "inferred_tlinks"
#                 elif key in direct_keys: grp = "direct_predictions"
                
#                 # Determine Relations
#                 gold_rel = gold_map[key].relation.name if key in gold_map else "NONE"
#                 pred_rel = pred_map[key].relation.name if key in pred_map else "NONE"
                
#                 # Helper for Entity Info
#                 def get_ent_info(entity):
#                     base = entity.event if hasattr(entity, 'event') else entity
#                     return {
#                         "id": base.id,
#                         "text": base.text,
#                         "start": base.offsets[0] if base.offsets else -1,
#                         "end": base.offsets[1] if base.offsets else -1
#                     }

#                 pairs_output.append({
#                     "id": f"pair_{key}",
#                     "entity1": get_ent_info(ref_tlink.source),
#                     "entity2": get_ent_info(ref_tlink.target),
#                     "gold_relation": gold_rel,
#                     "pred_relation": pred_rel,
#                     "source_group": grp
#                 })

#             # 2. Process Confusion Matrix (Doc Level)
#             doc_cm = doc_res["confusion_matrix"]
#             cm_matrix = []
#             for g_rel in ALL_RELATIONS:
#                 row = []
#                 for p_rel in ALL_RELATIONS:
#                     row.append(doc_cm[g_rel].get(p_rel, 0))
#                 cm_matrix.append(row)

#             # 3. Process Run Data
#             raw_responses = run_data.get("predictions_responses", {})
#             str_responses = {f"{k[0]} -- {k[1]}": v for k, v in raw_responses.items()}
            
#             groups = {
#                 "direct_predictions": list(direct_keys),
#                 "inferred_tlinks": list(inferred_keys),
#                 "corrected_tlinks": list(corrected_keys)
#             }

#             docs_list.append({
#                 "id": doc.name,
#                 "name": doc.name,
#                 "text_content": doc.text,
#                 "metrics": {
#                     "accuracy": doc_res["accuracy"],
#                     "f1": doc_res["f1_macro"],
#                 },
#                 "confusion_matrix": cm_matrix,
#                 "run_data": {
#                     "contradiction_counter": run_data.get("contradiction_counter", 0),
#                     "number_of_iterations": run_data.get("number_of_iterations", 0),
#                     "predictions_responses": json.dumps(str_responses),
#                     "groups": groups
#                 },
#                 "pairs": pairs_output
#             })
        
#         json_data["documents"] = docs_list
        
#         # Ensure directory exists (pathlib)
#         if isinstance(save_dir_path, str):
#             save_dir_path = Path(save_dir_path)
            
#         json_path = save_dir_path / f"tlinks_extraction_result_{safe_name}.json"
#         with open(json_path, 'w') as f:
#             json.dump(json_data, f, indent=2)
#         print(f"Saved JSON result for Dashboard: {json_path}")
        
#     except Exception as e:
#         print(f"Error saving JSON results: {e}")
#         traceback.print_exc()

def run_tlinks_extraction(
    docs: List[Document],
    config: Dict = None,
    model: str = "GPT OSS 120B",
    batch_size: int = 50,
    optimized_path: str = None,
    save_dir_path: str = "results/tlinks_extraction_results",
    start_point: bool = False,
    name_tag: str = None,
) -> Dict:
    """
    Run tlinks extraction for a given model and configuration.
    
    Args:
        docs: Dictionary of documents to process {doc_name: doc_object}
        config: Configuration dict (if provided, overrides other params)
        model: Model identifier (default: "GPT OSS 120B")
        batch_size: Batch size for processing (default: 50)
        optimized_path: Path to the optimized prompts (default: None)
        save_result: Whether to save result to pickle file (default: True)
    
    Returns:
        Experiment results dictionary
    """
    completed_docs = None
    if config is not None:
        model = config.get("model", model or "GPT OSS 120B")
        batch_size = config.get("batch_size", batch_size)
        optimized = config.get("optimized", optimized)
        completed_docs = config.get("completed_docs", {})

    
    print("\n" + "="*80)
    print(f"Running tlinks extraction: {model} | BS={batch_size} | {'Optimized' if optimized_path else 'Unoptimized'}")
    print("="*80)
    
    # doc_results = completed_docs.copy() if completed_docs else {}
    
    success = configure_dspy_llm(model_label=model, openrouter_client=True)
    if not success:
        raise Exception(f"Failed to configure model: {model}")
    
    tlink_extractor = get_predictor(mode="closure", optimized_path=optimized_path, start_point=start_point)
    
    with open("tlinks_guidelines.txt", "r") as f:
        guidelines = f.read()
    
    if start_point:
        guidelines = ""
    experiment_results = ExperimentResults(model=model, batch_size=batch_size, optimized_path=optimized_path, save_dir_path=save_dir_path, docs=docs, start_point=start_point, name_tag=name_tag)
    for doc in docs:
        doc_result = DocumentResult(doc=doc, model=model, batch_size=batch_size, optimized_path=optimized_path, save_dir_path=save_dir_path, start_point=start_point)
        doc_name = doc.name
        # if doc_name in doc_results:
        #     print(f"\n--- Skipping {doc_name} (already completed) ---")
        #     continue
        
        print(f"\n--- Processing {doc_name} ---")
        
        try:
            doc_data = doc.to_dspy_format(task="tlink", guidelines=guidelines)
            
            start_time = time.time()
            predicted_tlinks, run_data = tlink_extractor(
                marked_text=doc_data.marked_text,
                entities_pairs=doc_data.entities_pairs,
                doc_name=doc_name,
                guidelines=guidelines,
                batch_size=batch_size,
            )
            running_time = time.time() - start_time


            doc_result.set_predicted_tlinks(predicted_tlinks)
            doc_result.set_running_time(running_time)
            doc_result.set_num_iterations(run_data.get("number_of_iterations", 0))
            doc_result.set_num_contradictions(run_data.get("contradiction_counter", 0))
            doc_result.set_predictions_responses(run_data.get("predictions_responses", {}))
            doc_result.set_direct_predictions(run_data.get("direct_predictions", dict()))
            doc_result.set_corrected_tlinks(run_data.get("all_corrected_tlinks", dict()))
            doc_result.set_inferred_tlinks(run_data.get("inferred_tlinks", dict()))
            doc_result.set_running_time(run_data.get("running_time", 0.0))
            doc_result.compute_all()

            experiment_results.add_doc_result(doc_result)
            print(f"  Accuracy: {doc_result.accuracy:.3f} | F1: {doc_result.f1_macro:.3f} | Time: {running_time:.2f}s")
            
        except Exception as e:
            print(f"❌ Error processing {doc_name}: {e}")
            continue

    experiment_results.compute_all()
    experiment_results.save_result_object()
    mode = "start_point_closure" if start_point else "closure"
    experiment_results.to_json(save=True, mode=mode)
    
    return experiment_results

def run_pairs_classification(
    docs: List[Document],
    model: str = "GPT OSS 120B",
    batch_size: int = 50,
    optimized_path: str = None,
    save_dir_path: str = "results/pairs_classification_results",
    start_point: bool = False,
    name_tag: str = None,
) -> Dict:
    """
    Run pairs classification for a given model and configuration.
    """
    print("\n" + "="*80)
    print(f"Running Pairs Classification: {len(docs)} docs | {model} | Pairs/Batch={batch_size} | {'Optimized' if optimized_path else 'Unoptimized'}")
    print("="*80)

    success = configure_dspy_llm(model_label=model, openrouter_client=True)
    if not success:
        raise Exception(f"Failed to configure model: {model}")
    
    pairs_classifier = get_predictor(mode="pairs", optimized_path=optimized_path, start_point=start_point)
    
    docs_dict = {doc.name: doc for doc in docs}
    batch_examples = create_batch_examples(docs_dict, batch_size=batch_size)
    num_examples = sum(len(batch_examples) for batch_examples in batch_examples.values())
    experiment_results = ExperimentResults(model=model, batch_size=batch_size, optimized_path=optimized_path, save_dir_path=save_dir_path, docs=docs, name_tag=name_tag)
    print(f"Total examples: {num_examples} across {len(docs)} documents")
    for doc_name in batch_examples.keys():
        print(f"Processing {doc_name}")
        doc_result = DocumentResult(doc=docs_dict[doc_name], model=model, batch_size=batch_size, optimized_path=optimized_path, save_dir_path=save_dir_path)
        doc_predicted_tlinks = list()
        doc_predictions_responses = dict()
        doc_running_time = 0.0
        batch_number = 0
        for idx, example in enumerate(batch_examples[doc_name]):
            batch_number += 1
            batch_start = time.time()
            try:
                pred_tlinks, run_data = pairs_classifier(
                    marked_text=example.marked_text,
                    entity_pairs=example.entity_pairs,
                    guidelines=example.guidelines
                )
                doc_predicted_tlinks.extend(pred_tlinks)
                doc_predictions_responses.update(run_data.get("predictions_responses", {}))
                batch_time = time.time() - batch_start
                doc_running_time += batch_time
                print(f"Batch {batch_number}/{len(batch_examples[doc_name])}: time: {batch_time:.2f}s")

            except Exception as e:
                print(f"❌ Error processing {example.batch_id}: {e}")
                continue
        
        doc_result.set_predicted_tlinks(doc_predicted_tlinks)
        doc_result.set_predictions_responses(doc_predictions_responses)
        doc_result.set_running_time(doc_running_time)
        doc_result.set_num_iterations(len(batch_examples[doc_name]))
        doc_result.compute_all()
        experiment_results.add_doc_result(doc_result)
    experiment_results.compute_all()
    experiment_results.save_result_object()
    mode = "start_point_pairs" if start_point else "pairs"
    experiment_results.to_json(save=True, mode=mode)
    return experiment_results

def run_isotonic_calibration(
    train_docs: List[Document],
    test_docs: List[Document],
    model: str = "GPT OSS 120B",
    batch_size: int = 50,
    save_dir: str = "BaseLine",
    start_point: bool = False,
    n_bins: int = 10,
    ignore_gold_unknown: bool = False,
    dashboard: bool = True,
) -> Dict[str, Any]:
    """
    Run BatchTLinkPredictor on train/test sets and train an Isotonic Regression calibrator.
    
    This function:
    1. Runs BatchTLinkPredictor on train and test document sets
    2. Creates DocumentResult objects with predictions and confidence scores
    3. Trains an Isotonic Regression calibrator on the train set
    4. Evaluates calibration on the test set with ECE metrics
    5. Optionally serves a web dashboard for visualization
    
    Args:
        train_docs: List of Document objects for training
        test_docs: List of Document objects for testing
        model: Model identifier (default: "GPT OSS 120B")
        batch_size: Batch size for entity pairs (default: 50)
        save_dir: Directory to save the calibrator model (default: "BaseLine")
        start_point: Whether to use start-point mode (default: False)
        n_bins: Number of bins for ECE calculation (default: 10)
        ignore_gold_unknown: If True, exclude gold UNKNOWN examples (default: False)
        dashboard: If True, serve web dashboard (default: True)
    
    Returns:
        Dictionary containing:
            - train_doc_results: List of DocumentResult objects for train set
            - test_doc_results: List of DocumentResult objects for test set
            - calibration_metrics: Dict with ECE metrics (ece_raw, ece_calibrated)
            - calibrator_path: Path to saved calibrator model
    """
    print("\n" + "="*80)
    print(f"Running Isotonic Calibration: {model} | BS={batch_size} | Train={len(train_docs)} | Test={len(test_docs)}")
    print("="*80)
    
    # Configure DSPy LLM
    success = configure_dspy_llm(model_label=model, openrouter_client=True)
    if not success:
        raise Exception(f"Failed to configure model: {model}")
    
    # Initialize predictor
    predictor = BatchTLinkPredictor(start_point=start_point)
    
    # Load guidelines
    with open("tlinks_guidelines.txt", "r") as f:
        guidelines = f.read()
    
    if start_point:
        guidelines = ""
    
    # Process TRAIN set
    train_doc_results = []
    print("\n" + "="*80)
    print("Processing TRAIN set")
    print("="*80)
    
    train_docs_dict = {doc.name: doc for doc in train_docs}
    train_batch_examples = create_batch_examples(train_docs_dict, batch_size=batch_size)
    
    for doc_name in train_batch_examples.keys():
        print(f"\n--- Processing {doc_name} ---")
        doc = train_docs_dict[doc_name]
        doc_result = DocumentResult(
            doc=doc,
            model=model,
            batch_size=batch_size,
            optimized_path=None,
            save_dir_path=None,
            start_point=start_point
        )
        
        try:
            doc_data = doc.to_dspy_format(task="tlink", guidelines=guidelines)
            marked_text = doc_data.marked_text
            
            doc_predicted_tlinks = []
            doc_predictions_responses = {}
            doc_running_time = 0.0
            batch_number = 0
            
            # Track unpredicted pairs across batches
            unpredicted_pairs_accumulated = []
            
            for batch_example in train_batch_examples[doc_name]:
                batch_number += 1
                print(f"Batch {batch_number}/{len(train_batch_examples[doc_name])}")
                batch_start = time.time()
                
                batch_pairs = list(batch_example.entity_pairs)
                
                try:
                    pred_tlinks, run_data = predictor(
                        marked_text=marked_text,
                        entity_pairs=batch_pairs,
                        guidelines=guidelines
                    )
                    
                    doc_predicted_tlinks.extend(pred_tlinks)
                    doc_predictions_responses.update(run_data.get("predictions_responses", {}))
                    
                    # Track unpredicted pairs for processing after all batches
                    unpredicted_from_batch = run_data.get("unpredicted_pairs", [])
                    if unpredicted_from_batch:
                        # Add to accumulated unpredicted pairs (avoid duplicates)
                        for pair in unpredicted_from_batch:
                            if pair not in unpredicted_pairs_accumulated:
                                unpredicted_pairs_accumulated.append(pair)
                    
                    batch_time = time.time() - batch_start
                    doc_running_time += batch_time
                    print(f"  Batch {batch_number}/{len(train_batch_examples[doc_name])}: {len(pred_tlinks)} predicted, {len(unpredicted_from_batch)} unpredicted, time: {batch_time:.2f}s")
                    
                except Exception as e:
                    print(f"  ❌ Error processing batch {batch_number}: {e}")
                    # Add all pairs from this batch to unpredicted for retry
                    for pair in batch_pairs:
                        if pair not in unpredicted_pairs_accumulated:
                            unpredicted_pairs_accumulated.append(pair)
                    continue
            
            # Process remaining unpredicted pairs in additional batches
            print(f"  Processing {len(unpredicted_pairs_accumulated)} remaining unpredicted pairs...")
            while unpredicted_pairs_accumulated:
                batch_number += 1
                batch_start = time.time()
                # Take up to batch_size unpredicted pairs and remove them from the list
                batch_pairs = unpredicted_pairs_accumulated[:batch_size]
                unpredicted_pairs_accumulated = unpredicted_pairs_accumulated[batch_size:]
                
                try:
                    pred_tlinks, run_data = predictor(
                        marked_text=marked_text,
                        entity_pairs=batch_pairs,
                        guidelines=guidelines
                    )
                    
                    doc_predicted_tlinks.extend(pred_tlinks)
                    doc_predictions_responses.update(run_data.get("predictions_responses", {}))
                    
                    # Only add back pairs that were actually unpredicted
                    unpredicted_from_batch = run_data.get("unpredicted_pairs", [])
                    if unpredicted_from_batch:
                        for pair in unpredicted_from_batch:
                            if pair not in unpredicted_pairs_accumulated:
                                unpredicted_pairs_accumulated.append(pair)
                    
                    batch_time = time.time() - batch_start
                    doc_running_time += batch_time
                    print(f"  Retry batch {batch_number}: {len(pred_tlinks)} predicted, {len(unpredicted_from_batch)} unpredicted, time: {batch_time:.2f}s")
                    
                except Exception as e:
                    print(f"  ❌ Error processing retry batch: {e}")
                    # Add back the pairs that failed due to exception
                    for pair in batch_pairs:
                        if pair not in unpredicted_pairs_accumulated:
                            unpredicted_pairs_accumulated.append(pair)
                    # Stop retrying if we keep failing
                    break
            
            # Store results
            doc_result.set_predicted_tlinks(doc_predicted_tlinks)
            doc_result.set_direct_predictions({(tl.source.format_str(), tl.target.format_str()): tl for tl in doc_predicted_tlinks})
            doc_result.set_predictions_responses(doc_predictions_responses)
            doc_result.set_running_time(doc_running_time)
            doc_result.set_num_iterations(batch_number)
            doc_result.compute_all()
            
            train_doc_results.append(doc_result)
            print(f"  ✅ Accuracy: {doc_result.accuracy:.3f} | F1: {doc_result.f1_macro:.3f} | Time: {doc_running_time:.2f}s")
            print(f"  Predicted {len(doc_predicted_tlinks)} tlinks with confidence scores")
            
        except Exception as e:
            print(f"❌ Error processing {doc_name}: {e}")
            traceback.print_exc()
            continue
    
    print(f"\n✅ Completed TRAIN set: {len(train_doc_results)}/{len(train_docs)} documents")
    
    # Process TEST set
    test_doc_results = []
    print("\n" + "="*80)
    print("Processing TEST set")
    print("="*80)
    
    test_docs_dict = {doc.name: doc for doc in test_docs}
    test_batch_examples = create_batch_examples(test_docs_dict, batch_size=batch_size)
    
    for doc_name in test_batch_examples.keys():
        print(f"\n--- Processing {doc_name} ---")
        doc = test_docs_dict[doc_name]
        doc_result = DocumentResult(
            doc=doc,
            model=model,
            batch_size=batch_size,
            optimized_path=None,
            save_dir_path=None,
            start_point=start_point
        )
        
        try:
            doc_data = doc.to_dspy_format(task="tlink", guidelines=guidelines)
            marked_text = doc_data.marked_text
            
            doc_predicted_tlinks = []
            doc_predictions_responses = {}
            doc_running_time = 0.0
            batch_number = 0
            
            # Track unpredicted pairs across batches
            unpredicted_pairs_accumulated = []
            
            for batch_example in test_batch_examples[doc_name]:
                batch_number += 1
                batch_start = time.time()
                
                batch_pairs = list(batch_example.entity_pairs)
                
                try:
                    pred_tlinks, run_data = predictor(
                        marked_text=marked_text,
                        entity_pairs=batch_pairs,
                        guidelines=guidelines
                    )
                    
                    doc_predicted_tlinks.extend(pred_tlinks)
                    doc_predictions_responses.update(run_data.get("predictions_responses", {}))
                    
                    # Track unpredicted pairs for processing after all batches
                    unpredicted_from_batch = run_data.get("unpredicted_pairs", [])
                    if unpredicted_from_batch:
                        # Add to accumulated unpredicted pairs (avoid duplicates)
                        for pair in unpredicted_from_batch:
                            if pair not in unpredicted_pairs_accumulated:
                                unpredicted_pairs_accumulated.append(pair)
                    
                    batch_time = time.time() - batch_start
                    doc_running_time += batch_time
                    print(f"  Batch {batch_number}/{len(test_batch_examples[doc_name])}: {len(pred_tlinks)} predicted, {len(unpredicted_from_batch)} unpredicted, time: {batch_time:.2f}s")
                    
                except Exception as e:
                    print(f"  ❌ Error processing batch {batch_number}: {e}")
                    # Add all pairs from this batch to unpredicted for retry
                    for pair in batch_pairs:
                        if pair not in unpredicted_pairs_accumulated:
                            unpredicted_pairs_accumulated.append(pair)
                    continue
            
            # Process remaining unpredicted pairs in additional batches
            print(f"  Processing {len(unpredicted_pairs_accumulated)} remaining unpredicted pairs...")
            while unpredicted_pairs_accumulated:
                batch_number += 1
                batch_start = time.time()
                # Take up to batch_size unpredicted pairs and remove them from the list
                batch_pairs = unpredicted_pairs_accumulated[:batch_size]
                unpredicted_pairs_accumulated = unpredicted_pairs_accumulated[batch_size:]
                
                try:
                    pred_tlinks, run_data = predictor(
                        marked_text=marked_text,
                        entity_pairs=batch_pairs,
                        guidelines=guidelines
                    )
                    
                    doc_predicted_tlinks.extend(pred_tlinks)
                    doc_predictions_responses.update(run_data.get("predictions_responses", {}))
                    
                    # Only add back pairs that were actually unpredicted
                    unpredicted_from_batch = run_data.get("unpredicted_pairs", [])
                    if unpredicted_from_batch:
                        for pair in unpredicted_from_batch:
                            if pair not in unpredicted_pairs_accumulated:
                                unpredicted_pairs_accumulated.append(pair)
                    
                    batch_time = time.time() - batch_start
                    doc_running_time += batch_time
                    print(f"  Retry batch {batch_number}: {len(pred_tlinks)} predicted, {len(unpredicted_from_batch)} unpredicted, time: {batch_time:.2f}s")
                    
                except Exception as e:
                    print(f"  ❌ Error processing retry batch: {e}")
                    # Add back the pairs that failed due to exception
                    for pair in batch_pairs:
                        if pair not in unpredicted_pairs_accumulated:
                            unpredicted_pairs_accumulated.append(pair)
                    # Stop retrying if we keep failing
                    break
            
            # Store results
            doc_result.set_predicted_tlinks(doc_predicted_tlinks)
            doc_result.set_direct_predictions({(tl.source.format_str(), tl.target.format_str()): tl for tl in doc_predicted_tlinks})
            doc_result.set_predictions_responses(doc_predictions_responses)
            doc_result.set_running_time(doc_running_time)
            doc_result.set_num_iterations(batch_number)
            doc_result.compute_all()
            
            test_doc_results.append(doc_result)
            print(f"  ✅ Accuracy: {doc_result.accuracy:.3f} | F1: {doc_result.f1_macro:.3f} | Time: {doc_running_time:.2f}s")
            print(f"  Predicted {len(doc_predicted_tlinks)} tlinks with confidence scores")
            
        except Exception as e:
            print(f"❌ Error processing {doc_name}: {e}")
            traceback.print_exc()
            continue
    
    print(f"\n✅ Completed TEST set: {len(test_doc_results)}/{len(test_docs)} documents")
    
    # Train calibrator
    print("\n" + "="*80)
    print("Training Isotonic Regression Calibrator")
    print("="*80)
    
    calibrator_path = os.path.join(save_dir, f"isotonic_calibrator_{model}.pkl")
    dashboard_path = os.path.join(save_dir, f"calibration_dashboard_{model}.html")
    os.makedirs(save_dir, exist_ok=True)
    
    calibration_metrics = calibrate_isotonic_from_train_test(
        train=train_doc_results,
        test=test_doc_results,
        n_bins=n_bins,
        ignore_gold_unknown=ignore_gold_unknown,
        save_model_path=calibrator_path,
        dashboard=dashboard,
        dashboard_path=dashboard_path if dashboard else None,
    )
    
    print(f"\n✅ Calibration complete!")
    print(f"   ECE improvement: {calibration_metrics['ece_raw']:.6f} -> {calibration_metrics['ece_calibrated']:.6f}")
    
    result = {
        "train_doc_results": train_doc_results,
        "test_doc_results": test_doc_results,
        "calibration_metrics": calibration_metrics,
        "calibrator_path": calibrator_path,
    }
    
    # Add dashboard path if it was created
    if dashboard and "dashboard_path" in calibration_metrics:
        result["dashboard_path"] = calibration_metrics["dashboard_path"]
    
    return result
