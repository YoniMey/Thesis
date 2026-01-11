import time
import traceback
import os
from datetime import datetime
from typing import Dict, Literal, Any, List
from tre.extraction.results import compute_confusion_matrix, compute_metrics_from_matrix, aggregate_confusion_matrices, ALL_RELATIONS, DocumentResult, ExperimentResults, IsolatedDocumentResult, IsolatedExperimentResults
from tre.extraction.dspy_tlinks import configure_dspy_llm, IterativeTLinkExtractor, BatchTLinkPredictor, BatchIsolationPredictor
from pathlib import Path
import pickle
import json
from tre.domain.entities import TLink, EventInstance
from tre.domain.temporal_relations import Relations

from tre.domain.document import Document
from tre.utils.data_utils import create_batch_examples
from collections import defaultdict
from tre.calibration.isotonic import calibrate_isotonic_from_train_test

# Narrative Time type mapping
NT_TYPE_TO_NAME = {
    0: "[B]",   # Bounded
    1: "[C]",   # Consecutive
    2: "{U}",   # Unbounded (open both)
    3: "[U}",   # Unbounded (closed start, open end)
    4: "{U]",   # Unbounded (open start, closed end)
    5: "[R>",   # Reference (start)
    6: "<R]"    # Reference (end)
}

def get_nt_type_name(event_type_code) -> str:
    """Convert narrative time event type code to readable name."""
    if event_type_code is None:
        return None
    if isinstance(event_type_code, str):
        # Already a name, return as-is
        return event_type_code
    return NT_TYPE_TO_NAME.get(event_type_code, None)

def load_nt_types_from_jsonl(jsonl_path: str = "data/TimebankNT/nt_format/tbd_a1_tml.jsonl") -> Dict[str, Dict[str, str]]:
    """
    Load narrative time types from the NT format JSONL file.

    Uses conversion_utils.get_events_and_timexes to properly map events to their types.

    Returns:
        Dict mapping doc_id -> {event_id: nt_type_name}
    """
    import sys
    sys.path.append('data/narrative_time')
    from conversion_utils import get_annotations, get_events_and_timexes

    annotations = get_annotations(jsonl_path)
    nt_types = {}

    for annotation in annotations:
        doc_id = annotation['id']
        # Use the same function as nt2tml to get the mapping
        events_and_timexes = get_events_and_timexes(annotation, corpus_offset=0)

        doc_nt_types = {}
        for eiid, entity_data in events_and_timexes.items():
            if not entity_data.get('is_timex', False):
                # It's an event
                event_id = entity_data.get('eid')
                event_type = entity_data.get('event_type')  # This is the string name like "[B]"
                if event_id and event_type:
                    doc_nt_types[event_id] = event_type

        nt_types[doc_id] = doc_nt_types

    return nt_types

def get_predictor(mode: Literal["closure", "pairs"] = "closure", optimized_path: str = None, start_point: bool = False, confidence_mode: bool = False, confidence_calibrator = None, confidence_threshold: float = 0.0):
    if mode == "closure":
        tlink_extractor = IterativeTLinkExtractor(start_point=start_point, confidence_mode=confidence_mode, confidence_calibrator=confidence_calibrator, confidence_threshold=confidence_threshold)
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


def run_tlinks_extraction(
    docs: List[Document],
    config: Dict = None,
    model: str = "GPT OSS 120B",
    batch_size: int = 50,
    optimized_path: str = None,
    save_dir_path: str = "results/tlinks_extraction_results",
    start_point: bool = False,
    name_tag: str = None,
    confidence_calibrator: Any = None,
    confidence_mode: bool = False,
    confidence_threshold: float = 0.0,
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
    
    success = configure_dspy_llm(model_label=model, openrouter_client=True)
    if not success:
        raise Exception(f"Failed to configure model: {model}")
    
    tlink_extractor = get_predictor(mode="closure", optimized_path=optimized_path, start_point=start_point, confidence_calibrator=confidence_calibrator, confidence_mode=confidence_mode, confidence_threshold=confidence_threshold)
    
  
    if start_point:
        with open("data/guidelines/start_points_guidelines.txt", "r") as f:
            guidelines = f.read()
    else:
        with open("data/guidelines/tlinks_guidelines.txt", "r") as f:
            guidelines = f.read()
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

def run_pairs_classification( # TODO needs to be modifyed (follow the run_tlinks_extraction)
    docs: List[Document],
    model: str = "GPT OSS 120B",
    batch_size: int = 50,
    optimized_path: str = None,
    save_dir_path: str = "results/pairs_classification_results",
    start_point: bool = False,
    name_tag: str = None,
    confidence_calibrator: Any = None,
    confidence_mode: bool = False,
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
    
    pairs_classifier = get_predictor(mode="pairs", optimized_path=optimized_path, start_point=start_point, confidence_calibrator=confidence_calibrator, confidence_mode=confidence_mode)
    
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
    mode: Literal["batch", "closure"] = "batch",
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
        mode: "batch" or "closure" (default: "batch"). "closure" uses ClosureTLinkExtractor.
    
    Returns:
        Dictionary containing:
            - train_doc_results: List of DocumentResult objects for train set
            - test_doc_results: List of DocumentResult objects for test set
            - calibration_metrics: Dict with ECE metrics (ece_raw, ece_calibrated)
            - calibrator_path: Path to saved calibrator model
    """
    print("\n" + "="*80)
    print(f"Running Isotonic Calibration ({mode} mode): {model} | BS={batch_size} | Train={len(train_docs)} | Test={len(test_docs)}")
    print("="*80)
    
    # Configure DSPy LLM
    success = configure_dspy_llm(model_label=model, openrouter_client=True)
    if not success:
        raise Exception(f"Failed to configure model: {model}")
    
    if mode == "batch":
        predictor = BatchTLinkPredictor(start_point=start_point)
    elif mode == "closure":
        predictor = IterativeTLinkExtractor(start_point=start_point, confidence_mode=True)
    else:
        raise ValueError(f"Invalid mode: {mode}")
    
    if start_point:
        with open("data/guidelines/start_points_guidelines.txt", "r") as f:
            guidelines = f.read()
    else:
        with open("data/guidelines/tlinks_guidelines.txt", "r") as f:
            guidelines = f.read()
    
    def process_docs(docs: List[Document], set_name: str) -> List[DocumentResult]:
        doc_results = []
        print("\n" + "="*80)
        print(f"Processing {set_name} set")
        print("="*80)
        
        # Pre-compute batches only for batch mode
        docs_dict = {doc.name: doc for doc in docs}
        if mode == "batch":
            batch_examples = create_batch_examples(docs_dict, batch_size=batch_size)
            doc_iterator = batch_examples.keys()
        else:
            doc_iterator = docs_dict.keys()
        
        for doc_name in doc_iterator:
            print(f"\n--- Processing {doc_name} ---")
            doc = docs_dict[doc_name]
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
                
                if mode == "closure":
                    start_time = time.time()
                    try:
                        # Closure extractor handles batching internally
                        # It expects a list of tuples for entity_pairs
                        entity_pairs = list(doc_data.entities_pairs)
                        
                        pred_tlinks, run_data = predictor(
                            marked_text=marked_text,
                            entities_pairs=entity_pairs,
                            guidelines=guidelines,
                            batch_size=batch_size
                        )
                        
                        doc_predicted_tlinks = pred_tlinks
                        doc_predictions_responses = run_data.get("predictions_responses", {})
                        doc_running_time = time.time() - start_time
                        batch_number = run_data.get("number_of_iterations", 0)
                        
                        # Set additional iterative metrics
                        doc_result.set_num_contradictions(run_data.get("contradiction_counter", 0))
                        doc_result.set_direct_predictions(run_data.get("direct_predictions", dict()))
                        doc_result.set_corrected_tlinks(run_data.get("all_corrected_tlinks", dict()))
                        doc_result.set_inferred_tlinks(run_data.get("inferred_tlinks", dict()))
                        
                        print(f"  Processed {len(pred_tlinks)} tlinks in {doc_running_time:.2f}s")
                        
                    except Exception as e:
                        print(f"  ❌ Error processing in closure mode: {e}")
                        traceback.print_exc()
                        continue
                        
                else: # mode == "batch"
                    # Track unpredicted pairs across batches
                    unpredicted_pairs_accumulated = []
                    
                    for batch_example in batch_examples[doc_name]:
                        batch_number += 1
                        print(f"Batch {batch_number}/{len(batch_examples[doc_name])}")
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
                            print(f"  Batch {batch_number}/{len(batch_examples[doc_name])}: {len(pred_tlinks)} predicted, {len(unpredicted_from_batch)} unpredicted, time: {batch_time:.2f}s")
                            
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
                if mode == "batch":
                    doc_result.set_direct_predictions({(tl.source.format_str(), tl.target.format_str()): tl for tl in doc_predicted_tlinks})
                doc_result.set_predictions_responses(doc_predictions_responses)
                doc_result.set_running_time(doc_running_time)
                doc_result.set_num_iterations(batch_number)
                doc_result.compute_all()
                
                doc_results.append(doc_result)
                print(f"  ✅ Accuracy: {doc_result.accuracy:.3f} | F1: {doc_result.f1_macro:.3f} | Time: {doc_running_time:.2f}s")
                print(f"  Predicted {len(doc_predicted_tlinks)} tlinks")
                
            except Exception as e:
                print(f"❌ Error processing {doc_name}: {e}")
                traceback.print_exc()
                continue
        
        print(f"\n✅ Completed {set_name} set: {len(doc_results)}/{len(docs)} documents")
        return doc_results

    train_doc_results = process_docs(train_docs, "TRAIN")
    test_doc_results = process_docs(test_docs, "TEST")
    
    # Train calibrator
    print("\n" + "="*80)
    print("Training Isotonic Regression Calibrator")
    print("="*80)
    
    calibrator_path = os.path.join(save_dir, f"isotonic_calibrator_{model}_{mode}.pkl")
    dashboard_path = os.path.join(save_dir, f"calibration_dashboard_{model}_{mode}.html")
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
    
    return result

def run_isolation_experiment(
    docs: List[Document],
    model: str = "GPT OSS 120B",
    batch_size: int = 10,
    isolation_threshold: float = 0.9,
    save_dir: str = "results/isolation_experiments",
    nt_jsonl_path: str = "data/TimebankNT/nt_format/tbd_a1_tml.jsonl",
) -> IsolatedExperimentResults:
    """
    Run isolation classification experiment.

    Args:
        docs: List of documents.
        model: Model name.
        batch_size: Batch size for classification.
        isolation_threshold: Threshold for ground truth isolation.
        save_dir: Directory to save results.
        nt_jsonl_path: Path to NT JSONL file for loading event types.

    Returns:
        IsolatedExperimentResults object with all metrics.
    """
    print("\n" + "="*80)
    print(f"Running Isolation Experiment: {model} | BS={batch_size} | Threshold={isolation_threshold}")
    print("="*80)

    success = configure_dspy_llm(model_label=model, openrouter_client=True)
    if not success:
        raise Exception(f"Failed to configure model: {model}")

    predictor = BatchIsolationPredictor()

    # Load NT types from JSONL
    print(f"Loading NT types from {nt_jsonl_path}...")
    nt_types = load_nt_types_from_jsonl(nt_jsonl_path)
    print(f"Loaded NT types for {len(nt_types)} documents")

    # Create experiment results object
    experiment_results = IsolatedExperimentResults(
        model=model,
        batch_size=batch_size,
        isolation_threshold=isolation_threshold,
        save_dir_path=save_dir,
        docs=docs
    )

    for doc in docs:
        print(f"\nProcessing {doc.name}...")

        # Create document result
        doc_result = IsolatedDocumentResult(
            doc=doc,
            model=model,
            batch_size=batch_size,
            isolation_threshold=isolation_threshold
        )
        doc_result.save_dir_path = save_dir

        # Identify ground truth isolated entities
        gt_isolated = doc.isolated_entities
        gt_isolated_ids = {e.format_str() for e in gt_isolated}

        # Prediction
        entities_to_predict = list(doc.entities)
        # sort for deterministic batching
        entities_to_predict.sort(key=lambda e: e.id)

        start_time = time.time()
        try:
            predictions = predictor(
                marked_text=doc.marked_text,
                entities=entities_to_predict,
                batch_size=batch_size
            )
        except Exception as e:
            print(f"Error processing {doc.name}: {e}")
            continue

        duration = time.time() - start_time
        doc_result.set_running_time(duration)

        # Build entity_predictions dict for IsolatedDocumentResult
        entity_predictions = {}

        # Get NT types for this document
        doc_nt_types = nt_types.get(doc.name, {})

        for entity in entities_to_predict:
            e_id = entity.format_str()
            is_gt_isolated = e_id in gt_isolated_ids

            # Get prediction
            pred_info = predictions.get(e_id, {})
            is_pred_isolated = pred_info.get("is_isolated", False)

            # Determine status
            if is_gt_isolated and is_pred_isolated:
                status = "TP"
            elif not is_gt_isolated and is_pred_isolated:
                status = "FP"
            elif is_gt_isolated and not is_pred_isolated:
                status = "FN"
            else:
                status = "TN"

            # Get nt_type for events
            nt_type = None
            if entity.__class__.__name__ == "Event":
                # entity.id is like "e123" - the key in doc_nt_types
                nt_type = doc_nt_types.get(entity.id, None)

            # Store prediction data
            entity_predictions[e_id] = {
                "entity_id": e_id,
                "entity_text": entity.text,
                "entity_type": entity.__class__.__name__,
                "offsets": [entity.offsets[0], entity.offsets[1]],
                "gt_isolated": is_gt_isolated,
                "pred_isolated": is_pred_isolated,
                "confidence_score": pred_info.get("confidence_score", 0.0),
                "explanation": pred_info.get("explanation", ""),
                "status": status,
                "nt_type": nt_type
            }

        # Set predictions and compute metrics using sklearn
        doc_result.set_entity_predictions(entity_predictions)
        doc_result.compute_all()

        # Print results
        print(f"  Acc: {doc_result.accuracy:.2f} | P: {doc_result.precision:.2f} | R: {doc_result.recall:.2f} | F1: {doc_result.f1:.2f} | TP:{doc_result.tp} FP:{doc_result.fp} FN:{doc_result.fn} TN:{doc_result.tn}")

        # Add to experiment
        experiment_results.add_doc_result(doc_result)

    # Compute aggregated metrics using sklearn
    experiment_results.compute_all()

    print("\n" + "="*80)
    print(f"Overall Results: Acc={experiment_results.accuracy:.3f} | P={experiment_results.precision:.3f} | R={experiment_results.recall:.3f} | F1={experiment_results.f1:.3f}")
    print(f"TP={experiment_results.tp} | FP={experiment_results.fp} | FN={experiment_results.fn} | TN={experiment_results.tn}")
    print("="*80)

    # Save pickle and JSON
    experiment_results.save_result_object()
    experiment_results.to_json(save=True, mode="isolated")

    return experiment_results
