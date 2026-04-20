import time
import traceback
import os
from datetime import datetime
from typing import Dict, Literal, Any, List, Optional, Set
from tre.extraction.results import compute_confusion_matrix, compute_metrics_from_matrix, aggregate_confusion_matrices, ALL_RELATIONS, DocumentResult, ExperimentResults, IsolatedDocumentResult, IsolatedExperimentResults
from tre.extraction.dspy_tlinks import configure_dspy_llm, IterativeTLinkExtractor, BatchTLinkPredictor, BatchIsolationPredictor
from pathlib import Path
import pickle
import json
from tre.domain.entities import TLink, EventInstance
from tre.domain.temporal_relations import Relations

from tre.domain.document import Document
from tre.domain.tlink_closure import TlinkClosure
from tre.utils.data_utils import create_batch_examples
from collections import defaultdict
from tre.calibration.isotonic import calibrate_isotonic_from_train_test

# Project root directory (1 level up from experiments/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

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

def load_nt_types_from_jsonl(jsonl_path: str = None) -> Dict[str, Dict[str, str]]:
    """
    Load narrative time types from the NT format JSONL file.

    Uses conversion_utils.get_events_and_timexes to properly map events to their types.

    Returns:
        Dict mapping doc_id -> {event_id: nt_type_name}
    """
    if jsonl_path is None:
        jsonl_path = str(PROJECT_ROOT / "data" / "raw" / "TimebankNT" / "nt_format" / "tbd_a1_tml.jsonl")
    import sys
    sys.path.append(str(PROJECT_ROOT / "data" / "raw" / "narrative_time"))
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

def get_predictor(mode: Literal["closure", "pairs"] = "closure", optimized_path: str = None, start_point: bool = False, conflict_resolution: Literal["accumulate", "confidence"] = "accumulate", confidence_calibrator = None, confidence_threshold: float = 0.0, batch_mode:Literal["connectivity", "proximity", "difficulty", "random"] = "connectivity", difficulty_scorer_factory=None, contradiction_solver: Literal["ilp", "ilp_confidence", "naive"] = "ilp"):
    if mode == "closure":
        tlink_extractor = IterativeTLinkExtractor(start_point=start_point, conflict_resolution=conflict_resolution, confidence_calibrator=confidence_calibrator, confidence_threshold=confidence_threshold, batch_mode=batch_mode, difficulty_scorer_factory=difficulty_scorer_factory, contradiction_solver=contradiction_solver)
        if optimized_path:
            optimized_predictor = BatchTLinkPredictor(start_point=start_point)
            optimized_predictor.load(optimized_path)
            tlink_extractor.classifier = optimized_predictor.classifier
    elif mode == "pairs":
        tlink_extractor = BatchTLinkPredictor(start_point=start_point, conflict_resolution=conflict_resolution, confidence_calibrator=confidence_calibrator, contradiction_solver=contradiction_solver)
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


def _reconcile_only_known_pairs(doc_result: DocumentResult, doc: Document, only_known_pairs: bool):
    """Bring a cached DocumentResult into line with the requested
    only_known_pairs setting. Cached pickles saved before this flag existed
    default to False. When the caller asks for True and the cache disagrees,
    re-filter gold_tlinks from the live document and recompute metrics."""
    cached_flag = bool(getattr(doc_result, "only_known_pairs", False))
    if cached_flag == only_known_pairs:
        return
    unfiltered = doc.tlink_closure.get_tlinks(relation_mode="all")
    doc_result.set_only_known_pairs(only_known_pairs, original_gold_tlinks=unfiltered)
    doc_result.compute_all()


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
    conflict_resolution: Literal["accumulate", "confidence"] = "accumulate",
    confidence_threshold: float = 0.0,
    batch_mode:Literal["connectivity", "proximity", "difficulty", "random"] = "connectivity",
    difficulty_scorer_factory=None,
    contradiction_solver: Literal["ilp", "ilp_confidence", "naive"] = "ilp",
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
        optimized_path = config.get("optimized", optimized_path)
        completed_docs = config.get("completed_docs", {})


    print("\n" + "="*80)
    print(f"Running tlinks extraction: {model} | BS={batch_size} | {'Optimized' if optimized_path else 'Unoptimized'}")
    print("="*80)

    # Create per-document cache directory
    doc_cache_dir = os.path.join(save_dir_path, "doc_cache")
    os.makedirs(doc_cache_dir, exist_ok=True)

    # Lazy model configuration — only configure if there are uncached docs
    model_configured = False
    tlink_extractor = None

    def _ensure_model_configured():
        nonlocal model_configured, tlink_extractor
        if model_configured:
            return
        success = configure_dspy_llm(model_label=model, openrouter_client=True)
        if not success:
            raise Exception(f"Failed to configure model: {model}")
        tlink_extractor = get_predictor(
            mode="closure",
            optimized_path=optimized_path,
            start_point=start_point,
            confidence_calibrator=confidence_calibrator,
            conflict_resolution=conflict_resolution,
            confidence_threshold=confidence_threshold,
            batch_mode=batch_mode,
            difficulty_scorer_factory=difficulty_scorer_factory,
            contradiction_solver=contradiction_solver,
        )
        model_configured = True

    if start_point:
        with open(PROJECT_ROOT / "data" / "guidelines" / "start_points_guidelines.txt", "r") as f:
            guidelines = f.read()
    else:
        with open(PROJECT_ROOT / "data" / "guidelines" / "tlinks_guidelines.txt", "r") as f:
            guidelines = f.read()
    experiment_results = ExperimentResults(model=model, batch_size=batch_size, optimized_path=optimized_path, save_dir_path=save_dir_path, docs=docs, start_point=start_point, name_tag=name_tag)
    for doc in docs:
        doc_name = doc.name
        safe_doc_name = doc_name.replace(" ", "_").replace("/", "_")
        doc_cache_path = os.path.join(doc_cache_dir, f"{safe_doc_name}.pkl")

        # Check per-document cache
        if os.path.exists(doc_cache_path):
            with open(doc_cache_path, "rb") as f:
                doc_result = pickle.load(f)
            experiment_results.add_doc_result(doc_result)
            print(f"\n--- {doc_name} — cached ---")
            continue

        # Need to run prediction — ensure model is configured
        _ensure_model_configured()

        doc_result = DocumentResult(doc=doc, model=model, batch_size=batch_size, optimized_path=optimized_path, save_dir_path=save_dir_path, start_point=start_point)

        print(f"\n--- Processing {doc_name} ---")

        try:
            doc_data = doc.to_dspy_format(task="tlink", guidelines=guidelines)

            start_time = time.time()
            predicted_tlinks, run_data = tlink_extractor(
                marked_text=doc_data.marked_text,
                entities_pairs=doc_data.entities_pairs,
                guidelines=guidelines,
                batch_size=batch_size,
                document=doc,
            )
            running_time = time.time() - start_time


            doc_result.set_predicted_tlinks(predicted_tlinks)
            doc_result.set_running_time(running_time)
            doc_result.set_num_iterations(run_data.get("number_of_iterations", 0))
            doc_result.set_num_contradictions(run_data.get("contradiction_counter", 0))
            doc_result.set_solver_iterations(run_data.get("solver_iterations", 0))
            doc_result.set_predictions_responses(run_data.get("predictions_responses", {}))
            doc_result.set_direct_predictions(run_data.get("direct_predictions", dict()))
            doc_result.set_corrected_tlinks(run_data.get("all_corrected_tlinks", dict()))
            doc_result.set_inferred_tlinks(run_data.get("inferred_tlinks", dict()))
            doc_result.set_running_time(run_data.get("running_time", 0.0))
            doc_result.set_token_usage(run_data.get("input_tokens", 0), run_data.get("output_tokens", 0))
            doc_result.compute_all()

            # Save per-document cache immediately
            with open(doc_cache_path, "wb") as f:
                pickle.dump(doc_result, f)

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
    confidence_calibrator: Any = None,
    conflict_resolution: Literal["accumulate", "confidence"] = "accumulate",
    solve_contradictions: bool = False,
    contradiction_solver: Literal["ilp", "ilp_confidence"] = "ilp",
    only_known_pairs: bool = False,
) -> Dict:
    """
    Run pairs classification for a given model and configuration.
    """
    print("\n" + "="*80)
    print(f"Running Pairs Classification: {len(docs)} docs | {model} | Pairs/Batch={batch_size} | {'Optimized' if optimized_path else 'Unoptimized'}")
    print("="*80)

    # Create per-document cache directory
    doc_cache_dir = os.path.join(save_dir_path, "doc_cache")
    os.makedirs(doc_cache_dir, exist_ok=True)
    closure_cache_dir = os.path.join(save_dir_path, "doc_cache_closure") if solve_contradictions else None
    if closure_cache_dir:
        os.makedirs(closure_cache_dir, exist_ok=True)

    # Lazy model configuration — only configure if there are uncached docs
    model_configured = False
    pairs_classifier = None

    def _ensure_model_configured():
        nonlocal model_configured, pairs_classifier
        if model_configured:
            return
        success = configure_dspy_llm(model_label=model, openrouter_client=True)
        if not success:
            raise Exception(f"Failed to configure model: {model}")
        pairs_classifier = get_predictor(mode="pairs", optimized_path=optimized_path, start_point=start_point, confidence_calibrator=confidence_calibrator, conflict_resolution=conflict_resolution, contradiction_solver=contradiction_solver)
        model_configured = True

    if start_point:
        guidelines_path = PROJECT_ROOT / "data" / "guidelines" / "start_points_guidelines.txt" ## GUIDELINES PATH
        with open(guidelines_path, "r") as f: ## GUIDELINES PATH
            guidelines = f.read()
            print(guidelines_path)
    else:
        with open(PROJECT_ROOT / "data" / "guidelines" / "tlinks_guidelines.txt", "r") as f:
            guidelines = f.read()

    docs_dict = {doc.name: doc for doc in docs}
    batch_examples = create_batch_examples(docs_dict, batch_size=batch_size, only_known_pairs=only_known_pairs)
    num_examples = sum(len(batches) for batches in batch_examples.values())
    pairs_name_tag = f"{name_tag}_pairs" if name_tag else "pairs"
    pairs_experiment_results = ExperimentResults(model=model, batch_size=batch_size, optimized_path=optimized_path, save_dir_path=save_dir_path, docs=docs, name_tag=pairs_name_tag, start_point=start_point, only_known_pairs=only_known_pairs)
    if solve_contradictions:
        closure_name_tag = f"{name_tag}_pairs_closure" if name_tag else "pairs_closure"
        closure_experiment_results = ExperimentResults(model=model, batch_size=batch_size, optimized_path=optimized_path, save_dir_path=save_dir_path, docs=docs, name_tag=closure_name_tag, start_point=start_point, only_known_pairs=only_known_pairs)

    print(f"Total examples: {num_examples} across {len(docs)} documents")
    for doc_name in batch_examples.keys():
        safe_doc_name = doc_name.replace(" ", "_").replace("/", "_")
        doc_cache_path = os.path.join(doc_cache_dir, f"{safe_doc_name}.pkl")
        closure_cache_path = os.path.join(closure_cache_dir, f"{safe_doc_name}.pkl") if closure_cache_dir else None

        # Check per-document cache
        if os.path.exists(doc_cache_path):
            pairs_cached = True
            with open(doc_cache_path, "rb") as f:
                doc_result = pickle.load(f)
            _reconcile_only_known_pairs(doc_result, docs_dict[doc_name], only_known_pairs)
            pairs_experiment_results.add_doc_result(doc_result)

            if solve_contradictions and closure_cache_path and os.path.exists(closure_cache_path):
                with open(closure_cache_path, "rb") as f:
                    closure_doc_result = pickle.load(f)
                _reconcile_only_known_pairs(closure_doc_result, docs_dict[doc_name], only_known_pairs)
                closure_experiment_results.add_doc_result(closure_doc_result)
                print(f"\n--- {doc_name} — cached ---")
                continue
            elif not solve_contradictions:
                print(f"\n--- {doc_name} — cached ---")
                continue

        # Need to run prediction — ensure model is configured
        _ensure_model_configured()

        print(f"Processing {doc_name}")
        doc_result = DocumentResult(doc=docs_dict[doc_name], model=model, batch_size=batch_size, optimized_path=optimized_path, save_dir_path=save_dir_path, start_point=start_point, only_known_pairs=only_known_pairs)
        doc_predicted_tlinks = list()
        doc_predictions_responses = dict()
        doc_running_time = 0.0
        doc_input_tokens = 0
        doc_output_tokens = 0
        batch_number = 0
        for idx, example in enumerate(batch_examples[doc_name]):
            batch_number += 1
            batch_start = time.time()
            try:
                pred_tlinks, run_data = pairs_classifier(
                    marked_text=example.marked_text,
                    entity_pairs=example.entity_pairs,
                    guidelines=guidelines
                )
                doc_predicted_tlinks.extend(pred_tlinks)
                doc_predictions_responses.update(run_data.get("predictions_responses", {}))
                doc_input_tokens += run_data.get("input_tokens", 0)
                doc_output_tokens += run_data.get("output_tokens", 0)
                batch_time = time.time() - batch_start
                doc_running_time += batch_time
                print(f"Batch {batch_number}/{len(batch_examples[doc_name])}: time: {batch_time:.2f}s")

            except Exception as e:
                print(f"❌ Error processing {example.batch_id}: {e}")
                continue

        # Build closure for contradiction detection (always, regardless of solve_contradictions)
        doc = docs_dict[doc_name]
        closure = TlinkClosure(entities=doc.entities, start_point=start_point, conflict_resolution=conflict_resolution, confidence_calibrator=confidence_calibrator)
        closure.reset_contradiction(mode="before")
        closure.update_tlinks(doc_predicted_tlinks, mode="add", skip_contradiction=True)
        closure.reset_contradiction(mode="after")
        num_contradictions = len(closure.contradiction_pairs)

        # Build direct_predictions dict keyed by (source_str, target_str)
        direct_predictions = {
            (tlink.source.format_str(), tlink.target.format_str()): tlink
            for tlink in doc_predicted_tlinks
        }

        # Pre-closure DocumentResult (raw predictions + contradiction count)
        doc_result.set_predicted_tlinks(doc_predicted_tlinks)
        doc_result.set_direct_predictions(direct_predictions)
        doc_result.set_predictions_responses(doc_predictions_responses)
        doc_result.set_running_time(doc_running_time)
        doc_result.set_num_iterations(len(batch_examples[doc_name]))
        doc_result.set_num_contradictions(num_contradictions)
        doc_result.set_token_usage(doc_input_tokens, doc_output_tokens)
        doc_result.compute_all()
        # Save per-document cache immediately
        with open(doc_cache_path, "wb") as f:
            pickle.dump(doc_result, f)
        pairs_experiment_results.add_doc_result(doc_result)

        # Post-closure DocumentResult (after contradiction resolution)
        if solve_contradictions:
            corrected_tlinks = closure.solve_contradictions(method=contradiction_solver)
            if corrected_tlinks:
                closure.reset_contradiction(mode="before")
                closure.update_tlinks(corrected_tlinks, mode="contradiction_correction", skip_contradiction=True)
                closure.reset_contradiction(mode="after", known_tlinks=corrected_tlinks)

            # Collect all tlinks from closure after resolution
            all_closure_tlinks = list(closure.all_tlinks.values())

            # Inferred = closure tlinks that were not direct LLM predictions
            inferred_tlinks = {
                (tlink.source.format_str(), tlink.target.format_str()): tlink
                for tlink in all_closure_tlinks
                if (tlink.source.format_str(), tlink.target.format_str()) not in direct_predictions
            }

            # Corrected = tlinks whose relation was changed by the resolver
            corrected_tlinks_dict = {
                (tlink.source.format_str(), tlink.target.format_str()): tlink
                for tlink in corrected_tlinks
            }

            closure_doc_result = DocumentResult(doc=docs_dict[doc_name], model=model, batch_size=batch_size, optimized_path=optimized_path, save_dir_path=save_dir_path, start_point=start_point, only_known_pairs=only_known_pairs)
            closure_doc_result.set_predicted_tlinks(all_closure_tlinks)
            closure_doc_result.set_direct_predictions(direct_predictions)
            closure_doc_result.set_corrected_tlinks(corrected_tlinks_dict)
            closure_doc_result.set_inferred_tlinks(inferred_tlinks)
            closure_doc_result.set_predictions_responses(doc_predictions_responses)
            closure_doc_result.set_running_time(doc_running_time)
            closure_doc_result.set_num_iterations(len(batch_examples[doc_name]))
            closure_doc_result.set_num_contradictions(num_contradictions)
            closure_doc_result.set_token_usage(doc_input_tokens, doc_output_tokens)
            closure_doc_result.compute_all()
            # Save per-document closure cache immediately
            if closure_cache_path:
                with open(closure_cache_path, "wb") as f:
                    pickle.dump(closure_doc_result, f)
            closure_experiment_results.add_doc_result(closure_doc_result)

    # Save and return results
    json_mode = "start_point_pairs" if start_point else "pairs"
    pairs_experiment_results.compute_all()
    pairs_experiment_results.save_result_object()
    pairs_experiment_results.to_json(save=True, mode=json_mode)

    if solve_contradictions:
        closure_experiment_results.compute_all()
        closure_experiment_results.save_result_object()
        closure_experiment_results.to_json(save=True, mode=json_mode)
        return {"pairs_results": pairs_experiment_results, "closure_results": closure_experiment_results}

    return pairs_experiment_results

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
    max_batches_per_doc: int = None,
    skip_existing: bool = True,
    runs_save_dir: str = "results/calibration_runs",
) -> Dict[str, Any]:
    """
    Run predictions on train/test sets and train an Isotonic Regression calibrator.

    Supports per-document caching for resumable runs. Each DocumentResult is saved
    immediately after processing, so interrupted runs can be resumed without re-running
    completed documents.

    Args:
        train_docs: List of Document objects for training
        test_docs: List of Document objects for testing
        model: Model identifier (default: "GPT OSS 120B")
        batch_size: Batch size for entity pairs (default: 50)
        save_dir: Directory to save the calibrator model (default: "BaseLine")
        start_point: Whether to use start-point mode (default: False)
        n_bins: Number of bins for ECE calculation (default: 10)
        ignore_gold_unknown: If True, exclude gold UNKNOWN examples (default: False)
        dashboard: If True, save dashboard HTML (default: True)
        mode: "batch" or "closure" (default: "batch"). "closure" uses IterativeTLinkExtractor.
        max_batches_per_doc: Limit batches per doc in batch mode (default: None = all).
            Ignored in closure mode.
        skip_existing: If True, skip if calibrator file already exists (default: True).

    Returns:
        Dictionary with train/test ExperimentResults, calibration metrics, and paths.
        Returns None if skipped due to skip_existing.
    """
    # Check if calibrator already exists
    calibrator_path = os.path.join(save_dir, f"isotonic_calibrator_{model}_{mode}.pkl")
    if skip_existing and os.path.exists(calibrator_path):
        print(f"\n⏭️  Skipping {model} ({mode}): calibrator already exists at {calibrator_path}")
        return None

    print("\n" + "="*80)
    print(f"Running Isotonic Calibration ({mode} mode): {model} | BS={batch_size} | Train={len(train_docs)} | Test={len(test_docs)}")
    if mode == "batch" and max_batches_per_doc is not None:
        print(f"  Batch subsetting: max {max_batches_per_doc} batches/doc (~{max_batches_per_doc * batch_size} pairs)")
    print("="*80)

    # Create save directories for train and test results
    train_save_dir = os.path.join(runs_save_dir, f"{model}_{mode}", "train")
    test_save_dir = os.path.join(runs_save_dir, f"{model}_{mode}", "test")
    os.makedirs(train_save_dir, exist_ok=True)
    os.makedirs(test_save_dir, exist_ok=True)

    # Configure DSPy LLM (deferred until we know there's work to do)
    model_configured = False
    predictor = None

    if mode not in ("batch", "closure"):
        raise ValueError(f"Invalid mode: {mode}")

    if start_point:
        with open(PROJECT_ROOT / "data" / "guidelines" / "start_points_guidelines.txt", "r") as f:
            guidelines = f.read()
    else:
        with open(PROJECT_ROOT / "data" / "guidelines" / "tlinks_guidelines.txt", "r") as f:
            guidelines = f.read()

    def _ensure_model_configured():
        """Lazily configure the LLM and predictor only when needed."""
        nonlocal model_configured, predictor
        if model_configured:
            return
        success = configure_dspy_llm(model_label=model, openrouter_client=True)
        if not success:
            raise Exception(f"Failed to configure model: {model}")
        if mode == "batch":
            predictor = BatchTLinkPredictor(start_point=start_point)
        else:
            predictor = IterativeTLinkExtractor(start_point=start_point, conflict_resolution="confidence")
        model_configured = True

    def process_docs(docs: List[Document], set_name: str, doc_save_dir: str) -> List[DocumentResult]:
        doc_results = []

        # Pre-compute batches only for batch mode
        docs_dict = {doc.name: doc for doc in docs}
        if mode == "batch":
            batch_examples = create_batch_examples(docs_dict, batch_size=batch_size, max_batches_per_doc=max_batches_per_doc or float('inf'))
            doc_iterator = list(batch_examples.keys())
        else:
            doc_iterator = list(docs_dict.keys())

        total_docs = len(doc_iterator)
        print(f"\n[{model} | {mode} | {set_name}] Starting — {total_docs} documents")

        for doc_idx, doc_name in enumerate(doc_iterator, 1):
            doc = docs_dict[doc_name]

            # --- Per-document cache check ---
            safe_doc_name = doc_name.replace(" ", "_").replace("/", "_")
            doc_cache_path = os.path.join(doc_save_dir, f"{safe_doc_name}.pkl")
            if os.path.exists(doc_cache_path):
                with open(doc_cache_path, "rb") as f:
                    doc_result = pickle.load(f)
                doc_results.append(doc_result)
                print(f"  Doc {doc_idx}/{total_docs} ({doc_name}) — cached")
                continue

            # --- Need to run prediction — ensure model is configured ---
            _ensure_model_configured()

            print(f"  Doc {doc_idx}/{total_docs} ({doc_name})")
            doc_result = DocumentResult(
                doc=doc,
                model=model,
                batch_size=batch_size,
                optimized_path=None,
                save_dir_path=doc_save_dir,
                start_point=start_point
            )

            try:
                doc_data = doc.to_dspy_format(task="tlink", guidelines=guidelines)
                marked_text = doc_data.marked_text

                doc_predicted_tlinks = []
                doc_predictions_responses = {}
                doc_running_time = 0.0
                doc_input_tokens = 0
                doc_output_tokens = 0
                batch_number = 0

                if mode == "closure":
                    start_time = time.time()
                    try:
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
                        doc_input_tokens = run_data.get("input_tokens", 0)
                        doc_output_tokens = run_data.get("output_tokens", 0)

                        doc_result.set_num_contradictions(run_data.get("contradiction_counter", 0))
                        doc_result.set_direct_predictions(run_data.get("direct_predictions", dict()))
                        doc_result.set_corrected_tlinks(run_data.get("all_corrected_tlinks", dict()))
                        doc_result.set_inferred_tlinks(run_data.get("inferred_tlinks", dict()))

                    except Exception as e:
                        print(f"    ERROR: {e}")
                        traceback.print_exc()
                        continue

                else: # mode == "batch"
                    unpredicted_pairs_accumulated = []

                    doc_batches = batch_examples[doc_name]
                    total_batches = len(doc_batches)

                    for batch_example in doc_batches:
                        batch_number += 1
                        print(f"    Batch {batch_number}/{total_batches}")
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
                            doc_input_tokens += run_data.get("input_tokens", 0)
                            doc_output_tokens += run_data.get("output_tokens", 0)

                            unpredicted_from_batch = run_data.get("unpredicted_pairs", [])
                            if unpredicted_from_batch:
                                for pair in unpredicted_from_batch:
                                    if pair not in unpredicted_pairs_accumulated:
                                        unpredicted_pairs_accumulated.append(pair)

                            batch_time = time.time() - batch_start
                            doc_running_time += batch_time

                        except Exception as e:
                            print(f"    Batch {batch_number}/{total_batches} ERROR: {e}")
                            for pair in batch_pairs:
                                if pair not in unpredicted_pairs_accumulated:
                                    unpredicted_pairs_accumulated.append(pair)
                            continue

                    # Process remaining unpredicted pairs in additional batches
                    while unpredicted_pairs_accumulated:
                        batch_number += 1
                        print(f"    Retry batch {batch_number}")
                        batch_start = time.time()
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
                            doc_input_tokens += run_data.get("input_tokens", 0)
                            doc_output_tokens += run_data.get("output_tokens", 0)

                            unpredicted_from_batch = run_data.get("unpredicted_pairs", [])
                            if unpredicted_from_batch:
                                for pair in unpredicted_from_batch:
                                    if pair not in unpredicted_pairs_accumulated:
                                        unpredicted_pairs_accumulated.append(pair)

                            batch_time = time.time() - batch_start
                            doc_running_time += batch_time

                        except Exception as e:
                            print(f"    Retry batch {batch_number} ERROR: {e}")
                            for pair in batch_pairs:
                                if pair not in unpredicted_pairs_accumulated:
                                    unpredicted_pairs_accumulated.append(pair)
                            break

                # Store results
                doc_result.set_predicted_tlinks(doc_predicted_tlinks)
                if mode == "batch":
                    doc_result.set_direct_predictions({(tl.source.format_str(), tl.target.format_str()): tl for tl in doc_predicted_tlinks})
                doc_result.set_predictions_responses(doc_predictions_responses)
                doc_result.set_running_time(doc_running_time)
                doc_result.set_num_iterations(batch_number)
                doc_result.set_token_usage(doc_input_tokens, doc_output_tokens)
                # doc_result.compute_all()

                # Save per-doc cache immediately
                with open(doc_cache_path, "wb") as f:
                    pickle.dump(doc_result, f)

                doc_results.append(doc_result)

            except Exception as e:
                print(f"    ERROR: {e}")
                traceback.print_exc()
                continue

        print(f"[{model} | {mode} | {set_name}] Done — {len(doc_results)}/{total_docs} documents")
        return doc_results

    train_doc_results = process_docs(train_docs, "TRAIN", train_save_dir)
    test_doc_results = process_docs(test_docs, "TEST", test_save_dir)

    # Build and save ExperimentResults for train set
    train_experiment = ExperimentResults(
        model=model, batch_size=batch_size, optimized_path=None,
        save_dir_path=train_save_dir, docs=train_docs,
        start_point=start_point, name_tag=f"calibration_train_{mode}",
    )
    for dr in train_doc_results:
        dr.save_dir_path = train_save_dir
        train_experiment.add_doc_result(dr)
    train_experiment.compute_all()
    train_experiment.save_result_object()
    json_mode = "start_point_closure" if start_point else ("closure" if mode == "closure" else "pairs")
    train_experiment.to_json(save=True, mode=json_mode)
    print(f"  Train results saved to: {train_save_dir}")

    # Build and save ExperimentResults for test set
    test_experiment = ExperimentResults(
        model=model, batch_size=batch_size, optimized_path=None,
        save_dir_path=test_save_dir, docs=test_docs,
        start_point=start_point, name_tag=f"calibration_test_{mode}",
    )
    for dr in test_doc_results:
        dr.save_dir_path = test_save_dir
        test_experiment.add_doc_result(dr)
    test_experiment.compute_all()
    test_experiment.save_result_object()
    test_experiment.to_json(save=True, mode=json_mode)
    print(f"  Test results saved to: {test_save_dir}")

    # Train calibrator
    print("\n" + "="*80)
    print("Training Isotonic Regression Calibrator")
    print("="*80)

    dashboard_path = os.path.join(save_dir, f"calibration_dashboard_{model}_{mode}.html")
    os.makedirs(save_dir, exist_ok=True)

    # Use predicted_tlinks for both modes:
    # - closure: includes inferred links with propagated confidence
    # - batch: all predictions are direct, so predicted_tlinks == direct_predictions
    calibration_subset = "predicted_tlinks"

    calibration_metrics = calibrate_isotonic_from_train_test(
        train=train_doc_results,
        test=test_doc_results,
        n_bins=n_bins,
        ignore_gold_unknown=ignore_gold_unknown,
        save_model_path=calibrator_path,
        dashboard=dashboard,
        dashboard_path=dashboard_path if dashboard else None,
        subset=calibration_subset,
    )

    print(f"\n✅ Calibration complete!")
    print(f"   ECE improvement: {calibration_metrics['ece_raw']:.6f} -> {calibration_metrics['ece_calibrated']:.6f}")

    result = {
        "train_experiment": train_experiment,
        "test_experiment": test_experiment,
        "train_doc_results": train_doc_results,
        "test_doc_results": test_doc_results,
        "calibration_metrics": calibration_metrics,
        "calibrator_path": calibrator_path,
    }

    if dashboard and "dashboard_path" in calibration_metrics:
        result["dashboard_path"] = calibration_metrics["dashboard_path"]

    return result

def run_isolation_experiment(
    docs: List[Document],
    model: str = "GPT OSS 120B",
    batch_size: int = 10,
    isolation_threshold: float = 0.9,
    save_dir: str = "results/isolation_experiments",
    nt_jsonl_path: str = None,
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
    if nt_jsonl_path is None:
        nt_jsonl_path = str(PROJECT_ROOT / "data" / "raw" / "TimebankNT" / "nt_format" / "tbd_a1_tml.jsonl")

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
                "offsets": [entity.offsets[0], entity.offsets[1]] if entity.offsets else None,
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


def run_conflict_resolution_comparison(
    docs: List[Document],
    model: str = "GPT OSS 120B",
    batch_size: int = 50,
    confidence_calibrator: Any = None,
    save_dir_path: str = "results/exp3_conflict_resolution",
    start_point: bool = False,
    optimized_path: str = None,
) -> Dict[str, ExperimentResults]:
    """
    Exp 3: Compare conflict resolution strategies.

    Runs tlinks extraction with batch_mode="random" (to isolate the conflict
    resolution effect) across three variants:
      - "ilp": contradiction_solver="ilp", conflict_resolution="accumulate"
      - "ilp_confidence": contradiction_solver="ilp_confidence", conflict_resolution="accumulate"
      - "confidence": contradiction_solver="ilp", conflict_resolution="confidence"

    Returns:
        Dict mapping variant name to its ExperimentResults.
    """
    variants = [
        {"key": "ilp",            "contradiction_solver": "ilp",            "conflict_resolution": "accumulate"},
        {"key": "ilp_confidence", "contradiction_solver": "ilp_confidence", "conflict_resolution": "accumulate"},
        {"key": "confidence",     "contradiction_solver": "ilp",            "conflict_resolution": "confidence"},
    ]

    results = {}
    for v in variants:
        variant_dir = os.path.join(save_dir_path, v["key"])
        print(f"\n{'#'*80}")
        print(f"# Exp 3 variant: {v['key']}")
        print(f"{'#'*80}")
        results[v["key"]] = run_tlinks_extraction(
            docs=docs,
            model=model,
            batch_size=batch_size,
            batch_mode="random",
            contradiction_solver=v["contradiction_solver"],
            conflict_resolution=v["conflict_resolution"],
            confidence_calibrator=confidence_calibrator,
            name_tag=f"exp3_{v['key']}",
            save_dir_path=variant_dir,
            start_point=start_point,
            optimized_path=optimized_path,
        )
    return results


def run_batch_mode_comparison(
    docs: List[Document],
    model: str = "GPT OSS 120B",
    batch_size: int = 50,
    contradiction_solver: Literal["ilp", "ilp_confidence", "naive"] = "ilp",
    conflict_resolution: Literal["accumulate", "confidence"] = "accumulate",
    confidence_calibrator: Any = None,
    difficulty_scorer_factory=None,
    save_dir_path: str = "results/exp6_batch_mode",
    start_point: bool = False,
    optimized_path: str = None,
) -> Dict[str, ExperimentResults]:
    """
    Exp 6: Compare batch ordering modes.

    Runs tlinks extraction with the best conflict resolution config (from Exp 3)
    across three batch modes: proximity, difficulty, connectivity.
    Confidence threshold is fixed at 0.0 (no threshold filtering).

    Args:
        contradiction_solver: Best solver from Exp 3.
        conflict_resolution: Best conflict resolution from Exp 3.
        confidence_calibrator: Calibrator (passed through for conflict resolution that uses it).
        difficulty_scorer_factory: Factory for creating per-document DifficultyStrategy.
            Required for the "difficulty" batch mode variant.

    Returns:
        Dict mapping batch mode name to its ExperimentResults.
    """
    batch_modes = ["proximity", "difficulty", "connectivity"]

    results = {}
    for bm in batch_modes:
        variant_dir = os.path.join(save_dir_path, bm)
        print(f"\n{'#'*80}")
        print(f"# Exp 6 variant: batch_mode={bm}")
        print(f"{'#'*80}")
        results[bm] = run_tlinks_extraction(
            docs=docs,
            model=model,
            batch_size=batch_size,
            batch_mode=bm,
            contradiction_solver=contradiction_solver,
            conflict_resolution=conflict_resolution,
            confidence_calibrator=confidence_calibrator,
            confidence_threshold=0.0,
            difficulty_scorer_factory=difficulty_scorer_factory if bm == "difficulty" else None,
            name_tag=f"exp6_{bm}",
            save_dir_path=variant_dir,
            start_point=start_point,
            optimized_path=optimized_path,
        )
    return results


def run_threshold_sweep(
    docs: List[Document],
    model: str = "GPT OSS 120B",
    batch_size: int = 50,
    batch_mode: Literal["connectivity", "proximity", "difficulty", "random"] = "connectivity",
    contradiction_solver: Literal["ilp", "ilp_confidence", "naive"] = "ilp",
    conflict_resolution: Literal["accumulate", "confidence"] = "accumulate",
    confidence_calibrator: Any = None,
    thresholds: List[float] = None,
    difficulty_scorer_factory=None,
    save_dir_path: str = "results/exp7_threshold_sweep",
    start_point: bool = False,
    optimized_path: str = None,
) -> Dict[str, ExperimentResults]:
    """
    Exp 7: Sweep confidence thresholds.

    Runs tlinks extraction with the best batch_mode (from Exp 6) and best
    conflict resolution (from Exp 3), varying confidence_threshold.

    Args:
        batch_mode: Best batch mode from Exp 6.
        contradiction_solver: Best solver from Exp 3.
        conflict_resolution: Best conflict resolution from Exp 3.
        confidence_calibrator: Calibrator for confidence scores.
        thresholds: List of threshold values to sweep (default [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]).
        difficulty_scorer_factory: Passed through if batch_mode="difficulty".

    Returns:
        Dict mapping threshold string (e.g. "0.0", "0.3") to its ExperimentResults.
    """
    if thresholds is None:
        thresholds = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    results = {}
    for thresh in thresholds:
        thresh_key = f"{thresh:.1f}"
        variant_dir = os.path.join(save_dir_path, f"thresh_{thresh_key}")
        print(f"\n{'#'*80}")
        print(f"# Exp 7 variant: confidence_threshold={thresh_key}")
        print(f"{'#'*80}")
        results[thresh_key] = run_tlinks_extraction(
            docs=docs,
            model=model,
            batch_size=batch_size,
            batch_mode=batch_mode,
            contradiction_solver=contradiction_solver,
            conflict_resolution=conflict_resolution,
            confidence_calibrator=confidence_calibrator,
            confidence_threshold=thresh,
            difficulty_scorer_factory=difficulty_scorer_factory,
            name_tag=f"exp7_thresh_{thresh_key}",
            save_dir_path=variant_dir,
            start_point=start_point,
            optimized_path=optimized_path,
        )
    return results


def run_baseline_experiments(
    documents_to_run: Dict[str, List[Document]],
    models: List[str],
    batch_size: int = 50,
    start_point: bool = False,
    contradiction_solver: Literal["ilp", "ilp_confidence", "naive"] = "ilp",
    conflict_resolution: Literal["accumulate", "confidence"] = "accumulate",
    confidence_calibrator: Any = None,
    save_dir_path: str = "results/exp4_baseline_pairs",
    optimized_path: str = None,
    only_known_pairs_datasets: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Exp 4: Baseline pairs prediction with post-hoc conflict resolution.

    Runs pairs prediction for each model × document set combination. Each run
    produces both raw pairs results (pre-closure) and post-hoc closure results
    in a single LLM pass.

    Args:
        documents_to_run: Dict mapping dataset name to list of documents,
            e.g. {"test": test_docs, "matres": matres_docs, "val": val_docs}
        models: List of model names, e.g. ["GPT OSS 120B", "DeepSeek V3.2"]

    Returns:
        Dict with keys "{safe_model}_{doc_set}" mapping to
        {"pairs_results": ExperimentResults, "closure_results": ExperimentResults}
    """
    results = {}

    if only_known_pairs_datasets is None:
        only_known_pairs_datasets = set()

    for model in models:
        safe_model = get_safe_model_name(model)
        for doc_set_name, docs in documents_to_run.items():
            key = f"{safe_model}_{doc_set_name}"
            variant_dir = os.path.join(save_dir_path, key)
            use_only_known = doc_set_name in only_known_pairs_datasets
            print(f"\n{'#'*80}")
            print(f"# Exp 4: Pairs + Post-hoc Closure — {model} on {doc_set_name} (only_known_pairs={use_only_known})")
            print(f"{'#'*80}")
            results[key] = run_pairs_classification(
                docs=docs,
                model=model,
                batch_size=batch_size,
                save_dir_path=variant_dir,
                start_point=start_point,
                name_tag=f"exp4_{safe_model}_{doc_set_name}",
                solve_contradictions=True,
                contradiction_solver=contradiction_solver,
                confidence_calibrator=confidence_calibrator if conflict_resolution == "confidence" else None,
                conflict_resolution=conflict_resolution,
                optimized_path=optimized_path,
                only_known_pairs=use_only_known,
            )

    # --- Summary ---
    print("\n" + "="*80)
    print("EXP 4 RESULTS — Baseline Pairs Prediction")
    print("="*80)
    print(f"{'Variant':<45} {'Mode':<10} {'F1-macro':>10} {'F1-micro':>10} {'Accuracy':>10}")
    print("-"*85)
    for key, r in results.items():
        pairs_r = r["pairs_results"]
        closure_r = r["closure_results"]
        print(f"{key:<45} {'pairs':<10} {pairs_r.f1_macro:>10.4f} {pairs_r.f1_micro:>10.4f} {pairs_r.accuracy:>10.4f}")
        print(f"{key:<45} {'closure':<10} {closure_r.f1_macro:>10.4f} {closure_r.f1_micro:>10.4f} {closure_r.accuracy:>10.4f}")

    return results


def run_ablation_study(
    docs: List[Document],
    model: str = "GPT OSS 120B",
    batch_size: int = 50,
    batch_mode: Literal["connectivity", "proximity", "difficulty", "random"] = "connectivity",
    contradiction_solver: Literal["ilp", "ilp_confidence", "naive"] = "ilp",
    conflict_resolution: Literal["accumulate", "confidence"] = "accumulate",
    confidence_calibrator: Any = None,
    confidence_threshold: float = 0.0,
    difficulty_scorer_factory=None,
    exp8_results: "ExperimentResults" = None,
    save_dir_path: str = "results/exp9_ablation",
    start_point: bool = False,
    optimized_path: str = None,
) -> Dict[str, ExperimentResults]:
    """
    Exp 9: Ablation study — isolate each component's contribution.

    Each variant degrades one component from the best Exp 8 config to its
    simplest form. Variant E (full pipeline) reuses exp8_results if provided.

    Variants:
        A (random_batching):  batch_mode="random", rest = best
        B (naive_conflict):   contradiction_solver="naive", rest = best
        C (raw_confidence):   confidence_calibrator=None, confidence_threshold=0.0, rest = best
        D (no_threshold):     confidence_threshold=0.0, rest = best
        E (full_pipeline):    all best (reuse exp8_results if provided)

    Returns:
        Dict mapping variant name to its ExperimentResults.
    """
    variants = [
        {
            "key": "random_batching",
            "batch_mode": "random",
            "contradiction_solver": contradiction_solver,
            "conflict_resolution": conflict_resolution,
            "confidence_calibrator": confidence_calibrator,
            "confidence_threshold": confidence_threshold,
            "difficulty_scorer_factory": None,
        },
        {
            "key": "naive_conflict",
            "batch_mode": batch_mode,
            "contradiction_solver": "naive",
            "conflict_resolution": conflict_resolution,
            "confidence_calibrator": confidence_calibrator,
            "confidence_threshold": confidence_threshold,
            "difficulty_scorer_factory": difficulty_scorer_factory,
        },
        {
            "key": "raw_confidence",
            "batch_mode": batch_mode,
            "contradiction_solver": contradiction_solver,
            "conflict_resolution": conflict_resolution,
            "confidence_calibrator": None,
            "confidence_threshold": 0.0,
            "difficulty_scorer_factory": difficulty_scorer_factory,
        },
        {
            "key": "no_threshold",
            "batch_mode": batch_mode,
            "contradiction_solver": contradiction_solver,
            "conflict_resolution": conflict_resolution,
            "confidence_calibrator": confidence_calibrator,
            "confidence_threshold": 0.0,
            "difficulty_scorer_factory": difficulty_scorer_factory,
        },
    ]

    results = {}

    for v in variants:
        variant_dir = os.path.join(save_dir_path, v["key"])
        print(f"\n{'#'*80}")
        print(f"# Exp 9 ablation variant: {v['key']}")
        print(f"{'#'*80}")
        results[v["key"]] = run_tlinks_extraction(
            docs=docs,
            model=model,
            batch_size=batch_size,
            batch_mode=v["batch_mode"],
            contradiction_solver=v["contradiction_solver"],
            conflict_resolution=v["conflict_resolution"],
            confidence_calibrator=v["confidence_calibrator"],
            confidence_threshold=v["confidence_threshold"],
            difficulty_scorer_factory=v["difficulty_scorer_factory"],
            name_tag=f"exp9_{v['key']}",
            save_dir_path=variant_dir,
            start_point=start_point,
            optimized_path=optimized_path,
        )

    # Variant E: full pipeline — reuse Exp 8 results if provided, otherwise run
    if exp8_results is not None:
        print(f"\n{'#'*80}")
        print(f"# Exp 9 ablation variant: full_pipeline (reusing Exp 8 results)")
        print(f"{'#'*80}")
        results["full_pipeline"] = exp8_results
    else:
        variant_dir = os.path.join(save_dir_path, "full_pipeline")
        print(f"\n{'#'*80}")
        print(f"# Exp 9 ablation variant: full_pipeline")
        print(f"{'#'*80}")
        results["full_pipeline"] = run_tlinks_extraction(
            docs=docs,
            model=model,
            batch_size=batch_size,
            batch_mode=batch_mode,
            contradiction_solver=contradiction_solver,
            conflict_resolution=conflict_resolution,
            confidence_calibrator=confidence_calibrator,
            confidence_threshold=confidence_threshold,
            difficulty_scorer_factory=difficulty_scorer_factory,
            name_tag="exp9_full_pipeline",
            save_dir_path=variant_dir,
            start_point=start_point,
            optimized_path=optimized_path,
        )

    return results


def run_oracle_batch_ordering(
    docs: List[Document],
    baseline_results: "ExperimentResults",
    model: str = "GPT OSS 120B",
    batch_size: int = 50,
    contradiction_solver: Literal["ilp", "ilp_confidence", "naive"] = "ilp",
    conflict_resolution: Literal["accumulate", "confidence"] = "accumulate",
    save_dir_path: str = "results/exp5_oracle",
    start_point: bool = False,
    optimized_path: str = None,
) -> Dict[str, ExperimentResults]:
    """
    Exp 5: Oracle Batch Ordering — validates that difficulty-based ordering matters.

    Compares closure with oracle difficulty ordering (easiest-first, using perfect
    knowledge from baseline predictions) against random ordering. This establishes
    an upper bound: if oracle ordering doesn't beat random, no learned model will.

    Args:
        docs: documents to run on.
        baseline_results: ExperimentResults from Exp 4 (baseline pairs prediction).
            Used to derive oracle difficulty scores per pair.
        contradiction_solver: Best solver from Exp 3.
        conflict_resolution: Best conflict resolution from Exp 3.

    Returns:
        Dict with keys "oracle" and "random", each mapping to ExperimentResults.
    """
    from tre.difficulty.pair.strategy import DifficultyStrategy

    # Build oracle factory: creates a DifficultyStrategy per document
    # using the baseline prediction results for that document
    def oracle_factory(doc_name, document):
        doc_result = baseline_results.doc_results.get(doc_name)
        if doc_result is None:
            raise ValueError(f"No baseline result found for document '{doc_name}'")
        return DifficultyStrategy(mode="oracle", doc_result=doc_result)

    results = {}

    # Oracle ordering
    print(f"\n{'#'*80}")
    print(f"# Exp 5: Oracle difficulty ordering")
    print(f"{'#'*80}")
    oracle_dir = os.path.join(save_dir_path, "oracle")
    results["oracle"] = run_tlinks_extraction(
        docs=docs,
        model=model,
        batch_size=batch_size,
        batch_mode="difficulty",
        difficulty_scorer_factory=oracle_factory,
        contradiction_solver=contradiction_solver,
        conflict_resolution=conflict_resolution,
        confidence_threshold=0.0,
        name_tag="exp5_oracle",
        save_dir_path=oracle_dir,
        start_point=start_point,
        optimized_path=optimized_path,
    )

    # Random ordering (control)
    print(f"\n{'#'*80}")
    print(f"# Exp 5: Random ordering (control)")
    print(f"{'#'*80}")
    random_dir = os.path.join(save_dir_path, "random")
    results["random"] = run_tlinks_extraction(
        docs=docs,
        model=model,
        batch_size=batch_size,
        batch_mode="random",
        contradiction_solver=contradiction_solver,
        conflict_resolution=conflict_resolution,
        confidence_threshold=0.0,
        name_tag="exp5_random",
        save_dir_path=random_dir,
        start_point=start_point,
        optimized_path=optimized_path,
    )

    return results


def run_document_difficulty_training(
    docs: List[Document],
    models: List[str] = None,
    n_pairs_runs: int = 2,
    n_closure_runs: int = 1,
    existing_pairs_results: List[ExperimentResults] = None,
    existing_closure_results: List[ExperimentResults] = None,
    # Closure config
    batch_size: int = 50,
    batch_mode: Literal["connectivity", "proximity", "difficulty", "random"] = "random",
    contradiction_solver: Literal["ilp", "ilp_confidence", "naive"] = "ilp",
    conflict_resolution: Literal["accumulate", "confidence"] = "accumulate",
    confidence_calibrator: Any = None,
    confidence_threshold: float = 0.0,
    difficulty_scorer_factory=None,
    # Training config
    model_type: str = 'ols',
    features_to_use: List[str] = None,
    output_path: str = None,
    save_dir_path: str = "results/document_difficulty",
    start_point: bool = True,
) -> Dict[str, Any]:
    """
    Exp 1b: Document Difficulty Training — orchestrate runs and train regressor.

    Checks which pairs/closure runs are missing for the requested models and
    run counts, executes the missing ones, then computes multi-run Z-score-based
    difficulty and trains a regression model.

    Args:
        docs: Val documents to run on and train from.
        models: Model names to use (default: ["GPT OSS 120B", "DeepSeek V3.2"]).
        n_pairs_runs: Number of pairs-classification runs per model.
        n_closure_runs: Number of closure runs per model.
        existing_pairs_results: Already-completed ExperimentResults from pairs runs.
        existing_closure_results: Already-completed ExperimentResults from closure runs.
        batch_size: Batch size for LLM calls.
        batch_mode: Batch ordering for closure runs.
        contradiction_solver: Conflict resolution solver for closure runs.
        conflict_resolution: Conflict resolution mode for closure runs.
        confidence_calibrator: Calibrator for confidence scores.
        confidence_threshold: Min calibrated confidence to accept prediction.
        difficulty_scorer_factory: Factory for difficulty-based batch ordering.
        model_type: Regression model type ('ols' or 'gbr').
        features_to_use: Features for regression (None = auto-select).
        output_path: Path to save trained model.
        save_dir_path: Directory for experiment results.
        start_point: Whether to use start-point mode.

    Returns:
        Dict with keys:
        - 'analyzer': Trained DocumentDifficultyAnalyzer
        - 'model_info': Regression model info dict
        - 'correlations': Feature correlation rankings
        - 'difficulty_scores': Per-doc difficulty scores
        - 'difficulty_details': Detailed Z-score info per run
        - 'all_pairs_results': All pairs ExperimentResults used
        - 'all_closure_results': All closure ExperimentResults used
    """
    from tre.difficulty.document.document_difficulty import (
        compute_document_difficulty_from_runs,
        train_document_difficulty_model,
        run_feature_correlation_analysis,
    )

    if models is None:
        models = ["GPT OSS 120B", "DeepSeek V3.2"]

    os.makedirs(save_dir_path, exist_ok=True)

    all_pairs_results = list(existing_pairs_results or [])
    all_closure_results = list(existing_closure_results or [])

    # --- Determine and run missing pairs/closure runs ---
    def _count_runs_per_model(results_list):
        counts = defaultdict(int)
        for r in results_list:
            counts[r.model] += 1
        return counts

    pairs_counts = _count_runs_per_model(all_pairs_results)
    closure_counts = _count_runs_per_model(all_closure_results)

    for model in models:
        # Run missing pairs
        missing_pairs = n_pairs_runs - pairs_counts.get(model, 0)
        for run_i in range(missing_pairs):
            run_idx = pairs_counts.get(model, 0) + run_i + 1
            print(f"\n{'#'*80}")
            print(f"# Exp 1b: Pairs run {run_idx}/{n_pairs_runs} — {model}")
            print(f"{'#'*80}")

            pairs_dir = os.path.join(save_dir_path, "pairs", get_safe_model_name(model), f"run{run_idx}")
            result = run_pairs_classification(
                docs=docs,
                model=model,
                batch_size=batch_size,
                save_dir_path=pairs_dir,
                start_point=start_point,
                name_tag=f"exp1b_pairs_{get_safe_model_name(model)}_run{run_idx}",
            )
            # run_pairs_classification may return dict if solve_contradictions=True
            if isinstance(result, dict):
                result = result["pairs_results"]
            all_pairs_results.append(result)

        # Run missing closure
        missing_closure = n_closure_runs - closure_counts.get(model, 0)
        for run_i in range(missing_closure):
            run_idx = closure_counts.get(model, 0) + run_i + 1
            print(f"\n{'#'*80}")
            print(f"# Exp 1b: Closure run {run_idx}/{n_closure_runs} — {model}")
            print(f"{'#'*80}")

            closure_dir = os.path.join(save_dir_path, "closure", get_safe_model_name(model), f"run{run_idx}")
            result = run_tlinks_extraction(
                docs=docs,
                model=model,
                batch_size=batch_size,
                batch_mode=batch_mode,
                contradiction_solver=contradiction_solver,
                conflict_resolution=conflict_resolution,
                confidence_calibrator=confidence_calibrator,
                confidence_threshold=confidence_threshold,
                difficulty_scorer_factory=difficulty_scorer_factory,
                save_dir_path=closure_dir,
                start_point=start_point,
                name_tag=f"exp1b_closure_{get_safe_model_name(model)}_run{run_idx}",
            )
            all_closure_results.append(result)

    # --- Compute difficulty scores from all runs ---
    print(f"\n{'='*80}")
    print(f"Computing document difficulty from {len(all_pairs_results)} pairs + {len(all_closure_results)} closure runs")
    print(f"{'='*80}")

    difficulty_scores, difficulty_details = compute_document_difficulty_from_runs(
        pairs_results=all_pairs_results,
        closure_results=all_closure_results,
    )

    # Print per-doc summary
    for doc_name in sorted(difficulty_scores.keys()):
        info = difficulty_details['per_doc'][doc_name]
        pairs_z_str = f"{info['pairs_z']:.3f}" if info['pairs_z'] is not None else "N/A"
        closure_z_str = f"{info['closure_z']:.3f}" if info['closure_z'] is not None else "N/A"
        print(f"  {doc_name}: difficulty={info['difficulty']:.3f} "
              f"(pairs_z={pairs_z_str}, closure_z={closure_z_str})")

    # --- Extract features, correlations, train model ---
    docs_dict = {doc.name: doc for doc in docs}

    correlations = run_feature_correlation_analysis(
        docs=docs_dict,
        difficulty_scores=difficulty_scores,
        output_path=os.path.join(save_dir_path, "feature_correlations.json") if save_dir_path else None,
    )

    print(f"\nTop feature correlations (Kendall's Tau):")
    for c in correlations[:10]:
        sig = "*" if c.significant else ""
        print(f"  {c.rank:2d}. {c.feature:25s}  tau={c.tau:+.3f}  p={c.p_value:.4f} {sig}")

    model_output_path = output_path or os.path.join(save_dir_path, "document_difficulty_model.pkl")
    analyzer, model_info = train_document_difficulty_model(
        docs=docs_dict,
        difficulty_scores=difficulty_scores,
        features_to_use=features_to_use,
        model_type=model_type,
        output_path=model_output_path,
    )

    print(f"\nRegression model ({model_type}):")
    if model_type == 'ols':
        print(f"  R2 = {model_info.get('r_squared', 0):.3f}, Adj R2 = {model_info.get('adj_r_squared', 0):.3f}")
    elif model_type == 'gbr':
        print(f"  CV R2 = {model_info.get('cv_r2_mean', 0):.3f} +/- {model_info.get('cv_r2_std', 0):.3f}")
    print(f"  Features: {model_info.get('features_used', [])}")

    # Save difficulty details
    details_path = os.path.join(save_dir_path, "difficulty_details.json")
    serializable_details = {
        'n_pairs_runs': difficulty_details['n_pairs_runs'],
        'n_closure_runs': difficulty_details['n_closure_runs'],
        'pairs_avg_z': difficulty_details['pairs_avg_z'],
        'closure_avg_z': difficulty_details['closure_avg_z'],
        'per_doc': difficulty_details['per_doc'],
    }
    with open(details_path, 'w') as f:
        json.dump(serializable_details, f, indent=2)

    return {
        'analyzer': analyzer,
        'model_info': model_info,
        'correlations': correlations,
        'difficulty_scores': difficulty_scores,
        'difficulty_details': difficulty_details,
        'all_pairs_results': all_pairs_results,
        'all_closure_results': all_closure_results,
    }


def run_document_difficulty_evaluation(
    analyzer: Any,
    test_docs: Dict[str, Document],
    baseline_results: ExperimentResults,
    pipeline_results: ExperimentResults = None,
    metric: str = 'f1_macro',
) -> Dict[str, Any]:
    """
    Exp 10: Evaluate the trained document difficulty model on test documents.

    Compares predicted difficulty (from Exp 1b model) against actual difficulty
    computed from baseline (Exp 4) and optionally full pipeline (Exp 8) results.

    Args:
        analyzer: Trained DocumentDifficultyAnalyzer from Exp 1b.
        test_docs: Test documents (Dict[doc_name, Document]).
        baseline_results: ExperimentResults from Exp 4 (baseline pairs).
        pipeline_results: ExperimentResults from Exp 8 (full pipeline), optional.
        metric: Per-document metric for difficulty computation.

    Returns:
        Dict with:
        - 'baseline_eval': Evaluation metrics against baseline difficulty
        - 'pipeline_eval': Evaluation metrics against pipeline difficulty (if provided)
        - 'predictions': Per-doc predicted difficulty
        - 'baseline_difficulty': Per-doc actual difficulty from baseline
        - 'pipeline_difficulty': Per-doc actual difficulty from pipeline (if provided)
    """
    from tre.difficulty.document.document_difficulty import (
        compute_document_difficulty_scores,
        evaluate_document_difficulty_model,
    )

    # Compute actual difficulty from baseline results
    baseline_difficulty = compute_document_difficulty_scores(
        baseline_results.doc_results, metric=metric
    )

    # Predict difficulty on test docs
    predictions = analyzer.predict_difficulty(test_docs)

    # Evaluate against baseline
    baseline_eval = evaluate_document_difficulty_model(
        analyzer, test_docs, baseline_difficulty
    )

    print(f"\nDocument Difficulty Evaluation (vs Baseline):")
    print(f"  Pearson r = {baseline_eval.get('pearson_r', 0):.3f} (p={baseline_eval.get('pearson_p', 1):.4f})")
    print(f"  Spearman r = {baseline_eval.get('spearman_r', 0):.3f} (p={baseline_eval.get('spearman_p', 1):.4f})")
    print(f"  MAE = {baseline_eval.get('mae', 0):.3f}, RMSE = {baseline_eval.get('rmse', 0):.3f}")

    result = {
        'baseline_eval': baseline_eval,
        'predictions': predictions,
        'baseline_difficulty': baseline_difficulty,
    }

    # Evaluate against pipeline results if provided
    if pipeline_results is not None:
        pipeline_difficulty = compute_document_difficulty_scores(
            pipeline_results.doc_results, metric=metric
        )
        pipeline_eval = evaluate_document_difficulty_model(
            analyzer, test_docs, pipeline_difficulty
        )

        print(f"\nDocument Difficulty Evaluation (vs Full Pipeline):")
        print(f"  Pearson r = {pipeline_eval.get('pearson_r', 0):.3f} (p={pipeline_eval.get('pearson_p', 1):.4f})")
        print(f"  Spearman r = {pipeline_eval.get('spearman_r', 0):.3f} (p={pipeline_eval.get('spearman_p', 1):.4f})")
        print(f"  MAE = {pipeline_eval.get('mae', 0):.3f}, RMSE = {pipeline_eval.get('rmse', 0):.3f}")

        result['pipeline_eval'] = pipeline_eval
        result['pipeline_difficulty'] = pipeline_difficulty

    return result
