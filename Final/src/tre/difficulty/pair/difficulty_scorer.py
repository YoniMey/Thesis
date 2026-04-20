"""
Ensemble-based difficulty scoring for temporal relation pairs.

Runs multiple models x multiple runs to estimate how "hard" each entity pair is
to classify. Difficulty = 1 - (correct_count / total_runs).
"""

import time
import os
import json
import pickle
import statistics
from pathlib import Path
from typing import Dict, List, Tuple, Any
from collections import defaultdict

from tre.domain.document import Document
from tre.domain.entities import EventInstance
from tre.domain.temporal_relations import Relations, get_separate_relations, all_relations
from tre.extraction.dspy_tlinks import configure_dspy_llm, BatchTLinkPredictor
from tre.utils.data_utils import create_batch_examples

# Pair key: (doc_name, source_format_str, target_format_str)
PairKey = Tuple[str, str, str]

# Project root (3 levels up from this file: difficulty/ -> tre/ -> src/ -> root)
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class DifficultyScorer:
    """
    Estimates pair difficulty by running an ensemble of models multiple times.

    Difficulty = 1 - (correct_count / total_runs) where total_runs = len(models) * n_runs.
    Score range: 0.0 (easy, all correct) to 1.0 (hard, all wrong).
    """

    def __init__(
        self,
        models: List[str] = None,
        n_runs: int = 2,
        start_point: bool = False,
        max_batches_per_doc: int = None,
    ):
        if models is None:
            models = ["DeepSeek V3.2", "GPT OSS 120B", "MiniMax M2.5"]
        self.models = models
        self.n_runs = n_runs
        self.start_point = start_point
        self.max_batches_per_doc = max_batches_per_doc
        self.total_runs = len(models) * n_runs

    def _load_guidelines(self) -> str:
        """Load the appropriate guidelines file."""
        filename = "start_points_guidelines.txt" if self.start_point else "tlinks_guidelines.txt"
        path = PROJECT_ROOT / "data" / "guidelines" / filename
        with open(path, "r") as f:
            return f.read()

    def _get_run_dir(self, save_dir: str, model: str, run_id: int) -> Path:
        """Build the directory path for a single model/run."""
        safe_label = f"{model}_run{run_id}".replace(" ", "_").replace("/", "_").lower()
        return Path(save_dir) / safe_label

    def _get_doc_save_path(self, save_dir: str, model: str, run_id: int, doc_name: str) -> Path:
        """Build the save path for a single document within a model/run."""
        safe_doc = doc_name.replace(" ", "_").replace("/", "_")
        return self._get_run_dir(save_dir, model, run_id) / f"{safe_doc}.pkl"

    def _build_gold_lookup(self, docs: List[Document]) -> Dict[PairKey, str]:
        """Build gold relation lookup from documents: PairKey -> relation name."""
        gold_lookup: Dict[PairKey, str] = {}
        for doc in docs:
            for tlink in doc.tlink_closure.get_tlinks(relation_mode="all"):
                src = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
                tgt = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
                rel = tlink.relation
                if not rel.is_single_relation():
                    rel = Relations.UNKNOWN_START_POINT if self.start_point else Relations.UNKNOWN
                key = (doc.name, src.format_str(), tgt.format_str())
                gold_lookup[key] = rel.name
        return gold_lookup

    # ------------------------------------------------------------------
    # Cost estimation
    # ------------------------------------------------------------------

    def estimate_cost(
        self,
        docs: List[Document],
        batch_size: int = 50,
        max_batches: int = 3,
        model_costs: Dict[str, Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Run 1-3 API calls per model to measure input/output tokens,
        then extrapolate total cost for the full ensemble.

        Args:
            docs: Documents to estimate cost for.
            batch_size: Batch size for predictions.
            max_batches: Number of batches to sample per model (1-3).
            model_costs: Token costs per model, e.g.:
                {"DeepSeek V3.2": {"input": 0.30, "output": 0.88}}
                Prices are per 1M tokens. If None, only token counts are reported.

        Returns:
            Dict with per-model token measurements and extrapolated costs.
        """
        import dspy
        from tre.extraction.dspy_tlinks import count_tokens

        guidelines = self._load_guidelines()

        # Use first doc for sampling
        doc = docs[0]
        docs_dict = {doc.name: doc}
        batch_examples = create_batch_examples(docs_dict, batch_size=batch_size)
        all_batches = batch_examples.get(doc.name, [])
        sample_batches = all_batches[:max_batches]

        total_pairs_all_docs = sum(
            len(d.tlink_closure.get_tlinks(relation_mode="all")) for d in docs
        )
        # Compute total batches accounting for max_batches_per_doc cap
        if self.max_batches_per_doc is not None:
            total_batches_all_docs = 0
            for d in docs:
                doc_pairs = len(d.tlink_closure.get_tlinks(relation_mode="all"))
                doc_batches = min(
                    -(-doc_pairs // max(batch_size, 1)),  # ceil division
                    self.max_batches_per_doc,
                )
                total_batches_all_docs += doc_batches
        else:
            total_batches_all_docs = total_pairs_all_docs / max(batch_size, 1)

        cap_note = f" (capped at {self.max_batches_per_doc}/doc)" if self.max_batches_per_doc else ""
        print(f"Cost estimation: {len(sample_batches)} batch(es) per model on {doc.name}")
        print(f"Total pairs across {len(docs)} docs: {total_pairs_all_docs}")
        print(f"Estimated total batches per run: {total_batches_all_docs:.0f}{cap_note}")
        print()

        per_model_results = {}

        for model in self.models:
            print(f"  Model: {model}")
            success = configure_dspy_llm(model_label=model, openrouter_client=True)
            if not success:
                print(f"    FAILED to configure {model}")
                continue

            predictor = BatchTLinkPredictor(start_point=self.start_point)

            model_input_tokens = 0
            model_output_tokens = 0
            model_pairs = 0
            model_time = 0.0

            for batch_example in sample_batches:
                # Copy pairs — BatchTLinkPredictor.forward() mutates the list in-place
                batch_pairs = list(batch_example["entity_pairs"])
                n_pairs = len(batch_pairs)
                # Record history length before the call to find the new entry
                history_len_before = len(dspy.settings.lm.history) if dspy.settings.lm else 0
                start = time.time()
                try:
                    predictor(
                        marked_text=batch_example["marked_text"],
                        entity_pairs=batch_pairs,
                        guidelines=guidelines,
                    )
                except Exception as e:
                    print(f"    Batch prediction warning: {e}")

                elapsed = time.time() - start

                # Extract tokens from the LLM call added during this batch
                history = dspy.settings.lm.history if dspy.settings.lm else []
                if len(history) > history_len_before:
                    last_call = history[-1]
                    raw_input = last_call.get('prompt', '')
                    raw_output = last_call.get('response', '')
                    input_text = raw_input if isinstance(raw_input, str) else json.dumps(raw_input)
                    output_text = raw_output if isinstance(raw_output, str) else json.dumps(raw_output)

                    batch_input_tokens = count_tokens(input_text)
                    batch_output_tokens = count_tokens(output_text)

                    model_input_tokens += batch_input_tokens
                    model_output_tokens += batch_output_tokens
                    model_pairs += n_pairs
                    model_time += elapsed

                    print(f"    Batch: {n_pairs} pairs | "
                          f"in={batch_input_tokens:,} out={batch_output_tokens:,} tokens | "
                          f"{elapsed:.1f}s")
                else:
                    print(f"    Batch: {n_pairs} pairs | no LLM call recorded | {elapsed:.1f}s")

            if model_pairs == 0:
                continue

            # Averages per batch
            n_sampled = len(sample_batches)
            avg_input_per_batch = model_input_tokens / n_sampled
            avg_output_per_batch = model_output_tokens / n_sampled
            avg_time_per_batch = model_time / n_sampled

            # Extrapolate for all docs × n_runs
            est_input_tokens = avg_input_per_batch * total_batches_all_docs * self.n_runs
            est_output_tokens = avg_output_per_batch * total_batches_all_docs * self.n_runs
            est_time = avg_time_per_batch * total_batches_all_docs * self.n_runs

            model_result = {
                "sampled_batches": n_sampled,
                "sampled_pairs": model_pairs,
                "measured_input_tokens": model_input_tokens,
                "measured_output_tokens": model_output_tokens,
                "measured_time_s": round(model_time, 1),
                "avg_input_tokens_per_batch": round(avg_input_per_batch),
                "avg_output_tokens_per_batch": round(avg_output_per_batch),
                "estimated_input_tokens": round(est_input_tokens),
                "estimated_output_tokens": round(est_output_tokens),
                "estimated_time_s": round(est_time, 1),
                "estimated_time_h": round(est_time / 3600, 2),
            }

            # Compute dollar cost if prices provided
            if model_costs and model in model_costs:
                costs = model_costs[model]
                input_cost = est_input_tokens / 1_000_000 * costs.get("input", 0)
                output_cost = est_output_tokens / 1_000_000 * costs.get("output", 0)
                model_result["estimated_cost_usd"] = round(input_cost + output_cost, 4)
                model_result["cost_breakdown"] = {
                    "input_cost_usd": round(input_cost, 4),
                    "output_cost_usd": round(output_cost, 4),
                }
                print(f"    Estimated cost: ${input_cost + output_cost:.4f} "
                      f"(in=${input_cost:.4f} out=${output_cost:.4f})")

            print(f"    Estimated: {est_input_tokens:,.0f} in + {est_output_tokens:,.0f} out tokens | "
                  f"{est_time / 3600:.2f}h")

            per_model_results[model] = model_result

        # Aggregate totals
        total_est_input = sum(r["estimated_input_tokens"] for r in per_model_results.values())
        total_est_output = sum(r["estimated_output_tokens"] for r in per_model_results.values())
        total_est_time = sum(r["estimated_time_s"] for r in per_model_results.values())
        total_est_cost = sum(r.get("estimated_cost_usd", 0) for r in per_model_results.values())

        result = {
            "sample_doc": doc.name,
            "max_batches_per_model": max_batches,
            "batch_size": batch_size,
            "total_pairs_all_docs": total_pairs_all_docs,
            "total_runs": self.total_runs,
            "per_model": per_model_results,
            "total_estimated_input_tokens": total_est_input,
            "total_estimated_output_tokens": total_est_output,
            "total_estimated_time_h": round(total_est_time / 3600, 2),
        }
        if total_est_cost > 0:
            result["total_estimated_cost_usd"] = round(total_est_cost, 4)

        print(f"\n  TOTAL estimated: {total_est_input:,.0f} in + {total_est_output:,.0f} out tokens | "
              f"{total_est_time / 3600:.2f}h")
        if total_est_cost > 0:
            print(f"  TOTAL estimated cost: ${total_est_cost:.4f}")

        return result

    # ------------------------------------------------------------------
    # Single run
    # ------------------------------------------------------------------

    def run_single(
        self,
        docs: List[Document],
        model: str,
        run_id: int,
        batch_size: int = 50,
        save_dir: str = "results/difficulty_scores",
    ) -> Dict[PairKey, str]:
        """
        Run one pairs-classification pass for a single model/run.

        Returns dict mapping PairKey -> predicted relation name.
        Saves result incrementally to save_dir.
        """
        run_label = f"{model}_run{run_id}"
        run_dir = self._get_run_dir(save_dir, model, run_id)

        print(f"\n--- Running {run_label} ---")

        predictions: Dict[PairKey, str] = {}
        model_configured = False

        for doc in docs:
            doc_name = doc.name
            doc_pkl = self._get_doc_save_path(save_dir, model, run_id, doc_name)

            # Skip if this doc already done for this model/run
            if doc_pkl.exists():
                with open(doc_pkl, "rb") as f:
                    doc_preds = pickle.load(f)
                predictions.update(doc_preds)
                print(f"  Doc: {doc_name} -> loaded {len(doc_preds)} preds (cached)")
                continue

            # Configure model lazily (only if there's work to do)
            if not model_configured:
                success = configure_dspy_llm(model_label=model, openrouter_client=True)
                if not success:
                    raise RuntimeError(f"Failed to configure model: {model}")
                predictor = BatchTLinkPredictor(start_point=self.start_point)
                guidelines = self._load_guidelines()
                model_configured = True

            docs_dict = {doc_name: doc}
            batch_examples = create_batch_examples(docs_dict, batch_size=batch_size)

            doc_start = time.time()
            doc_preds: Dict[PairKey, str] = {}
            doc_batches = batch_examples.get(doc_name, [])
            if self.max_batches_per_doc is not None:
                doc_batches = doc_batches[:self.max_batches_per_doc]
            total_doc_batches = len(doc_batches)
            print(f"  Doc: {doc_name} ({total_doc_batches} batches)", end="")
            for batch_idx, batch_example in enumerate(doc_batches, 1):
                print(f"\r  Doc: {doc_name} [{batch_idx}/{total_doc_batches}]", end="", flush=True)
                try:
                    pred_tlinks, _ = predictor(
                        marked_text=batch_example.marked_text,
                        entity_pairs=list(batch_example.entity_pairs),
                        guidelines=guidelines,
                    )
                    for tlink in pred_tlinks:
                        src = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
                        tgt = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
                        rels = get_separate_relations(
                            tlink.relation, exclude_unknown=False, start_point=self.start_point
                        )
                        pred_name = rels[0].name if rels else (
                            Relations.UNKNOWN_START_POINT.name if self.start_point else Relations.UNKNOWN.name
                        )
                        key = (doc_name, src.format_str(), tgt.format_str())
                        doc_preds[key] = pred_name
                except Exception as e:
                    print(f" [batch error: {e}]", end="")
                    continue

            # Save this doc's predictions immediately
            os.makedirs(run_dir, exist_ok=True)
            with open(doc_pkl, "wb") as f:
                pickle.dump(doc_preds, f)

            predictions.update(doc_preds)
            print(f" -> {len(doc_preds)} preds in {time.time() - doc_start:.1f}s")

        print(f"  Total: {len(predictions)} predictions for {run_label}")
        return predictions

    # ------------------------------------------------------------------
    # Full ensemble
    # ------------------------------------------------------------------

    def run_ensemble(
        self,
        docs: List[Document],
        batch_size: int = 50,
        save_dir: str = "results/difficulty_scores",
    ) -> Dict[str, Dict[PairKey, str]]:
        """
        Run all models x all runs. Skips already-saved runs.

        Returns dict mapping run_label -> {PairKey: predicted_relation_name}.
        """
        all_predictions = {}
        for model in self.models:
            for run_id in range(1, self.n_runs + 1):
                run_label = f"{model}_run{run_id}"
                preds = self.run_single(docs, model, run_id, batch_size, save_dir)
                all_predictions[run_label] = preds
        return all_predictions

    # ------------------------------------------------------------------
    # Compute difficulty scores
    # ------------------------------------------------------------------

    def compute_difficulty_scores(
        self,
        docs: List[Document],
        save_dir: str = "results/difficulty_scores",
    ) -> Dict[PairKey, float]:
        """
        Load all saved run results, compare predicted vs gold per pair,
        compute difficulty = 1 - (correct / total_runs).

        Returns dict mapping PairKey -> difficulty score (0.0-1.0).
        """
        gold_lookup = self._build_gold_lookup(docs)
        expected_doc_names = {d.name for d in docs}
        valid_relations = {r.name for r in all_relations(include_unknown=True, start_point=self.start_point)}

        # Load all saved run predictions (per-doc files merged per run)
        run_predictions: List[Dict[PairKey, str]] = []
        validation_issues: List[str] = []

        for model in self.models:
            for run_id in range(1, self.n_runs + 1):
                run_label = f"{model} run{run_id}"
                run_dir = self._get_run_dir(save_dir, model, run_id)
                if not run_dir.exists():
                    validation_issues.append(f"Missing run dir: {run_label}")
                    continue

                # Check which doc files exist
                found_pkls = sorted(run_dir.glob("*.pkl"))
                found_doc_names = {p.stem for p in found_pkls}
                safe_expected = {n.replace(" ", "_").replace("/", "_") for n in expected_doc_names}
                missing_docs = safe_expected - found_doc_names
                if missing_docs:
                    validation_issues.append(f"{run_label}: missing {len(missing_docs)} doc(s): {missing_docs}")

                merged: Dict[PairKey, str] = {}
                for doc_pkl in found_pkls:
                    with open(doc_pkl, "rb") as f:
                        doc_preds = pickle.load(f)

                    # Validate file contents
                    if not doc_preds:
                        validation_issues.append(f"{run_label}/{doc_pkl.name}: empty file")
                        continue
                    if not isinstance(doc_preds, dict):
                        validation_issues.append(f"{run_label}/{doc_pkl.name}: expected dict, got {type(doc_preds).__name__}")
                        continue

                    # Validate keys are PairKey tuples and relations are valid
                    for key, rel in doc_preds.items():
                        if not (isinstance(key, tuple) and len(key) == 3):
                            validation_issues.append(f"{run_label}/{doc_pkl.name}: invalid key format: {key}")
                            break
                        if rel not in valid_relations:
                            validation_issues.append(f"{run_label}/{doc_pkl.name}: invalid relation '{rel}'")
                            break

                    merged.update(doc_preds)

                if merged:
                    run_predictions.append(merged)
                    print(f"  Loaded {run_label}: {len(merged)} predictions from {len(found_pkls)} docs")

        # Report validation results
        if validation_issues:
            print(f"\n  Validation warnings ({len(validation_issues)}):")
            for issue in validation_issues:
                print(f"    - {issue}")
            print()

        if not run_predictions:
            raise RuntimeError(f"No run files found in {save_dir}")

        total_runs = len(run_predictions)
        print(f"Computing difficulty from {total_runs} runs over {len(gold_lookup)} gold pairs")

        # Count correct predictions and actual runs per pair
        correct_counts: Dict[PairKey, int] = defaultdict(int)
        attempted_counts: Dict[PairKey, int] = defaultdict(int)
        for pair_key, gold_rel in gold_lookup.items():
            for preds in run_predictions:
                pred_rel = preds.get(pair_key)
                if pred_rel is not None:
                    attempted_counts[pair_key] += 1
                    if pred_rel == gold_rel:
                        correct_counts[pair_key] += 1

        # Compute difficulty only for pairs that were predicted in at least one run
        # (gold pairs with no predictions are skipped — they weren't in the sampled batches)
        difficulty_scores: Dict[PairKey, float] = {}
        pairs_with_partial = 0
        skipped_no_preds = 0
        for pair_key in gold_lookup:
            attempted = attempted_counts.get(pair_key, 0)
            if attempted == 0:
                skipped_no_preds += 1
                continue
            if attempted < total_runs:
                pairs_with_partial += 1
            correct = correct_counts.get(pair_key, 0)
            difficulty_scores[pair_key] = 1.0 - (correct / attempted)
        if skipped_no_preds > 0:
            print(f"  Skipped {skipped_no_preds} gold pairs with no predictions (not in sampled batches)")
        if pairs_with_partial > 0:
            print(f"  Note: {pairs_with_partial} pairs had partial coverage (fewer than {total_runs} runs)")

        # Print stats
        scores = list(difficulty_scores.values())
        if scores:
            print(f"  Pairs: {len(scores)}")
            print(f"  Mean difficulty: {statistics.mean(scores):.3f}")
            print(f"  Median difficulty: {statistics.median(scores):.3f}")
            print(f"  Easy (0.0): {sum(1 for s in scores if s == 0.0)} pairs")
            print(f"  Hard (1.0): {sum(1 for s in scores if s == 1.0)} pairs")

        # Save pickle + JSON
        os.makedirs(save_dir, exist_ok=True)
        save_path = Path(save_dir)

        scores_pkl = save_path / "difficulty_scores.pkl"
        with open(scores_pkl, "wb") as f:
            pickle.dump(difficulty_scores, f)

        scores_json = save_path / "difficulty_scores.json"
        json_data = {
            "total_runs": total_runs,
            "models": self.models,
            "n_runs_per_model": self.n_runs,
            "num_pairs": len(difficulty_scores),
            "mean_difficulty": round(statistics.mean(scores), 4) if scores else None,
            "median_difficulty": round(statistics.median(scores), 4) if scores else None,
            "easy_count": sum(1 for s in scores if s == 0.0),
            "hard_count": sum(1 for s in scores if s == 1.0),
            "scores": {
                f"{k[0]}|{k[1]}|{k[2]}": round(v, 4)
                for k, v in difficulty_scores.items()
            },
        }
        with open(scores_json, "w") as f:
            json.dump(json_data, f, indent=2)
        print(f"  Saved to {scores_pkl} and {scores_json}")

        return difficulty_scores


def load_difficulty_scores(path: str = "results/difficulty_scores/difficulty_scores.pkl") -> Dict[PairKey, float]:
    """Load pre-computed difficulty scores from pickle file."""
    with open(path, "rb") as f:
        return pickle.load(f)
