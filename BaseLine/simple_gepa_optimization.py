#!/usr/bin/env python3
"""
Simplified GEPA Optimization for Batch Temporal Link Classification

This script uses the simplified BatchTLinkPredictor approach with exact match evaluation
and batch-level training examples for GEPA optimization.
"""

import dspy
import json
import os
import pickle
import time
import random
from typing import List, Dict, Any, Tuple

# Import modules
from temporal_relations import Relations, all_relations, get_relation
from entities import TLink, EventInstance
from DSPy_tlinks import configure_dspy_llm
from batch_tlink_predictor import BatchTLinkPredictor, create_batch_examples, split_batch_examples
from openrouter_client import OpenRouterClient
from confusion_matrix_utils import compute_confusion_matrix, compute_metrics_from_matrix, get_n_common_mistakes

# Global list to store optimization history during GEPA compilation
OPTIMIZATION_HISTORY = []

def _format_feedback(metrics: Dict[str, Any], matrix: Dict[Relations, Dict[Relations, int]], labels: List[str], formatted_common_mistakes: List[str], unpredicted_pairs: List[Tuple]) -> str:
    """Formats all metrics and mistakes into a single string for LLM feedback."""
    
    feedback = "METRIC ANALYSIS REPORT\n\n"

    feedback += "---\n**SUMMARY METRICS**\n\n"
    
    feedback += f"* **Accuracy:** {metrics.get('accuracy', 0.0):.4f} (Correct classifications over *all* pairs)\n"
    
    feedback += "* **Micro-Averaged (Instance-based):**\n"
    feedback += f"    * Precision: {metrics.get('micro_precision', 0.0):.4f}\n"
    feedback += f"    * Recall: {metrics.get('micro_recall', 0.0):.4f}\n"
    feedback += f"    * F1-Score: {metrics.get('micro_f1', 0.0):.4f}\n"

    feedback += "* **Macro-Averaged (Class-based, unweighted):**\n"
    feedback += f"    * Precision: {metrics.get('macro_precision', 0.0):.4f}\n"
    feedback += f"    * Recall: {metrics.get('macro_recall', 0.0):.4f}\n"
    feedback += f"    * F1-Score: {metrics.get('macro_f1', 0.0):.4f}\n"

    feedback += "\n---\n**PER-CLASS METRICS**\n\n"
    
    # Per-class table
    per_class = metrics.get('per_class', {})
    if per_class:
        feedback += "| Label | Precision | Recall | F1-Score |\n"
        feedback += "|-------|-----------|--------|----------|\n"
        for label, m in per_class.items():
            feedback += f"| {label} | {m.get('precision', 0.0):.4f} | {m.get('recall', 0.0):.4f} | {m.get('f1', 0.0):.4f} |\n"

    feedback += "\n---\n**UNPREDICTED PAIRS**\n\n"
    feedback += "The following pairs were not predicted or predicted with an invalid relation:"
    if unpredicted_pairs:
        for i, pair in enumerate(unpredicted_pairs):
            feedback += f"{i+1}. ({pair[0].format_str()}, {pair[1].format_str()})\n"

    feedback += "\n---\n**TOP COMMON MISTAKES**\n\n"
    if formatted_common_mistakes:
        for i, mistake in enumerate(formatted_common_mistakes):
            feedback += f"{i+1}. {mistake}\n"


    feedback += "\n---\n**FULL CONFUSION MATRIX**\n\n(Rows = Gold, Columns = Predicted)\n\n"
    
    # Confusion matrix table
    header = "| | " + " | ".join(labels) + " |\n"
    separator = "|---|" + "---|---".join(["" for _ in labels]) + "|\n"
    feedback += header
    feedback += separator
    
    for gold_label in labels:
        row = f"| **{gold_label}** |"
        for pred_label in labels:
            row += f" {matrix[get_relation(gold_label)][get_relation(pred_label)]} |"
        feedback += row + "\n"
        
    return feedback


def gepa_tlink_metric(example: Any, pred: List[TLink], trace=None, pred_name=None, pred_trace=None) -> Dict[str, Any]:
    """
    Computes TLink metrics for GEPA, returning a score and formatted feedback.

    Args:
        example: An object with a 'gold_tlinks' attribute (List[TLink]).
        pred: The list of predicted TLink objects.
        trace: (Optional) Not used in this metric.
        pred_name: (Optional) Not used in this metric.
        pred_trace: (Optional) Not used in this metric.

    Returns:
        A dictionary with 'score' (micro_f1) and 'feedback' (string).
    """
    n_common_mistakes = 5
    gold_links = example.gold_tlinks

    
    # Handle tuple return from BatchTLinkPredictor (predicted_tlinks, unpredicted_pairs)
    if isinstance(pred, tuple):
        pred, unpredicted_pairs = pred
    else:
        unpredicted_pairs = []
    
    # 1. Compute the confusion matrix
    confusion_matrix = compute_confusion_matrix(pred, gold_links)
    relation_labels = sorted([r.name for r in (all_relations() + [Relations.UNKNOWN])])
    # 2. Compute all metrics from the matrix
    all_metrics = compute_metrics_from_matrix(confusion_matrix)
    
    # 3. Find common mistakes
    formatted_common_mistakes = get_n_common_mistakes(confusion_matrix, n=n_common_mistakes, format_for_feedback=True)
    
    # 4. Format the feedback
    feedback_string = _format_feedback(all_metrics, confusion_matrix, relation_labels, formatted_common_mistakes, unpredicted_pairs)
    
    # 5. Return score and feedback
    score = all_metrics.get('micro_f1', 0.0)
    if pred_name is None:
        return score
    return dspy.Prediction(score=score, feedback=feedback_string)



def create_tracked_metric(metric_func, predictor):
    """
    Create a wrapper around the metric function that tracks evaluation history.
    
    Args:
        metric_func: The original metric function to wrap
        predictor: The BatchTLinkPredictor being optimized
    
    Returns:
        Wrapped metric function that captures evaluation data
    """
    # Dictionary to accumulate data for current prompt candidate
    current_prompt_data = {
        'signature': None,
        'examples': [],
        'confusion_matrices': [],
        'timestamp': None
    }
    
    def tracked_metric(example: Any, pred: List[TLink], trace=None, pred_name=None, pred_trace=None):
        """Wrapped metric that captures evaluation data."""
        global OPTIMIZATION_HISTORY
        
        # Extract current prompt signature from predictor
        try:
            signature = predictor.classifier.predictors()[0].signature
            current_signature = {
                'instructions': signature.instructions,
                'input_fields': {name: field.desc for name, field in signature.input_fields.items()},
                'output_fields': {name: field.desc for name, field in signature.output_fields.items()}
            }
        except Exception as e:
            current_signature = {'error': f'Could not extract signature: {str(e)}'}
        
        # Handle tuple return from BatchTLinkPredictor
        gold_links = example.gold_tlinks
        if isinstance(pred, tuple):
            predicted_tlinks, unpredicted_pairs = pred
        else:
            predicted_tlinks = pred
            unpredicted_pairs = []
        
        # Compute metrics for this example
        confusion_matrix = compute_confusion_matrix(predicted_tlinks, gold_links)
        example_metrics = compute_metrics_from_matrix(confusion_matrix)
        
        # Store example data
        example_data = {
            'marked_text': example.marked_text,
            'entity_pairs': example.entity_pairs,
            'gold_tlinks': gold_links,
            'predicted_tlinks': predicted_tlinks,
            'unpredicted_pairs': unpredicted_pairs,
            'confusion_matrix': confusion_matrix,
            'metrics': example_metrics
        }
        
        # Check if this is a new prompt candidate (signature changed)
        if current_prompt_data['signature'] is None:
            # First evaluation
            current_prompt_data['signature'] = current_signature
            current_prompt_data['timestamp'] = time.time()
        elif current_prompt_data['signature'] != current_signature:
            # Signature changed - save previous prompt data and start new one
            if current_prompt_data['examples']:
                # Aggregate confusion matrix across all examples
                aggregated_cm = _aggregate_confusion_matrices(current_prompt_data['confusion_matrices'])
                aggregated_metrics = compute_metrics_from_matrix(aggregated_cm)
                
                prompt_candidate = {
                    'prompt_index': len(OPTIMIZATION_HISTORY),
                    'signature': current_prompt_data['signature'],
                    'examples': current_prompt_data['examples'],
                    'aggregated_confusion_matrix': aggregated_cm,
                    'aggregated_metrics': aggregated_metrics,
                    'timestamp': current_prompt_data['timestamp'],
                    'num_examples': len(current_prompt_data['examples'])
                }
                OPTIMIZATION_HISTORY.append(prompt_candidate)
            
            # Reset for new prompt
            current_prompt_data['signature'] = current_signature
            current_prompt_data['examples'] = []
            current_prompt_data['confusion_matrices'] = []
            current_prompt_data['timestamp'] = time.time()
        
        # Add current example to accumulator
        current_prompt_data['examples'].append(example_data)
        current_prompt_data['confusion_matrices'].append(confusion_matrix)
        
        # Call the original metric function
        result = metric_func(example, pred, trace=trace, pred_name=pred_name, pred_trace=pred_trace)
        
        return result
    
    # Store reference to finalize function
    def finalize_tracking():
        """Finalize tracking by saving the last prompt candidate."""
        global OPTIMIZATION_HISTORY
        if current_prompt_data['examples']:
            aggregated_cm = _aggregate_confusion_matrices(current_prompt_data['confusion_matrices'])
            aggregated_metrics = compute_metrics_from_matrix(aggregated_cm)
            
            prompt_candidate = {
                'prompt_index': len(OPTIMIZATION_HISTORY),
                'signature': current_prompt_data['signature'],
                'examples': current_prompt_data['examples'],
                'aggregated_confusion_matrix': aggregated_cm,
                'aggregated_metrics': aggregated_metrics,
                'timestamp': current_prompt_data['timestamp'],
                'num_examples': len(current_prompt_data['examples'])
            }
            OPTIMIZATION_HISTORY.append(prompt_candidate)
    
    tracked_metric.finalize_tracking = finalize_tracking
    
    return tracked_metric


def _aggregate_confusion_matrices(confusion_matrices: List[Dict]) -> Dict:
    """Aggregate multiple confusion matrices into one."""
    if not confusion_matrices:
        return {}
    
    all_rels = sorted(all_relations() + [Relations.UNKNOWN], key=lambda r: r.name)
    aggregated = {g_rel: {p_rel: 0 for p_rel in all_rels} for g_rel in all_rels}
    
    for cm in confusion_matrices:
        for gold_rel, pred_dict in cm.items():
            for pred_rel, count in pred_dict.items():
                aggregated[gold_rel][pred_rel] += count
    
    return aggregated


def setup_gepa_optimizer(metric_func, reflection_model_label: str = "GPT OSS 120B", openrouter_client: bool = False, track_history: bool = False, predictor=None):
    """
    Configure GEPA optimizer for the simplified approach.
    
    Args:
        metric_func: The feedback metric function to use
        reflection_model_label: Model to use for reflection
        openrouter_client: Whether to use OpenRouter client
        track_history: Whether to track optimization history
        predictor: The predictor being optimized (required if track_history=True)
    
    Returns:
        Configured GEPA optimizer (and tracked_metric if track_history=True)
    """
    print(f"Setting up GEPA optimizer with reflection model: {reflection_model_label}")
    if track_history:
        print("  History tracking: ENABLED")
        global OPTIMIZATION_HISTORY
        OPTIMIZATION_HISTORY.clear()  # Clear any previous history
    
    # Load model settings for reflection LM
    with open("models_settings.json", "r") as f:
        models_settings = json.load(f)
    
    reflection_settings = models_settings[reflection_model_label]
    if openrouter_client:
        reflection_lm = OpenRouterClient(model=reflection_settings["model_name"], 
                                temperature=reflection_settings["temperature"],
                                max_tokens=reflection_settings["max_tokens"], 
                                api_key=os.getenv(reflection_settings["api_key_name"]), 
                                base_url=reflection_settings.get("api_base_url"), 
                                stream=False, 
                                provider=reflection_settings.get("provider"))
    else:
        reflection_lm = dspy.LM(
            model=reflection_settings["model_name"],
            api_key=os.getenv(reflection_settings["api_key_name"]),
            base_url=reflection_settings.get("api_base_url"),
            temperature=reflection_settings["temperature"],
            max_tokens=reflection_settings["max_tokens"]
        )
    
    # Use tracked metric if history tracking is enabled
    actual_metric = metric_func
    tracked_metric_wrapper = None
    if track_history:
        if predictor is None:
            raise ValueError("predictor must be provided when track_history=True")
        tracked_metric_wrapper = create_tracked_metric(metric_func, predictor)
        actual_metric = tracked_metric_wrapper
    
    # Configure GEPA with light budget for quick experimentation
    optimizer = dspy.GEPA(
        metric=actual_metric,
        auto="medium",  # Quick experimentation mode
        reflection_lm=reflection_lm,
        num_threads=4,  # Parallel evaluation
        candidate_selection_strategy="pareto",  # Maintain diversity
        add_format_failure_as_feedback=True
    )
    
    print("GEPA optimizer configured successfully")
    
    if track_history:
        return optimizer, tracked_metric_wrapper
    return optimizer


def evaluate_predictor(predictor, examples: List[dspy.Example], metric_func, max_examples: int = None):
    """
    Evaluate the predictor on a set of examples.
    
    Args:
        predictor: The BatchTLinkPredictor to evaluate
        examples: List of examples to evaluate on
        metric_func: Metric function to use for evaluation
        max_examples: Maximum number of examples to evaluate
    
    Returns:
        Tuple of (average_score, individual_scores)
    """
    scores = []
    if max_examples is None:
        examples_to_eval = examples
    else:
        examples_to_eval = examples[:max_examples]
    
    print(f"Evaluating predictor on {len(examples_to_eval)} examples out of {len(examples)} total examples...")
    
    for i, example in enumerate(examples_to_eval):
        try:
            # Get predictions
            predicted_tlinks = predictor(
                marked_text=example.marked_text,
                entity_pairs=example.entity_pairs,
                guidelines=example.guidelines
            )
            
            # Evaluate with metric
            # Pass the example directly since the metric now handles both formats
            result = metric_func(example, predicted_tlinks)
            scores.append(result.score)
            
            if i < 3:  # Show feedback for first few examples
                print(f"Example {i+1} score: {result.score:.3f}")
                print(f"Feedback preview: {result.feedback[:200]}...")
                print()
            
        except Exception as e:
            print(f"Error evaluating example {i+1}: {e}")
            scores.append(0.0)
    
    avg_score = sum(scores) / len(scores) if scores else 0.0
    return avg_score, scores


def run_simplified_gepa_optimization(student_model_label: str = "GPT OSS 120B", reflection_model_label: str = "Gemini 3"):
    """
    Main function to run simplified GEPA optimization.
    """
    print("="*80)
    print("Simplified GEPA Temporal Link Classification Optimization")
    print("="*80)
    
    # Configure student model (cheaper for execution)
    student_model_label = "GPT OSS 120B"    
    print(f"Configuring student model: {student_model_label}")
    
    success = configure_dspy_llm(
        model_label=student_model_label,
        openrouter_client=True
    )
    if not success:
        raise Exception(f"Failed to configure student model: {student_model_label}")
    
    # Load dataset
    print("Loading timebank dataset...")
    with open("timebankNT_docs.pkl", "rb") as f:
        timebank_docs = pickle.load(f)
    
    # Create batch examples
    print("Creating batch-level training examples...")
    batch_examples = create_batch_examples(
        timebank_docs, 
        batch_size=100,
        # max_batches_per_doc=10
    )
    
    if len(batch_examples) == 0:
        raise Exception("No batch examples created")
    
    # Split into train/val
    train_examples, val_examples = split_batch_examples(batch_examples, train_ratio=0.7)
    
    if len(train_examples) == 0 or len(val_examples) == 0:
        raise Exception("Dataset split resulted in empty train or validation set")
    
    # Create unoptimized predictor
    print("Creating BatchTLinkPredictor...")
    unoptimized_predictor = BatchTLinkPredictor()
    
    # Run baseline evaluation
    print("\nRunning baseline evaluation...")
    baseline_avg, baseline_scores = evaluate_predictor(
        unoptimized_predictor, 
        val_examples, 
        gepa_tlink_metric,
        # max_examples=5 # TODO: remove this
        max_examples=50 
    )
    print(f"Baseline average score: {baseline_avg:.3f}")
    
    # Setup GEPA optimizer
    print("\nSetting up GEPA optimizer...")
    optimizer = setup_gepa_optimizer(gepa_tlink_metric, reflection_model_label="MiniMax M2", openrouter_client=True)
    
    # Run GEPA compilation
    print("\n" + "="*50)
    print("Starting GEPA Optimization...")
    print("="*50)
    
    start_time = time.time()
    
    # Initialize optimized_predictor to None to detect failures
    optimized_predictor = None
    compilation_successful = False
    
    try:
        # Split training examples into train/val for GEPA (70:30)
        
        # TODO: remove this
        train_examples = train_examples[:300]
        # Split train_subset into 70% train, 30% val for GEPA
        split_idx = int(len(train_examples) * 0.8)
        gepa_trainset = train_examples[:split_idx]
        gepa_valset = train_examples[split_idx:]
        
        print(f"GEPA using {len(gepa_trainset)} training examples and {len(gepa_valset)} validation examples")
        print(f"Will test on {len(val_examples)} separate test examples")
        
        optimized_predictor = optimizer.compile(
            student=unoptimized_predictor,
            trainset=gepa_trainset,
            valset=gepa_valset
        )
        
        compilation_time = time.time() - start_time
        print(f"✅ GEPA compilation completed successfully in {compilation_time:.2f} seconds")
        compilation_successful = True
        
    except Exception as e:
        print(f"❌ Error during GEPA compilation: {e}")
        print(f"Error type: {type(e)}")
        import traceback
        traceback.print_exc()
        print("\n⚠️  GEPA optimization failed - using unoptimized predictor")
        optimized_predictor = unoptimized_predictor
        compilation_successful = False
    
    # Run optimized evaluation
    print("\nRunning optimized evaluation...")
    optimized_avg, optimized_scores = evaluate_predictor(
        optimized_predictor, 
        val_examples, 
        gepa_tlink_metric,
        # max_examples=5 # TODO: remove this
        max_examples=40 
    )
    print(f"Optimized average score: {optimized_avg:.3f}")
    
    # Show improvement
    improvement = optimized_avg - baseline_avg
    print(f"\nImprovement: {improvement:+.3f} ({improvement/baseline_avg*100:+.1f}%)" if baseline_avg > 0 else "N/A")
    
    # Display and save optimized prompts FIRST (most important)
    print("\n" + "="*50)
    print("Optimized Prompts:")
    print("="*50)
    
    optimized_signature_info = None
    try:
        # Access the optimized classifier prompt
        signature = optimized_predictor.classifier.predictors()[0].signature
        classifier_prompt = signature.instructions
        print("Classifier Instructions:")
        print(classifier_prompt)
        print()
        
        # Show input/output field descriptions
        print("Input Fields:")
        for field_name, field in signature.input_fields.items():
            print(f"  {field_name}: {field.desc}")
        
        print("\nOutput Fields:")
        for field_name, field in signature.output_fields.items():
            print(f"  {field_name}: {field.desc}")
            
        # Save optimized signature for inspection
        optimized_signature_info = {
            "instructions": classifier_prompt,
            "input_fields": {name: field.desc for name, field in signature.input_fields.items()},
            "output_fields": {name: field.desc for name, field in signature.output_fields.items()}
        }
        
        with open("optimized_batch_classifier_signature_2.json", "w") as f:
            json.dump(optimized_signature_info, f, indent=2)
        
        print("\n✓ Saved optimized_batch_classifier_signature_2.json")
            
    except Exception as e:
        print(f"❌ Could not display optimized prompts: {e}")
        print("This might indicate the optimization failed")
    
    # Save predictor with better error handling
    if compilation_successful:
        print("\n✅ Saving GEPA-optimized predictor...")
        save_filename = "optimized_batch_tlink_predictor.pkl"
        try:
            optimized_predictor.save(save_filename)
            print(f"✓ Saved optimized predictor to {save_filename}")
        except Exception as e:
            print(f"❌ Error saving optimized predictor: {e}")
    
    print("\n" + "="*80)
    print("Simplified GEPA Optimization Complete!")
    print("="*80)
    
    return optimized_predictor, baseline_avg, optimized_avg


if __name__ == "__main__":
    # Set random seeds for reproducibility
    random.seed(42)
    
    try:
        optimized_predictor, baseline_score, optimized_score = run_simplified_gepa_optimization()
        
        print(f"\nFinal Results:")
        print(f"Baseline Score: {baseline_score:.3f}")
        print(f"Optimized Score: {optimized_score:.3f}")
        print(f"Improvement: {optimized_score - baseline_score:+.3f}")
        print("ended")
        
    except KeyboardInterrupt:
        print("\nOptimization interrupted by user")
    except Exception as e:
        print(f"\nOptimization failed with error: {e}")
        import traceback
        traceback.print_exc()
