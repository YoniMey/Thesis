"""
Convert old isolation experiment JSON format to new IsolatedExperimentResults format.

Old format:
{
    "model": "...",
    "isolation_threshold": 0.8,
    "docs": {
        "doc_name": {
            "metrics": {"accuracy", "precision", "recall", "f1", "tp", "fp", "tn", "fn"},
            "details": [{"entity", "gt", "pred", "status", "confidence", "explanation"}, ...],
            "duration": float
        }
    },
    "overall_metrics": {"accuracy", "precision", "recall", "f1", "tp", "fp", "tn", "fn"}
}

New format (IsolatedExperimentResults.to_json()):
{
    "id": "...",
    "mode": "isolated",
    "modelName": "...",
    "batchSize": 10,
    "isOptimized": false,
    "isolation_threshold": 0.8,
    "globalMetrics": {
        "accuracy", "precision", "recall", "f1",
        "tp", "fp", "tn", "fn",
        "totalDocs", "totalTime", "totalLLMCalls", "totalEntities",
        "isolationRateGT", "isolationRatePred",
        "confusionMatrix", "avgConfidenceTP/FP/TN/FN"
    },
    "documents": [
        {
            "id", "name", "mode", "metrics", "confusion_matrix",
            "num_entities", "num_events", "num_timexes",
            "entity_predictions": {...},
            "metadata": {...},
            "run_data": {...}
        }
    ],
    "doc_summaries": [...]
}
"""

import json
import os
from pathlib import Path
import hashlib
from tre.utils.data_utils import load_dataset


def convert_isolation_json(old_json_path: str, output_dir: str = None, batch_size: int = 10, docs_dict = None):
    """Convert old isolation JSON to new format."""

    print(f"Converting: {old_json_path}")

    with open(old_json_path, 'r', encoding='utf-8') as f:
        old_data = json.load(f)

    model = old_data.get('model', 'Unknown')
    isolation_threshold = old_data.get('isolation_threshold', 0.8)
    old_docs = old_data.get('docs', {})
    overall_metrics = old_data.get('overall_metrics', {})

    # Generate a unique ID
    docs_names = "_".join(sorted(old_docs.keys()))
    docs_hash = hashlib.md5(docs_names.encode()).hexdigest()[:8]
    exp_id = f"{model.replace(' ', '_')}_iso_{docs_hash}"

    # Build documents list
    documents = []
    doc_summaries = []
    total_running_time = 0.0
    total_entities = 0
    total_gt_isolated = 0
    total_pred_isolated = 0

    # Track confidence by status
    conf_tp, conf_fp, conf_tn, conf_fn = [], [], [], []

    for doc_name, doc_data in old_docs.items():
        doc_metrics = doc_data.get('metrics', {})
        details = doc_data.get('details', [])
        duration = doc_data.get('duration', 0.0)

        total_running_time += duration
        num_entities = len(details)
        total_entities += num_entities

        # Convert details to entity_predictions format
        entity_predictions = {}
        num_events = 0
        num_timexes = 0
        doc_gt_isolated = 0
        doc_pred_isolated = 0

        for detail in details:
            entity_str = detail.get('entity', '')
            gt_isolated = detail.get('gt', False)
            pred_isolated = detail.get('pred', False)
            confidence = detail.get('confidence', 0.0)
            status = detail.get('status', '')
            explanation = detail.get('explanation', '')

            # Determine entity type from entity string (e.g., "released(0)" is event, "t0" is timex)
            entity_type = 'Event'
            if entity_str.startswith('t') and '(' not in entity_str:
                entity_type = 'Timex'
                num_timexes += 1
            else:
                num_events += 1

            if gt_isolated:
                doc_gt_isolated += 1
                total_gt_isolated += 1
            if pred_isolated:
                doc_pred_isolated += 1
                total_pred_isolated += 1

            # Track confidence by status
            if status == 'TP':
                conf_tp.append(confidence)
            elif status == 'FP':
                conf_fp.append(confidence)
            elif status == 'TN':
                conf_tn.append(confidence)
            elif status == 'FN':
                conf_fn.append(confidence)

            entity_predictions[entity_str] = {
                "entity_id": entity_str,
                "entity_text": entity_str.split('(')[0] if '(' in entity_str else entity_str,
                "entity_type": entity_type,
                "offsets": [-1, -1],  # Not available in old format
                "gt_isolated": gt_isolated,
                "pred_isolated": pred_isolated,
                "confidence_score": confidence,
                "explanation": explanation,
                "status": status
            }

        # Build confusion matrix (2x2)
        tp = doc_metrics.get('tp', 0)
        fp = doc_metrics.get('fp', 0)
        tn = doc_metrics.get('tn', 0)
        fn = doc_metrics.get('fn', 0)
        confusion_matrix = [[tp, fn], [fp, tn]]

        doc_id = f"{model.replace(' ', '_')}_iso_{doc_name}"

        # Get text_content from original document if available
        text_content = None
        if docs_dict and doc_name in docs_dict:
            orig_doc = docs_dict[doc_name]
            if hasattr(orig_doc, 'text'):
                text_content = orig_doc.text

        doc_entry = {
            "id": doc_id,
            "name": doc_name,
            "mode": "isolated",
            "metrics": {
                "accuracy": doc_metrics.get('accuracy', 0.0),
                "precision": doc_metrics.get('precision', 0.0),
                "recall": doc_metrics.get('recall', 0.0),
                "f1": doc_metrics.get('f1', 0.0),
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn
            },
            "confusion_matrix": confusion_matrix,
            "num_entities": num_entities,
            "num_events": num_events,
            "num_timexes": num_timexes,
            "num_gt_isolated": doc_gt_isolated,
            "num_pred_isolated": doc_pred_isolated,
            "entity_predictions": entity_predictions,
            "metadata": {
                "numEvents": num_events,
                "numTimexes": num_timexes
            },
            "run_data": {
                "running_time": duration
            }
        }

        # Add text_content if available
        if text_content:
            doc_entry["text_content"] = text_content

        documents.append(doc_entry)

        doc_summaries.append({
            "doc_name": doc_name,
            "num_entities": num_entities,
            "accuracy": doc_metrics.get('accuracy', 0.0),
            "f1": doc_metrics.get('f1', 0.0),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn
        })

    # Calculate average confidences
    avg_conf_tp = sum(conf_tp) / len(conf_tp) if conf_tp else 0.0
    avg_conf_fp = sum(conf_fp) / len(conf_fp) if conf_fp else 0.0
    avg_conf_tn = sum(conf_tn) / len(conf_tn) if conf_tn else 0.0
    avg_conf_fn = sum(conf_fn) / len(conf_fn) if conf_fn else 0.0

    # Build global confusion matrix
    global_tp = overall_metrics.get('tp', 0)
    global_fp = overall_metrics.get('fp', 0)
    global_tn = overall_metrics.get('tn', 0)
    global_fn = overall_metrics.get('fn', 0)
    global_confusion_matrix = [[global_tp, global_fn], [global_fp, global_tn]]

    # Estimate LLM calls
    total_llm_calls = (total_entities + batch_size - 1) // batch_size

    # Build new format
    new_data = {
        "id": exp_id,
        "mode": "isolated",
        "modelName": model,
        "batchSize": batch_size,
        "isOptimized": False,
        "isolation_threshold": isolation_threshold,
        "globalMetrics": {
            "accuracy": overall_metrics.get('accuracy', 0.0),
            "precision": overall_metrics.get('precision', 0.0),
            "recall": overall_metrics.get('recall', 0.0),
            "f1": overall_metrics.get('f1', 0.0),
            "tp": global_tp,
            "fp": global_fp,
            "tn": global_tn,
            "fn": global_fn,
            "totalDocs": len(documents),
            "totalTime": total_running_time,
            "totalLLMCalls": total_llm_calls,
            "totalEntities": total_entities,
            "isolationRateGT": total_gt_isolated / total_entities if total_entities > 0 else 0.0,
            "isolationRatePred": total_pred_isolated / total_entities if total_entities > 0 else 0.0,
            "confusionMatrix": global_confusion_matrix,
            "avgConfidenceTP": avg_conf_tp,
            "avgConfidenceFP": avg_conf_fp,
            "avgConfidenceTN": avg_conf_tn,
            "avgConfidenceFN": avg_conf_fn
        },
        "documents": documents,
        "doc_summaries": doc_summaries
    }

    # Save to output directory
    if output_dir is None:
        output_dir = os.path.dirname(old_json_path)

    os.makedirs(output_dir, exist_ok=True)

    # Use same filename but with new format marker
    old_filename = os.path.basename(old_json_path)
    new_filename = old_filename  # Keep same name, just replace content
    output_path = os.path.join(output_dir, new_filename)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(new_data, f, indent=2)

    print(f"  Saved: {output_path}")
    print(f"  - ID: {exp_id}")
    print(f"  - Documents: {len(documents)}")
    print(f"  - Total entities: {total_entities}")
    print(f"  - Accuracy: {overall_metrics.get('accuracy', 0):.4f}")

    return new_data


def main():
    """Convert all isolation experiment JSONs."""

    isolation_dir = Path("results/isolation_experiments")

    if not isolation_dir.exists():
        print(f"Directory not found: {isolation_dir}")
        return

    json_files = list(isolation_dir.glob("*.json"))

    if not json_files:
        print(f"No JSON files found in {isolation_dir}")
        return

    # Load original documents to get text content
    print("Loading original documents...")
    try:
        docs_dict = load_dataset(path=r"data\TimebankNT\timebankNT_docs_clean.pkl")
        print(f"Loaded {len(docs_dict)} documents")
    except Exception as e:
        print(f"Warning: Could not load original documents: {e}")
        print("Conversion will proceed without text content")
        docs_dict = None

    print(f"Found {len(json_files)} isolation experiment files")
    print("=" * 60)

    for json_file in json_files:
        try:
            convert_isolation_json(str(json_file), docs_dict=docs_dict)
            print()
        except Exception as e:
            print(f"  Error: {e}")
            import traceback
            traceback.print_exc()

    print("=" * 60)
    print("Conversion complete!")


if __name__ == "__main__":
    main()
