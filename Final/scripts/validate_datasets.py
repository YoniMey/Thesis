from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tre.domain.document import Document
from tre.domain.entities import Event, EventInstance, Timex
from tre.domain.temporal_relations import Relations
from tre.utils.data_utils import LegacyUnpickler


class DatasetSpec(NamedTuple):
    filename: str
    expected_docs: int
    start_point: bool


DATASET_SPECS: List[DatasetSpec] = [
    DatasetSpec("timebankNT.pkl", 35, False),
    DatasetSpec("timebankNT_start_point.pkl", 36, True),
    DatasetSpec("timebank_dense.pkl", 36, False),
    DatasetSpec("timebank_dense_start_point.pkl", 36, True),
    DatasetSpec("timebank_corrected.pkl", 183, False),
    DatasetSpec("timebank_corrected_start_point.pkl", 183, True),
    DatasetSpec("matres_timebank.pkl", 182, True),
    DatasetSpec("matres_platinum.pkl", 20, True),
]


def _endpoint_exists_in_doc(endpoint: object, event_ids: set[str], timex_ids: set[str]) -> bool:
    if isinstance(endpoint, Timex):
        return endpoint.id in timex_ids
    if isinstance(endpoint, Event):
        return endpoint.id in event_ids
    if isinstance(endpoint, EventInstance):
        return endpoint.event is not None and endpoint.event.id in event_ids
    return False


def _load_dataset(path: Path) -> Dict[str, Document]:
    with open(path, "rb") as handle:
        return LegacyUnpickler(handle).load()


def validate_dataset(path: Path, spec: DatasetSpec, strict_counts: bool = True) -> List[str]:
    errors: List[str] = []

    if not path.exists():
        return [f"{spec.filename}: file missing"]

    try:
        dataset = _load_dataset(path)
    except (pickle.UnpicklingError, AttributeError, EOFError, ModuleNotFoundError, ImportError, TypeError, ValueError) as error:
        return [f"{spec.filename}: failed to load ({type(error).__name__}: {error})"]

    if not isinstance(dataset, dict):
        errors.append(f"{spec.filename}: expected dict[str, Document], got {type(dataset).__name__}")
        return errors

    if strict_counts and len(dataset) != spec.expected_docs:
        errors.append(
            f"{spec.filename}: expected {spec.expected_docs} docs, found {len(dataset)}"
        )

    for key, doc in dataset.items():
        if not isinstance(doc, Document):
            errors.append(f"{spec.filename}: key '{key}' is not a Document (got {type(doc).__name__})")
            continue

        if doc.name != key:
            errors.append(f"{spec.filename}: dict key '{key}' != doc.name '{doc.name}'")

        if doc.start_point != spec.start_point:
            errors.append(
                f"{spec.filename}/{doc.name}: start_point={doc.start_point}, expected {spec.start_point}"
            )

        if getattr(doc, "tlink_closure", None) is None:
            errors.append(f"{spec.filename}/{doc.name}: missing tlink_closure")

        event_ids = {entity.id for entity in doc.entities if isinstance(entity, Event)}
        timex_ids = {entity.id for entity in doc.entities if isinstance(entity, Timex)}

        tlink_ids: set[str] = set()
        for tlink in doc.tlinks:
            if not isinstance(tlink.relation, Relations):
                errors.append(
                    f"{spec.filename}/{doc.name}: tlink '{tlink.id}' has non-Relations relation ({type(tlink.relation).__name__})"
                )
                continue

            if spec.start_point and tlink.relation in {Relations.INCLUDES, Relations.IS_INCLUDED}:
                errors.append(
                    f"{spec.filename}/{doc.name}: interval relation {tlink.relation.name} found in start-point dataset"
                )

            if not _endpoint_exists_in_doc(tlink.source, event_ids, timex_ids):
                errors.append(
                    f"{spec.filename}/{doc.name}: tlink '{tlink.id}' source endpoint missing from doc.entities"
                )
            if not _endpoint_exists_in_doc(tlink.target, event_ids, timex_ids):
                errors.append(
                    f"{spec.filename}/{doc.name}: tlink '{tlink.id}' target endpoint missing from doc.entities"
                )

            if tlink.id in tlink_ids:
                errors.append(f"{spec.filename}/{doc.name}: duplicate tlink id '{tlink.id}'")
            tlink_ids.add(tlink.id)

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate TRE dataset pickle integrity")
    parser.add_argument(
        "--datasets-dir",
        default=str(PROJECT_ROOT / "data" / "datasets"),
        help="Directory containing dataset .pkl files",
    )
    parser.add_argument(
        "--no-strict-counts",
        action="store_true",
        help="Skip exact expected document count checks",
    )
    parser.add_argument(
        "--max-errors-per-dataset",
        type=int,
        default=25,
        help="Maximum number of errors to print per dataset",
    )
    args = parser.parse_args()

    datasets_dir = Path(args.datasets_dir)
    strict_counts = not args.no_strict_counts

    print("=" * 88)
    print(f"Validating datasets in: {datasets_dir}")
    print(f"Strict expected counts: {strict_counts}")
    print("=" * 88)

    total_errors = 0

    for spec in DATASET_SPECS:
        dataset_path = datasets_dir / spec.filename
        errors = validate_dataset(dataset_path, spec=spec, strict_counts=strict_counts)

        if errors:
            total_errors += len(errors)
            print(f"[FAIL] {spec.filename} - {len(errors)} issue(s)")
            for error in errors[: args.max_errors_per_dataset]:
                print(f"  - {error}")
            if len(errors) > args.max_errors_per_dataset:
                print(f"  ... truncated {len(errors) - args.max_errors_per_dataset} additional issue(s)")
        else:
            print(f"[PASS] {spec.filename}")

    print("=" * 88)
    if total_errors:
        print(f"Validation failed with {total_errors} total issue(s)")
        return 1

    print("All datasets passed integrity checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
