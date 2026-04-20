"""
Build all experiment datasets from raw sources.

Outputs (in data/datasets/):
- timebankNT.pkl
- timebankNT_start_point.pkl
- timebank_dense.pkl
- timebank_dense_start_point.pkl
- timebank_corrected.pkl
- timebank_corrected_start_point.pkl
- matres_timebank.pkl
- matres_platinum.pkl
"""

import json
import pickle
import sys
import argparse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from tqdm import tqdm

# Add project root and src for imports when run as standalone script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tieval.datasets import read as tieval_read

from tre.domain.document import Document
from tre.domain.entities import Event, EventInstance, Timex, TLink
from tre.domain.temporal_relations import Relations


DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATASETS_DIR = PROJECT_ROOT / "data" / "datasets"

ALL_DATASET_KEYS = {
    "timebankNT",
    "timebankNT_start_point",
    "timebank_dense",
    "timebank_dense_start_point",
    "timebank_corrected",
    "timebank_corrected_start_point",
    "matres_timebank",
    "matres_platinum",
}

MATRES_RELATION_MAP: Dict[str, Relations] = {
    "BEFORE": Relations.BEFORE,
    "AFTER": Relations.AFTER,
    "EQUAL": Relations.SIMULTANEOUS,
    "VAGUE": Relations.UNKNOWN_START_POINT,
}

MATRES_DOC_ALIASES = {
    "nyt_20130321_sarcozy": "nyt_20130321_sarkozy",
}


@dataclass
class TimebankMetadata:
    doc_name: str
    events: Dict[str, Dict[str, Any]]
    instances: Dict[str, Dict[str, Any]]
    timexes: Dict[str, Dict[str, Any]]
    signals: Dict[str, Dict[str, Any]]


def parse_timebank_tml(file_path: Path) -> Optional[TimebankMetadata]:
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
    except ET.ParseError as error:
        print(f"Warning: Failed to parse {file_path}: {error}")
        return None

    doc_name = file_path.stem

    events: Dict[str, Dict[str, Any]] = {}
    for event_elem in root.findall(".//EVENT"):
        eid = event_elem.attrib.get("eid")
        if not eid:
            continue
        events[eid] = {
            "eid": eid,
            "class_": event_elem.attrib.get("class"),
            "text": event_elem.text.strip() if event_elem.text else None,
        }

    instances: Dict[str, Dict[str, Any]] = {}
    for inst_elem in root.findall(".//MAKEINSTANCE"):
        eiid = inst_elem.attrib.get("eiid")
        event_id = inst_elem.attrib.get("eventID")
        if not eiid:
            continue
        instances[eiid] = {
            "eiid": eiid,
            "event_id": event_id,
            "tense": inst_elem.attrib.get("tense"),
            "aspect": inst_elem.attrib.get("aspect"),
            "polarity": inst_elem.attrib.get("polarity"),
            "pos": inst_elem.attrib.get("pos"),
            "modality": inst_elem.attrib.get("modality"),
        }

    timexes: Dict[str, Dict[str, Any]] = {}
    for timex_elem in root.findall(".//TIMEX3"):
        tid = timex_elem.attrib.get("tid")
        if not tid:
            continue
        function_in_doc = timex_elem.attrib.get("functionInDocument")
        timexes[tid] = {
            "tid": tid,
            "timex_type": timex_elem.attrib.get("type"),
            "value": timex_elem.attrib.get("value"),
            "temporalFunction": timex_elem.attrib.get("temporalFunction"),
            "functionInDocument": function_in_doc,
            "text": timex_elem.text.strip() if timex_elem.text else None,
            "is_dct": function_in_doc == "CREATION_TIME",
        }

    signals: Dict[str, Dict[str, Any]] = {}
    for signal_elem in root.findall(".//SIGNAL"):
        sid = signal_elem.attrib.get("sid")
        if not sid:
            continue
        signals[sid] = {
            "sid": sid,
            "text": signal_elem.text.strip() if signal_elem.text else None,
        }

    return TimebankMetadata(
        doc_name=doc_name,
        events=events,
        instances=instances,
        timexes=timexes,
        signals=signals,
    )


def load_all_timebank_metadata(timebank_dir: Path) -> Dict[str, TimebankMetadata]:
    metadata_dict: Dict[str, TimebankMetadata] = {}
    tml_files = [
        path for path in timebank_dir.glob("*.tml")
        if not path.name.endswith(".orig") and not path.name.endswith(".rej")
    ]

    print(f"Loading metadata from {timebank_dir} ({len(tml_files)} files)")
    for tml_file in tml_files:
        metadata = parse_timebank_tml(tml_file)
        if metadata:
            metadata_dict[metadata.doc_name] = metadata

    print(f"Loaded metadata for {len(metadata_dict)} documents")
    return metadata_dict


def enrich_document_with_metadata(doc: Document, tb_metadata: Optional[TimebankMetadata]) -> None:
    if tb_metadata is None:
        return

    tb_events_by_text: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for eid, data in tb_metadata.events.items():
        text = (data.get("text") or "").lower().strip()
        if text:
            tb_events_by_text[text] = (eid, data)

    eid_to_instance: Dict[str, Dict[str, Any]] = {}
    for _, inst_data in tb_metadata.instances.items():
        event_id = inst_data.get("event_id")
        if event_id and event_id not in eid_to_instance:
            eid_to_instance[event_id] = inst_data

    tb_timexes_by_text: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for tid, data in tb_metadata.timexes.items():
        text = (data.get("text") or "").lower().strip()
        if text:
            tb_timexes_by_text[text] = (tid, data)

    for entity in doc.entities:
        if isinstance(entity, Event):
            tb_event = None
            matched_eid = None

            if entity.id in tb_metadata.events:
                matched_eid = entity.id
                tb_event = tb_metadata.events[entity.id]
            elif f"e{entity.id}" in tb_metadata.events:
                matched_eid = f"e{entity.id}"
                tb_event = tb_metadata.events[matched_eid]
            else:
                entity_text = (entity.text or "").lower().strip()
                if entity_text in tb_events_by_text:
                    matched_eid, tb_event = tb_events_by_text[entity_text]

            if tb_event:
                if entity.class_ is None and tb_event.get("class_"):
                    entity.class_ = tb_event["class_"]

                if matched_eid and matched_eid in eid_to_instance:
                    inst = eid_to_instance[matched_eid]
                    if entity.tense is None and inst.get("tense"):
                        entity.tense = inst["tense"]
                    if entity.pos is None and inst.get("pos"):
                        entity.pos = inst["pos"]
                    if not hasattr(entity, "aspect") or entity.aspect is None:
                        entity.aspect = inst.get("aspect")
                    if not hasattr(entity, "polarity") or entity.polarity is None:
                        entity.polarity = inst.get("polarity")
                    if not hasattr(entity, "modality") or entity.modality is None:
                        entity.modality = inst.get("modality")

        elif isinstance(entity, Timex):
            tb_timex = None
            if entity.id in tb_metadata.timexes:
                tb_timex = tb_metadata.timexes[entity.id]
            elif f"t{entity.id}" in tb_metadata.timexes:
                tb_timex = tb_metadata.timexes[f"t{entity.id}"]
            else:
                entity_text = (entity.text or "").lower().strip()
                if entity_text in tb_timexes_by_text:
                    _, tb_timex = tb_timexes_by_text[entity_text]

            if tb_timex:
                if entity.timex_type is None and tb_timex.get("timex_type"):
                    entity.timex_type = tb_timex["timex_type"]
                if entity.value is None and tb_timex.get("value"):
                    entity.value = tb_timex["value"]


def print_metadata_statistics(documents: Iterable[Document]) -> None:
    total_events = 0
    events_with_class = 0
    events_with_tense = 0
    events_with_pos = 0

    total_timexes = 0
    timexes_with_type = 0
    timexes_with_value = 0

    total_tlinks = 0

    for doc in documents:
        total_tlinks += len(doc.tlinks)
        for entity in doc.entities:
            if isinstance(entity, Event):
                total_events += 1
                if entity.class_:
                    events_with_class += 1
                if entity.tense:
                    events_with_tense += 1
                if entity.pos:
                    events_with_pos += 1
            elif isinstance(entity, Timex):
                total_timexes += 1
                if entity.timex_type:
                    timexes_with_type += 1
                if entity.value:
                    timexes_with_value += 1

    print("  Metadata coverage:")
    if total_events:
        print(f"    Events: {total_events}")
        print(f"      class_: {events_with_class} ({100 * events_with_class / total_events:.1f}%)")
        print(f"      tense:  {events_with_tense} ({100 * events_with_tense / total_events:.1f}%)")
        print(f"      pos:    {events_with_pos} ({100 * events_with_pos / total_events:.1f}%)")
    if total_timexes:
        print(f"    Timexes: {total_timexes}")
        print(f"      type:  {timexes_with_type} ({100 * timexes_with_type / total_timexes:.1f}%)")
        print(f"      value: {timexes_with_value} ({100 * timexes_with_value / total_timexes:.1f}%)")
    print(f"  Total TLinks: {total_tlinks}")


def save_dataset(dataset: Dict[str, Document], output_path: Path, name: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as handle:
        pickle.dump(dataset, handle)
    print(f"Saved {name}: {len(dataset)} docs -> {output_path}")
    print_metadata_statistics(dataset.values())


def _convert_relation_to_start_point(relation: Relations) -> Relations:
    # Match nt2tml start-point behavior: produce a single start-point relation
    # (BEFORE/AFTER/SIMULTANEOUS) or VAGUE (UNKNOWN_START_POINT).
    if relation == Relations.BEFORE:
        return Relations.BEFORE
    if relation == Relations.AFTER:
        return Relations.AFTER
    if relation == Relations.SIMULTANEOUS:
        return Relations.SIMULTANEOUS

    # Start-point projection of interval-only relations.
    if relation == Relations.INCLUDES:
        return Relations.BEFORE
    if relation == Relations.IS_INCLUDED:
        return Relations.AFTER

    # UNKNOWN/compound relations become vague in start-point mode.
    return Relations.UNKNOWN_START_POINT


def _convert_document_tlinks_to_start_point(doc: Document) -> None:
    converted_tlinks: set[TLink] = set()

    for tlink in doc.tlinks:
        new_relation = _convert_relation_to_start_point(tlink.relation)
        converted_tlinks.add(
            TLink(
                source=tlink.source,
                target=tlink.target,
                relation=new_relation,
                explanation=tlink.explanation,
                confidence_score=tlink.confidence_score,
                calibrated_confidence_score=tlink.calibrated_confidence_score,
            )
        )

    doc.start_point = True
    doc.tlinks = converted_tlinks
    doc.tlinks = doc._modify_tlinks()
    doc.tlink_closure = doc.create_closure()
    doc._identify_isolated_entities()


def _build_document_from_file_with_mode(file_path: str, start_point: bool) -> Document:
    # Build in full-interval mode first, then explicitly convert if needed.
    doc = Document(
        html_path=file_path,
        create_closure=False,
        start_point=False,
    )
    if start_point:
        _convert_document_tlinks_to_start_point(doc)
    else:
        doc.tlink_closure = doc.create_closure()
        doc._identify_isolated_entities()
    return doc


def _build_document_from_tieval_with_mode(tieval_doc: Any, start_point: bool) -> Document:
    # Build in full-interval mode first, then explicitly convert if needed.
    doc = Document(
        tieval_doc=tieval_doc,
        create_closure=False,
        start_point=False,
    )
    if start_point:
        _convert_document_tlinks_to_start_point(doc)
    else:
        doc.tlink_closure = doc.create_closure()
        doc._identify_isolated_entities()
    return doc


def build_timebankNT(start_point: bool, timebank_metadata: Dict[str, TimebankMetadata]) -> Dict[str, Document]:
    source_dir_name = "a1_start_point_cleaned" if start_point else "a1_cleaned"
    nt_timeml_dir = DATA_RAW / "TimebankNT" / "nt_converted_to_tml" / source_dir_name
    nt_metadata_path = DATA_RAW / "TimebankNT" / "nt_metadata_a1.json"

    if not nt_timeml_dir.exists():
        raise FileNotFoundError(f"Missing NT TimeML directory: {nt_timeml_dir}")
    if not nt_metadata_path.exists():
        raise FileNotFoundError(f"Missing NT metadata JSON: {nt_metadata_path}")

    with open(nt_metadata_path, "r", encoding="utf-8") as handle:
        nt_annotations_all = json.load(handle)

    docs: Dict[str, Document] = {}
    tml_files = sorted(nt_timeml_dir.glob("*.tml"))
    print(f"Building TimebankNT ({'start-point' if start_point else 'full-interval'}) from {len(tml_files)} files")

    for tml_file in tqdm(tml_files, desc=f"TimebankNT {'SP' if start_point else 'FI'}"):
        try:
            doc = _build_document_from_file_with_mode(str(tml_file), start_point=start_point)
            if doc.name in nt_annotations_all:
                doc.set_nt_annotations_bulk(nt_annotations_all[doc.name])

            enrich_document_with_metadata(doc, timebank_metadata.get(doc.name))
            docs[doc.name] = doc
        except Exception as error:
            print(f"  Warning: failed to build {tml_file.name}: {error}")

    return docs


def build_timebank_dense(start_point: bool, timebank_metadata: Dict[str, TimebankMetadata]) -> Dict[str, Document]:
    print(f"Building TimeBank-Dense ({'start-point' if start_point else 'full-interval'})")

    dataset = tieval_read("timebank_dense")
    tieval_docs = dataset.documents if hasattr(dataset, "documents") else dataset

    docs: Dict[str, Document] = {}
    for tieval_doc in tqdm(tieval_docs, desc=f"TimeBank-Dense {'SP' if start_point else 'FI'}"):
        try:
            doc = _build_document_from_tieval_with_mode(tieval_doc, start_point=start_point)
            enrich_document_with_metadata(doc, timebank_metadata.get(doc.name))
            docs[doc.name] = doc
        except Exception as error:
            print(f"  Warning: failed to build {getattr(tieval_doc, 'name', 'unknown')}: {error}")

    return docs


def build_timebank_corrected(start_point: bool) -> Dict[str, Document]:
    timebank_dir = DATA_RAW / "timebanck_corrected"
    tml_files = sorted(
        path for path in timebank_dir.glob("*.tml")
        if not path.name.endswith(".orig") and not path.name.endswith(".rej")
    )

    print(f"Building TimeBank-Corrected ({'start-point' if start_point else 'full-interval'}) from {len(tml_files)} files")
    docs: Dict[str, Document] = {}

    for tml_file in tqdm(tml_files, desc=f"TimeBank-Corrected {'SP' if start_point else 'FI'}"):
        try:
            doc = _build_document_from_file_with_mode(str(tml_file), start_point=start_point)
            docs[doc.name] = doc
        except Exception as error:
            print(f"  Warning: failed to build {tml_file.name}: {error}")

    return docs


def _read_matres_annotations(matres_file: Path) -> Dict[str, List[Tuple[str, str, str, str, str]]]:
    per_doc: Dict[str, List[Tuple[str, str, str, str, str]]] = {}
    with open(matres_file, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 6:
                continue

            doc_id, _, _, eiid1, eiid2, relation_str = parts
            if doc_id not in per_doc:
                per_doc[doc_id] = []
            per_doc[doc_id].append((eiid1, eiid2, relation_str, line, doc_id))
    return per_doc


def _resolve_tempeval_file(doc_name: str, tempeval_dir: Path, lower_name_map: Dict[str, str]) -> Optional[Path]:
    candidate = MATRES_DOC_ALIASES.get(doc_name, doc_name)

    direct = tempeval_dir / f"{candidate}.tml"
    if direct.exists():
        return direct

    lower = candidate.lower()
    if lower in lower_name_map:
        return tempeval_dir / f"{lower_name_map[lower]}.tml"

    return None


def build_matres(
    matres_file: Path,
    tempeval_dir: Path,
    timebank_metadata: Optional[Dict[str, TimebankMetadata]] = None,
) -> Dict[str, Document]:
    if not matres_file.exists():
        raise FileNotFoundError(f"Missing MATRES file: {matres_file}")
    if not tempeval_dir.exists():
        raise FileNotFoundError(f"Missing TempEval directory: {tempeval_dir}")

    annotations_per_doc = _read_matres_annotations(matres_file)
    lower_name_map = {path.stem.lower(): path.stem for path in tempeval_dir.glob("*.tml")}

    docs: Dict[str, Document] = {}
    missing_docs: List[str] = []

    for doc_name, annotations in tqdm(annotations_per_doc.items(), desc=f"MATRES {matres_file.name}"):
        source_tml = _resolve_tempeval_file(doc_name, tempeval_dir, lower_name_map)
        if source_tml is None:
            missing_docs.append(doc_name)
            continue

        try:
            doc = Document(
                html_path=str(source_tml),
                create_closure=False,
                start_point=True,
            )
        except Exception as error:
            print(f"  Warning: failed to parse {source_tml.name}: {error}")
            continue

        # Build eiid→Event mapping from the TML MAKEINSTANCE tags directly,
        # since the parser does not populate Event.instances on the returned objects.
        eiid_to_event: Dict[str, Event] = {}
        tree = ET.parse(source_tml)
        tml_root = tree.getroot()
        events_by_id: Dict[str, Event] = {
            e.id: e for e in doc.entities if isinstance(e, Event)
        }
        for mi in tml_root.findall(".//MAKEINSTANCE"):
            eiid = mi.attrib.get("eiid")
            # TempEval3 uses "eid", timebanck_corrected uses "eventID"
            eid = mi.attrib.get("eventID") or mi.attrib.get("eid")
            if eiid and eid and eid in events_by_id:
                eiid_to_event[eiid] = events_by_id[eid]

        tlinks: set[TLink] = set()
        for eiid1, eiid2, relation_str, _, _ in annotations:
            relation_name = relation_str.upper()
            relation = MATRES_RELATION_MAP.get(relation_name)
            if relation is None:
                continue

            source = eiid_to_event.get(f"ei{eiid1}")
            target = eiid_to_event.get(f"ei{eiid2}")
            if source is None or target is None:
                continue

            tlinks.add(TLink(source=source, target=target, relation=relation))

        doc.tlinks = tlinks
        doc.tlinks = doc._modify_tlinks()
        doc.tlink_closure = doc.create_closure()
        doc._identify_isolated_entities()

        if timebank_metadata is not None:
            enrich_document_with_metadata(doc, timebank_metadata.get(doc.name))

        docs[doc.name] = doc

    if missing_docs:
        print(f"  Missing TempEval files for {len(missing_docs)} MATRES docs")
        for missing_doc in sorted(set(missing_docs))[:10]:
            print(f"    - {missing_doc}")

    return docs


def main(skip: Optional[set[str]] = None) -> None:
    skip = skip or set()

    print("=" * 100)
    print("Building TRE datasets from raw sources")
    print("=" * 100)
    if skip:
        print(f"Skipping datasets: {sorted(skip)}")

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    timebank_metadata = load_all_timebank_metadata(DATA_RAW / "timebanck_corrected")

    # 1) TimebankNT
    if "timebankNT" not in skip:
        timebank_nt_fi = build_timebankNT(start_point=False, timebank_metadata=timebank_metadata)
        save_dataset(timebank_nt_fi, DATASETS_DIR / "timebankNT.pkl", "timebankNT")

    if "timebankNT_start_point" not in skip:
        timebank_nt_sp = build_timebankNT(start_point=True, timebank_metadata=timebank_metadata)
        save_dataset(timebank_nt_sp, DATASETS_DIR / "timebankNT_start_point.pkl", "timebankNT_start_point")

    # 2) TimeBank-Dense
    if "timebank_dense" not in skip:
        timebank_dense_fi = build_timebank_dense(start_point=False, timebank_metadata=timebank_metadata)
        save_dataset(timebank_dense_fi, DATASETS_DIR / "timebank_dense.pkl", "timebank_dense")

    if "timebank_dense_start_point" not in skip:
        timebank_dense_sp = build_timebank_dense(start_point=True, timebank_metadata=timebank_metadata)
        save_dataset(timebank_dense_sp, DATASETS_DIR / "timebank_dense_start_point.pkl", "timebank_dense_start_point")

    # 3) TimeBank-Corrected
    if "timebank_corrected" not in skip:
        timebank_corr_fi = build_timebank_corrected(start_point=False)
        save_dataset(timebank_corr_fi, DATASETS_DIR / "timebank_corrected.pkl", "timebank_corrected")

    if "timebank_corrected_start_point" not in skip:
        timebank_corr_sp = build_timebank_corrected(start_point=True)
        save_dataset(timebank_corr_sp, DATASETS_DIR / "timebank_corrected_start_point.pkl", "timebank_corrected_start_point")

    # 4) MATRES
    if "matres_timebank" not in skip:
        matres_timebank = build_matres(
            matres_file=DATA_RAW / "MATRES" / "timebank.txt",
            tempeval_dir=DATA_RAW / "tempeval_3" / "train" / "TBAQ-cleaned",
            timebank_metadata=timebank_metadata,
        )
        save_dataset(matres_timebank, DATASETS_DIR / "matres_timebank.pkl", "matres_timebank")

    if "matres_platinum" not in skip:
        matres_platinum = build_matres(
            matres_file=DATA_RAW / "MATRES" / "platinum.txt",
            tempeval_dir=DATA_RAW / "tempeval_3" / "test",
            timebank_metadata=None,
        )
        save_dataset(matres_platinum, DATASETS_DIR / "matres_platinum.pkl", "matres_platinum")

    print("\n" + "=" * 100)
    print("Completed dataset construction")
    print("=" * 100)
    print(f"Output directory: {DATASETS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build TRE datasets from raw sources")
    parser.add_argument(
        "--skip",
        default="",
        help="Comma-separated dataset keys to skip (e.g., timebankNT,timebankNT_start_point)",
    )
    args = parser.parse_args()

    skip = {item.strip() for item in args.skip.split(",") if item.strip()}
    unknown = sorted(skip - ALL_DATASET_KEYS)
    if unknown:
        raise ValueError(f"Unknown dataset keys in --skip: {unknown}. Allowed: {sorted(ALL_DATASET_KEYS)}")

    main(skip=skip)
