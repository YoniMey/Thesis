"""Prepare Document objects with NarrativeTime annotations.

This script provides a modular pipeline with two reusable components:

1. NT to TimeML conversion (nt_to_timeml_files):
   - Loads NarrativeTime format annotations
   - Converts to TimeML XML files
   - Extracts NT metadata for later merging

2. TimeML to Documents (timeml_to_documents):
   - Parses TimeML files to Document objects
   - Optionally merges NT metadata if provided
   - Saves documents list to pickle file

These components can be used independently for different datasets.

Dependencies:
    - data/narrative_time/conversion_utils.py (get_annotations, get_events_and_timexes)
    - data/TimebankNT/nt2tml.py (convert_to_timeml)
    - src/tre/domain/document.py (Document)
    - src/tre/domain/parser.py (from_timeml_file)
"""

import os
import sys
import pickle
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from loguru import logger
from tqdm import tqdm

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root / "data" / "raw"))

from narrative_time import conversion_utils as nt_utils
from TimebankNT import nt2tml
from tre.domain.document import Document


# =============================================================================
# Configuration - Set parameters here
# =============================================================================

# Input: NT format annotations file
NT_INPUT_FILE = "data/raw/TimebankNT/nt_format/tbd_a1_tml.jsonl"

# Intermediate: TimeML output directory
TIMEML_OUTPUT_DIR = "data/raw/TimebankNT/nt_converted_to_tml/a1_pipeline"

# Intermediate: NT metadata JSON file (for merging with Documents)
NT_METADATA_FILE = "data/raw/TimebankNT/nt_metadata_a1.json"

# Output: Final pickle file with Document objects
DOCUMENTS_OUTPUT_FILE = "data/_deprecated/a1_documents_with_nt.pkl"

# Processing options
USE_START_POINT_TLINKS = True   # Use start point semantics for TLinks
CREATE_CLOSURE = True           # Compute TLink closure in Documents
VERBOSITY = 1                   # 0=silent, 1=summary, 2=detailed


# =============================================================================
# Constants
# =============================================================================

# Map NT type indices to human-readable names
NT_TYPE_NAMES = {
    0: "[B]",   # Bounded
    1: "[C]",   # Consecutive 
    2: "{U}",   # Unbounded (both sides open)
    3: "[U}",   # Unbounded (left closed)
    4: "{U]",   # Unbounded (right closed)
    5: "[R>",   # Reference point (forward)
    6: "<R]",   # Reference point (backward)
}


# =============================================================================
# Component 1: NT to TimeML Conversion
# =============================================================================

def load_nt_annotations(input_file: str) -> List[dict]:
    """Load NarrativeTime format annotations from JSONL file.
    
    Args:
        input_file: Path to JSONL file with NT format annotations
        
    Returns:
        List of annotation dictionaries
    """
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    annotations = nt_utils.get_annotations(input_file)
    logger.info(f"Loaded {len(annotations)} annotations from {input_file}")
    return annotations


def extract_nt_metadata(annotation: dict, corpus_offset: int = 0) -> Dict[str, dict]:
    """Extract NT metadata for each entity from annotation.
    
    Maps entity IDs (eiid for events, tid for timexes) to their NT metadata.
    
    Args:
        annotation: NT annotation dictionary
        corpus_offset: Offset for generating running event instance IDs
        
    Returns:
        Dict mapping entity IDs to their NT metadata:
            {entity_id: {nt_type, branch, time, factuality}}
    """
    events_and_timexes = nt_utils.get_events_and_timexes(
        annotation, 
        corpus_offset=corpus_offset
    )
    
    nt_metadata = {}
    
    for entity_id, entity_data in events_and_timexes.items():
        # Get NT type name from numeric type
        event_type = entity_data.get("event_type", "")
        if isinstance(event_type, int):
            event_type = NT_TYPE_NAMES.get(event_type, str(event_type))
        
        nt_metadata[entity_id] = {
            "nt_type": event_type,
            "branch": entity_data.get("branch", ""),
            "time": entity_data.get("time", ""),
            "factuality": entity_data.get("factuality", ""),
        }
    
    return nt_metadata


def nt_to_timeml_files(
    input_file: str,
    output_dir: str,
    metadata_file: str,
    use_start_point_tlinks: bool = False,
    verbosity: int = 1
) -> Dict[str, dict]:
    """Convert NT annotations to TimeML files and extract metadata.
    
    Component 1 of the pipeline. This can be reused independently.
    
    Args:
        input_file: Path to JSONL file with NT format annotations
        output_dir: Directory to save TimeML XML files
        metadata_file: Path to save NT metadata JSON file
        use_start_point_tlinks: Whether to use start point TLink semantics
        verbosity: 0=silent, 1=summary, 2=detailed
        
    Returns:
        Dict mapping document IDs to their NT metadata
    """
    # Load annotations
    annotations = load_nt_annotations(input_file)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    all_metadata = {}  # {doc_id: {entity_id: nt_metadata}}
    errors = []
    corpus_offset = 0
    
    for annotation in tqdm(
        annotations, 
        desc="Converting NT to TimeML",
        disable=verbosity == 0
    ):
        doc_id = annotation.get("id", "null_id")
        
        try:
            # Convert to TimeML
            timeml_soup = nt2tml.convert_to_timeml(
                annotation,
                add_narrative_time_info=False,
                corpus_offset=corpus_offset,
                use_start_point_tlinks=use_start_point_tlinks
            )
            timeml_str = nt_utils.prettify_soup(timeml_soup)
            
            # Save TimeML file
            tml_path = output_path / f"{doc_id}.tml"
            with open(tml_path, 'w', encoding='utf-8') as f:
                f.write(timeml_str)
            
            # Extract and store NT metadata
            nt_metadata = extract_nt_metadata(annotation, corpus_offset=corpus_offset)
            all_metadata[doc_id] = nt_metadata
            
            # Update corpus offset
            corpus_offset += len(annotation.get("events", {}))
            
            if verbosity >= 2:
                logger.info(f"Converted {doc_id}: {len(nt_metadata)} entities")
                
        except Exception as e:
            errors.append((doc_id, str(e)))
            if verbosity >= 1:
                logger.error(f"Error converting {doc_id}: {e}")
    
    # Save metadata to JSON
    metadata_path = Path(metadata_file)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(all_metadata, f, indent=2)
    
    # Summary
    if verbosity >= 1:
        logger.info(f"Converted {len(annotations) - len(errors)}/{len(annotations)} documents to TimeML")
        logger.info(f"Saved TimeML files to {output_dir}")
        logger.info(f"Saved NT metadata to {metadata_file}")
        if errors:
            logger.warning(f"Errors in {len(errors)} documents")
    
    return all_metadata


# =============================================================================
# Component 2: TimeML to Documents
# =============================================================================

def timeml_to_documents(
    timeml_dir: str,
    output_file: str,
    nt_metadata_file: Optional[str] = None,
    start_point: bool = False,
    create_closure: bool = True,
    verbosity: int = 1
) -> List:
    """Parse TimeML files to Document objects.
    
    Component 2 of the pipeline. This can be reused independently for any
    TimeML files, not just those from NT conversion.
    
    Args:
        timeml_dir: Directory containing TimeML XML files
        output_file: Path to output pickle file
        nt_metadata_file: Optional path to NT metadata JSON file for merging
        start_point: Whether to use start point semantics
        create_closure: Whether to compute TLink closure
        verbosity: 0=silent, 1=summary, 2=detailed
        
    Returns:
        List of Document objects
    """
    timeml_path = Path(timeml_dir)
    if not timeml_path.exists():
        raise FileNotFoundError(f"TimeML directory not found: {timeml_dir}")
    
    # Load NT metadata if provided
    nt_metadata = {}
    if nt_metadata_file and os.path.exists(nt_metadata_file):
        with open(nt_metadata_file, 'r', encoding='utf-8') as f:
            nt_metadata = json.load(f)
        if verbosity >= 1:
            logger.info(f"Loaded NT metadata for {len(nt_metadata)} documents")
    
    # Find all TimeML files
    tml_files = sorted(timeml_path.glob("*.tml"))
    if not tml_files:
        raise ValueError(f"No .tml files found in {timeml_dir}")
    
    if verbosity >= 1:
        logger.info(f"Found {len(tml_files)} TimeML files")
    
    documents = []
    errors = []
    
    for tml_file in tqdm(
        tml_files,
        desc="Parsing TimeML to Documents",
        disable=verbosity == 0
    ):
        doc_id = tml_file.stem
        
        try:
            # Parse TimeML to Document
            doc = Document(
                html_path=str(tml_file),
                create_closure=create_closure,
                start_point=start_point
            )
            
            # Merge NT metadata if available
            if doc_id in nt_metadata:
                doc.set_nt_annotations_bulk(nt_metadata[doc_id])
            
            documents.append(doc)
            
            if verbosity >= 2:
                nt_count = len(doc.nt_annotations) if doc.nt_annotations else 0
                logger.info(f"Parsed {doc_id}: {len(doc.entities)} entities, "
                           f"{nt_count} NT annotations")
                
        except Exception as e:
            errors.append((doc_id, str(e)))
            if verbosity >= 1:
                logger.error(f"Error parsing {doc_id}: {e}")
    
    # Save to pickle
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'wb') as f:
        pickle.dump(documents, f)
    
    # Summary
    if verbosity >= 1:
        logger.info(f"Parsed {len(documents)}/{len(tml_files)} documents")
        logger.info(f"Saved {len(documents)} documents to {output_file}")
        if errors:
            logger.warning(f"Errors in {len(errors)} documents")
    
    return documents


# =============================================================================
# Full Pipeline: NT -> TimeML -> Documents
# =============================================================================

def run_full_pipeline(
    nt_input_file: str,
    timeml_output_dir: str,
    nt_metadata_file: str,
    documents_output_file: str,
    use_start_point_tlinks: bool = False,
    create_closure: bool = True,
    verbosity: int = 1
) -> List:
    """Run the full pipeline: NT -> TimeML -> Documents.
    
    Convenience function that runs both components in sequence.
    
    Args:
        nt_input_file: Path to JSONL file with NT format annotations
        timeml_output_dir: Directory to save TimeML XML files
        nt_metadata_file: Path to save NT metadata JSON file
        documents_output_file: Path to output pickle file
        use_start_point_tlinks: Whether to use start point TLink semantics
        create_closure: Whether to compute TLink closure
        verbosity: 0=silent, 1=summary, 2=detailed
        
    Returns:
        List of Document objects with NT annotations
    """
    if verbosity >= 1:
        logger.info("=" * 60)
        logger.info("Step 1: Converting NT format to TimeML files")
        logger.info("=" * 60)
    
    # Step 1: NT -> TimeML
    nt_to_timeml_files(
        input_file=nt_input_file,
        output_dir=timeml_output_dir,
        metadata_file=nt_metadata_file,
        use_start_point_tlinks=use_start_point_tlinks,
        verbosity=verbosity
    )
    
    if verbosity >= 1:
        logger.info("")
        logger.info("=" * 60)
        logger.info("Step 2: Parsing TimeML files to Document objects")
        logger.info("=" * 60)
    
    # Step 2: TimeML -> Documents
    documents = timeml_to_documents(
        timeml_dir=timeml_output_dir,
        output_file=documents_output_file,
        nt_metadata_file=nt_metadata_file,
        start_point=use_start_point_tlinks,
        create_closure=create_closure,
        verbosity=verbosity
    )
    
    if verbosity >= 1:
        logger.info("")
        logger.info("=" * 60)
        logger.info("Pipeline complete!")
        logger.info("=" * 60)
    
    return documents


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    """Run the full pipeline with configured parameters."""
    
    # Resolve paths relative to project root
    input_file = str(project_root / NT_INPUT_FILE)
    timeml_dir = str(project_root / TIMEML_OUTPUT_DIR)
    metadata_file = str(project_root / NT_METADATA_FILE)
    output_file = str(project_root / DOCUMENTS_OUTPUT_FILE)
    
    run_full_pipeline(
        nt_input_file=input_file,
        timeml_output_dir=timeml_dir,
        nt_metadata_file=metadata_file,
        documents_output_file=output_file,
        use_start_point_tlinks=USE_START_POINT_TLINKS,
        create_closure=CREATE_CLOSURE,
        verbosity=VERBOSITY
    )


if __name__ == "__main__":
    main()
