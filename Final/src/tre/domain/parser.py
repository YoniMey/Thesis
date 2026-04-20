import tieval.entities
import tieval.base
from tre.domain import entities
from typing import List, Dict, Tuple, Optional, Any, Union, Iterable, Literal
import math
import copy
import tieval
import xml.etree.ElementTree as ET
import re
from pathlib import Path
import dspy
import random

from tre.domain.entities import Timex, Event, TLink, Entity, Signal, EventInstance
from tre.domain import temporal_relations

# class Parser:
"""
A parser for TimeML documents.
"""

def from_timeml_file(file_path: str) -> Tuple[str, str, set[Entity], set[TLink], str]:
    """
    Create a Document instance from a TimeML XML file.
    
    Detects the TimeML format and routes to appropriate parser:
    - TimeBank 1.2 format (with <TEXT> wrapper and explicit offsets)
    - NT converted format (direct content with calculated offsets)
    
    Args:
        file_path (str): Path to the TimeML XML file
        
    Returns:
        Tuple: (doc_name, full_text, all_entities, tlinks, language)
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"TimeML file not found: {file_path}")
    
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
    except ET.ParseError as e:
        print(f"Warning: Failed to parse TimeML XML file '{file_path}': {e}")
        print(f"This file appears to be malformed and will be skipped.")
        # Return empty document data for malformed files
        return file_path.stem, "", set(), set(), "english"
    
    # Extract document name from file path
    doc_name = file_path.stem
    
    # Detect format and route to appropriate parser
    if _is_timebank_format(root):
        return _parse_timebank_format(doc_name, root)
    else:
        return _parse_nt_format(doc_name, root)

def _is_timebank_format(root) -> bool:
    """
    Detect if this is TimeBank 1.2 format or NT converted format.
    
    TimeBank 1.2 characteristics:
    - Has <TEXT> element containing the main content
    - Events/TIMEX3 have explicit 'offsets' attributes
    - TLinks use 'from' and 'to' attributes
    """
    # Check for TEXT element
    text_elem = root.find('TEXT')
    if text_elem is not None:
        return True
    
    # Check for explicit offsets in events
    events = root.findall('EVENT')
    if events and events[0].attrib.get('offsets'):
        return True
    
    # Check for TIMEX3 with explicit offsets
    timexs = root.findall('TIMEX3')
    if timexs and timexs[0].attrib.get('offsets'):
        return True
    
    return False

def _parse_timebank_format(doc_name: str, root) -> Tuple[str, str, set[Entity], set[TLink], str]:
    """
    Parse TimeBank 1.2 format with <TEXT> wrapper and explicit offsets.
    """
    # Extract text from TEXT element
    text_elem = root.find('TEXT')
    if text_elem is not None:
        # Get all text content from the TEXT element
        full_text = ''.join(text_elem.itertext())
        # Clean up whitespace
        full_text = re.sub(r'\s+', ' ', full_text).strip()
    else:
        # Fallback to root text if no TEXT element
        full_text = ''.join(root.itertext())
        full_text = re.sub(r'\s+', ' ', full_text).strip()
    
    # Parse events with explicit offsets
    events_dict = _parse_events(root, "timebank")
    
    # Parse timexs with explicit offsets
    timexs_dict = _parse_timexs(root, "timebank")
    
    # Parse signals with explicit offsets
    signals_dict = _parse_timebank_signals(root)
    
    # Parse MAKEINSTANCE tags
    instances_dict = _parse_makeinstances(root, events_dict)
    
    # Parse TLinks (TimeBank format)
    tlinks = _parse_tlinks(root, events_dict, timexs_dict, instances_dict, "timebank")
    
    # Combine all entities
    all_entities = set(events_dict.values()) | set(timexs_dict.values()) | set(signals_dict.values())
    
    return doc_name, full_text, all_entities, tlinks, "english"

def _parse_nt_format(doc_name: str, root) -> Tuple[str, str, set[Entity], set[TLink], str]:
    """
    Parse NT converted format with calculated offsets (original implementation).
    """
    # Use original implementation
    full_text, entity_offsets = _extract_text_and_offsets(root)
    events_dict = _parse_events(root, "nt", entity_offsets)
    timexs_dict = _parse_timexs(root, "nt", entity_offsets)
    instances_dict = _parse_makeinstances(root, events_dict)
    tlinks = _parse_tlinks(root, events_dict, timexs_dict, instances_dict, "nt")
    all_entities = set(events_dict.values()) | set(timexs_dict.values())
    
    return doc_name, full_text, all_entities, tlinks, "english"

def _remove_duplicated_tail(text: str, tail: str) -> str:
    """
    Remove duplicated text from the beginning of tail if it matches the end of text.
    Handles cases like <TIMEX>the night</TIMEX>night -> the night
    """
    if not text or not tail:
        return tail
        
    # Check overlapping suffixes starting from the longest
    # We enforce that the overlap must start at a word boundary in 'text'
    # to avoid partial word matches (e.g., "panama" -> "ma")
    
    # Potential start positions for the suffix in 'text'
    # 0 is always a valid start (full text repetition)
    # Otherwise, any position after a whitespace
    
    start_indices = [0]
    for i, char in enumerate(text[:-1]):
        if char.isspace():
            start_indices.append(i + 1)
            
    for start in start_indices:
        suffix = text[start:]
        if not suffix:
            continue
            
        if tail.startswith(suffix):
            # Found duplication, remove it
            return tail[len(suffix):]
            
    return tail

def _extract_text_and_offsets(root) -> Tuple[str, Dict[str, Tuple[int, int]]]:
    """
    Extract clean text from TimeML XML and calculate entity offsets.
    
    Args:
        root: XML root element
        
    Returns:
        Tuple of (clean_text, entity_offsets_dict)
    """
    text_parts = []
    entity_offsets = {}
    current_offset = 0
    
    # Helper function to add text and update offset
    def add_text(text_content: str):
        nonlocal current_offset
        if text_content:
            clean_text = re.sub(r'\s+', ' ', text_content.strip())
            if clean_text:
                text_parts.append(clean_text)
                current_offset += len(clean_text)
                return len(clean_text)
        return 0
    
    # Process root text before any tags
    if root.text:
        add_text(root.text)
        if text_parts:  # Add space after text
            text_parts.append(' ')
            current_offset += 1
    
    # Process all child elements
    for elem in root:
        # Check for duplication in tail (NT format bug fix)
        if elem.text and elem.tail:
            elem.tail = _remove_duplicated_tail(elem.text, elem.tail)

        # Record entity start offset before adding its text
        entity_id = elem.attrib.get('eid') or elem.attrib.get('tid')
        if entity_id and elem.text:
            entity_start = current_offset
            entity_text_len = add_text(elem.text)
            entity_end = current_offset
            entity_offsets[entity_id] = (entity_start, entity_end)
        elif elem.text:
            add_text(elem.text)
        
        # Add space after element text
        if elem.text and elem.text.strip():
            text_parts.append(' ')
            current_offset += 1
        
        # Process tail text (text after the element)
        if elem.tail:
            add_text(elem.tail)
            if elem.tail.strip():  # Add space after tail text
                text_parts.append(' ')
                current_offset += 1
    
    # Join and clean up the text
    full_text = ''.join(text_parts)
    full_text = re.sub(r'\s+', ' ', full_text).strip()
    
    return full_text, entity_offsets

def _parse_makeinstances(root, events_dict: Dict[str, Event]) -> Dict[str, EventInstance]:
    """Parse MAKEINSTANCE tags to create EventInstance objects."""
    instances_dict = {}
    
    for makeinstance in root.findall('MAKEINSTANCE'):
        event_id = makeinstance.attrib.get('eventID')
        eiid = makeinstance.attrib.get('eiid')
        
        if event_id and eiid and event_id in events_dict:
            event = events_dict[event_id]
            
            # Create EventInstance
            instance = EventInstance(
                eiid=eiid,
                event=event,
                tense=makeinstance.attrib.get('tense'),
                aspect=makeinstance.attrib.get('aspect'),
                polarity=makeinstance.attrib.get('polarity'),
                pos=makeinstance.attrib.get('pos'),
                modality=makeinstance.attrib.get('modality')
            )
            
            instances_dict[eiid] = instance
            
            # Also update the Event object for backward compatibility
            if not hasattr(event, 'tense') or event.tense is None:
                event.tense = instance.tense
            if not hasattr(event, 'pos') or event.pos is None:
                event.pos = instance.pos
            if not hasattr(event, 'aspect') or event.aspect is None:
                event.aspect = instance.aspect
            if not hasattr(event, 'polarity') or event.polarity is None:
                event.polarity = instance.polarity
            if not hasattr(event, 'modality') or event.modality is None:
                event.modality = instance.modality
    
    return instances_dict

def _parse_events(root, data_format: Literal["nt", "timebank"], entity_offsets: Dict[str, Tuple[int, int]] = None) -> Dict[str, Event]:
    """
    Parse EVENT tags from TimeBank 1.2 format with explicit offsets.
    Args:
        root: XML root element
        data_format: The format of the data (timebank or nt)
        entity_offsets: The offsets of the entities (required for NT format)
        
    Returns:
        A dictionary of Event objects
    """
    if data_format == "nt" and entity_offsets is None:
        raise ValueError("entity_offsets is required for NT format")
    event_tag = ".//EVENT" if data_format == "timebank" else "EVENT"
    events = {}

    for event_elem in root.findall(event_tag):  # Search in entire tree including TEXT
        if event_elem is None or event_elem.attrib is None:
            continue
        event_id = event_elem.attrib.get('eid')
        event_text = event_elem.text
        event_class = event_elem.attrib.get('class')
        offsets_str = event_elem.attrib.get('offsets') if data_format == "timebank" else None

        if event_id and event_text:
            offsets = None
            if offsets_str:
                try:
                    start, end = map(int, offsets_str.split())
                    offsets = (start, end)
                except ValueError:
                    pass  # Invalid offset format, use None
            elif entity_offsets is not None:
                offsets = entity_offsets.get(event_id)

            events[event_id] = Event(
                id=event_id,
                text=event_text.strip(),
                offsets=offsets,
                class_=event_class
            )
    
    return events

def _parse_timexs(root, data_format: Literal["nt", "timebank"], entity_offsets: Dict[str, Tuple[int, int]] = None) -> Dict[str, Timex]:
    """
    Parse TIMEX3 tags from TimeBank 1.2 or NT format.
    Args:
        root: XML root element
        data_format: The format of the data (timebank or nt)
        entity_offsets: The offsets of the entities (required for NT format)
        
    Returns:
        A dictionary of Timex objects
    """
    if data_format == "nt" and entity_offsets is None:
        raise ValueError("entity_offsets is required for NT format")
    timex_tag = ".//TIMEX3" if data_format == "timebank" else "TIMEX3"
    timexs = {}
    
    for timex_elem in root.findall(timex_tag):  # Search in entire tree including TEXT
        if timex_elem is None or timex_elem.attrib is None:
            continue
        timex_id = timex_elem.attrib.get('tid')
        timex_text = timex_elem.text
        timex_type = timex_elem.attrib.get('type')
        timex_value = timex_elem.attrib.get('value')
        function_in_doc = timex_elem.attrib.get('functionInDocument')
        offsets_str = timex_elem.attrib.get('offsets') if data_format == "timebank" else None
        
        if timex_id and timex_text:
            offsets = None
            if offsets_str:
                try:
                    start, end = map(int, offsets_str.split())
                    offsets = (start, end)
                except ValueError:
                    pass  # Invalid offset format, use None
            elif entity_offsets is not None:
                offsets = entity_offsets.get(timex_id)
            
            is_dct = function_in_doc == "CREATION_TIME"
            
            timexs[timex_id] = Timex(
                id=timex_id,
                text=timex_text.strip(),
                offsets=offsets,
                type=timex_type,
                value=timex_value,
                is_dct=is_dct
            )
    
    return timexs

def _parse_timebank_signals(root) -> Dict[str, Signal]:
    """Parse SIGNAL tags from TimeBank 1.2 format with explicit offsets."""
    signals = {}
    
    for signal_elem in root.findall('.//SIGNAL'):  # Search in entire tree including TEXT
        signal_id = signal_elem.attrib.get('sid')
        signal_text = signal_elem.text
        offsets_str = signal_elem.attrib.get('offsets')
        
        if signal_id and signal_text:
            # Parse explicit offsets if available
            offsets = None
            if offsets_str:
                try:
                    start, end = map(int, offsets_str.split())
                    offsets = (start, end)
                except ValueError:
                    pass  # Invalid offset format, use None
            
            signals[signal_id] = Signal(
                id=signal_id,
                text=signal_text.strip(),
                offsets=offsets
            )
    
    return signals

def _parse_tlinks(root, events_dict: Dict[str, Event], timexs_dict: Dict[str, Timex], instances_dict: Dict[str, EventInstance], data_format: Literal["nt", "timebank"]) -> set[TLink]:
    """
    Parse TLINK tags using EventInstance objects for proper eiid mapping.
    Args:
        root: XML root element
        events_dict: A dictionary of Event objects
        timexs_dict: A dictionary of Timex objects
        instances_dict: A dictionary of EventInstance objects
        data_format: The format of the data (timebank or nt)

    Returns:
        A set of TLink objects
    """
    tlinks = set()
    
    for tlink_elem in root.findall('TLINK'):
        if tlink_elem is None or tlink_elem.attrib is None:
            continue
        # Get source and target IDs
        if data_format == "timebank":
            source_id = tlink_elem.attrib.get('eventInstanceID') or tlink_elem.attrib.get('timeID')
            target_id = tlink_elem.attrib.get('relatedToEventInstance') or tlink_elem.attrib.get('relatedToTime')
        else:
            source_id = tlink_elem.attrib.get('eventInstanceID') or tlink_elem.attrib.get('timeID')
            target_id = tlink_elem.attrib.get('relatedToEventInstance') or tlink_elem.attrib.get('relatedToTime')
        
        if not source_id or not target_id:
            continue
        
        # Resolve source entity
        source_entity = None
        if source_id.startswith('ei'):  # Event instance ID
            source_entity = instances_dict.get(source_id)
        elif source_id.startswith('t'):  # Timex ID
            source_entity = timexs_dict.get(source_id)
        elif source_id.startswith('e'):  # Event ID (fallback)
            # Create a default instance if not found
            if source_id in events_dict:
                event = events_dict[source_id]
                # Look for any instance of this event
                for instance in event.instances:
                    source_entity = instance
                    break
                if not source_entity:
                    # Create a minimal instance
                    eiid = f"ei_{source_id}_default"
                    source_entity = EventInstance(eiid=eiid, event=event)
                    instances_dict[eiid] = source_entity
        
        # Resolve target entity
        target_entity = None
        if target_id.startswith('ei'):  # Event instance ID
            target_entity = instances_dict.get(target_id)
        elif target_id.startswith('t'):  # Timex ID
            target_entity = timexs_dict.get(target_id)
        elif target_id.startswith('e'):  # Event ID (fallback)
            # Create a default instance if not found
            if target_id in events_dict:
                event = events_dict[target_id]
                # Look for any instance of this event
                for instance in event.instances:
                    target_entity = instance
                    break
                if not target_entity:
                    # Create a minimal instance
                    eiid = f"ei_{target_id}_default"
                    target_entity = EventInstance(eiid=eiid, event=event)
                    instances_dict[eiid] = target_entity
        
        if not source_entity or not target_entity:
            continue
        
        # Get relation type and convert to internal format
        rel_type = tlink_elem.attrib.get('relType')
        if rel_type:
            try:
                # Map TimeML relation types to internal Relations enum
                relation = temporal_relations.get_relation(rel_type)
                tlinks.add(TLink(
                    source=source_entity,
                    target=target_entity,
                    relation=relation
                ))
            except (KeyError, ValueError):
                # Skip invalid relations
                continue
    
    return tlinks