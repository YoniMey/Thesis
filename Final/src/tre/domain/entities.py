"""
TimeML Entity Classes and Data Structures

This module defines the core data structures for temporal annotation according to TimeML standards.
It includes classes for temporal expressions (Timex), events (Event), temporal links (TLink),
and temporal relations (TemporalRelation).

All classes are designed to be compatible with the tieval evaluation framework while providing
clean, extensible interfaces for temporal annotation tasks.
"""

from typing import Tuple, Union, Optional
from dataclasses import dataclass
import tieval.entities
import tieval.links
from tre.domain import temporal_relations

class Entity:
    """
    Base class for all entities in the TimeML annotation framework.
    """

    def __init__(self, id: str = None, text: str = None, offsets: Tuple[int, int] = None, tieval_entity: tieval.entities.Entity=None):
        if tieval_entity is not None:
            self.id = tieval_entity.id
            self.text = tieval_entity.text
            self.offsets = tieval_entity.offsets
        else:
            self.id = id
            self.text = text
            self.offsets = offsets
 
    def __hash__(self) -> int:
        """Hash based on text and offsets for set operations."""
        return hash((self.text, self.id))
    
    def __eq__(self, other) -> bool:
        """Compare entity objects by text and position."""
        if isinstance(other, Entity) or isinstance(other, tieval.entities.Entity):
            return self.text == other.text and self.offsets == other.offsets
        return False
    
    def __lt__(self, other) -> bool:
        """Compare entity objects by text and position."""
        if isinstance(other, Entity) or isinstance(other, tieval.entities.Entity):
            return self.id < other.id
        return False
    
    def __req__(self, other) -> bool:
        """Compare entity objects by text and position."""
        if isinstance(other, Entity) or isinstance(other, tieval.entities.Entity):
            return self.text == other.text and self.offsets == other.offsets
        return False

    
    def format_str(self) -> str:
        """Get the text and id of the entity."""
        return f'{self.text}({self.id})'


class Signal(Entity):
    """
    Signal entity for TimeML annotation.
    
    Represents a signal word or phrase that indicates temporal relationships
    between events and/or temporal expressions in TimeML documents.
    
    Args:
        id (str): Unique identifier (sid)
        text (str): The exact signal text span
        offsets (tuple): Character start and end positions as (start, end)
    """
    
    def __init__(self, id: str = None, text: str = None, offsets: Tuple[int, int] = None, 
                 dict_format: dict = None):
        if dict_format is not None:
            super().__init__(dict_format.get('id', None), dict_format.get('text', None), dict_format.get('offsets', None))
        else:
            super().__init__(id, text, offsets)
        
        self.type = "Signal"
        
    def __str__(self) -> str:
        """String representation showing the signal text."""
        return f'Signal("{self.text}")'
    
    def __repr__(self) -> str:
        """Detailed representation for debugging."""
        return f'Signal(id="{self.id}", text="{self.text}", offsets={self.offsets})'


class Timex(Entity):
    """
    Temporal expression entity for TimeML annotation.
    
    Represents a temporal expression (timex) with its text, position, type classification,
    and normalized value according to TimeML standards.
    
    Args:
        id (str): Unique identifier
        text (str): The exact text span
        offsets (tuple): Character start and end positions as (start, end)
        type (str): TimeML temporal type ('DATE', 'TIME', 'DURATION', 'SET')
        value (str): Normalized ISO 8601 temporal value
        is_dct (bool): Whether the timex is the document creation time
        
    """
    
    def __init__(self, id: str = None, text: str = None, offsets: Tuple[int, int] = None, 
                 type: str = None, value: str = None, is_dct: bool = False, 
                 tieval_timex: tieval.entities.Timex=None, dict_format: dict=None):
        if tieval_timex is not None:
            super().__init__(tieval_entity=tieval_timex)
            # Preserve the TIMEX3 temporal type (DATE/TIME/DURATION/SET) separately.
            self.timex_type = tieval_timex.type
            self.value = tieval_timex.value
            self.is_dct = tieval_timex.is_dct
            self.type = "Timex"
        elif dict_format is not None:
            super().__init__(dict_format.get('id', None), dict_format.get('text', None), dict_format.get('offsets', None))
            # dict_format may contain either 'timex_type' (preferred) or legacy 'type'
            self.timex_type = dict_format.get('timex_type', None) or dict_format.get('type', None)
            self.value = dict_format.get('value', None)
            self.is_dct = dict_format.get('is_dct', False)
            self.type = "Timex"
        else:
            super().__init__(id, text, offsets)
            # `type` parameter is the TIMEX3 temporal type.
            self.timex_type = type
            self.value = value
            self.is_dct = is_dct
            self.type = "Timex"
        
    def __str__(self) -> str:
        """String representation showing the temporal expression text."""
        return f'Timex("{self.text}")'
    
    def __repr__(self) -> str:
        """Detailed representation for debugging and development."""
        return (
            f'Timex(id="{self.id}", text="{self.text}", offsets={self.offsets}, '
            f'timex_type="{getattr(self, "timex_type", None)}", value="{self.value}")'
        )
    
    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'text': self.text,
            'offsets': self.offsets,
            'timex_type': getattr(self, 'timex_type', None),
            'value': self.value,
            'is_dct': self.is_dct,
            'type': self.type  # entity kind ("Timex") for backward compatibility
        }


class Event(Entity):
    """
    Event entity for TimeML annotation.
    
    Represents an event expression with its text, position, semantic classification.
    Can have multiple instances (EventInstance) with different temporal attributes.
    
    Args:
        id (str): Unique identifier (eid)
        text (str): The exact text span
        offsets (tuple): Character start and end positions as (start, end)
        class_ (str): TimeML event class ('OCCURRENCE', 'STATE', 'REPORTING', etc.)
    """
    
    def __init__(self, id: str = None, text: str = None, offsets: Tuple[int, int] = None,
                 class_: str = None, tense: str = None, pos: str = None,
                 tieval_event: tieval.entities.Event=None, dict_format: dict=None, nt_type: str = None):
        if tieval_event is not None:
            super().__init__(tieval_entity=tieval_event)
            self.class_ = tieval_event.class_
            # tense and pos are now in EventInstance, but keep for backward compatibility
            self.tense = tieval_event.tense
            self.pos = tieval_event.pos
            self.type = "Event"
            self.nt_type = None  # Not available in tieval format
            self.instances = []  # List of EventInstance objects
        elif dict_format is not None:
            super().__init__(dict_format.get('id', None), dict_format.get('text', None), dict_format.get('offsets', None))
            self.class_ = dict_format.get('class', None)
            self.tense = dict_format.get('tense', None)
            self.pos = dict_format.get('pos', None)
            self.type = "Event"
            self.nt_type = dict_format.get('nt_type', None)
            self.instances = []
        else:
            super().__init__(id, text, offsets)
            self.class_ = class_
            self.tense = tense
            self.pos = pos
            self.type = "Event"
            self.nt_type = nt_type
            self.instances = []

    def add_instance(self, instance: 'EventInstance'):
        """Add an EventInstance to this Event."""
        self.instances.append(instance)
    
    def get_instance_by_eiid(self, eiid: str) -> Optional['EventInstance']:
        """Get an EventInstance by its eiid."""
        for instance in self.instances:
            if instance.eiid == eiid:
                return instance
        return None
    
    def __eq__(self, other) -> bool:
        """Compare entity objects by text and position."""
        if isinstance(other, Entity) or isinstance(other, tieval.entities.Entity):
            return self.text == other.text and self.offsets == other.offsets
        if isinstance(other, EventInstance):
            return other in self.instances
        return False
    
    def __req__(self, other) -> bool:
        """Compare entity objects by text and position."""
        if isinstance(other, Entity) or isinstance(other, tieval.entities.Entity):
            return self.text == other.text and self.offsets == other.offsets
        if isinstance(other, EventInstance):
            return other in self.instances
        return False
    
    def __str__(self) -> str:
        """String representation showing the event expression text."""
        return f'Event("{self.text}")'
    
    def __repr__(self) -> str:
        """Detailed representation for debugging and development."""
        return f'Event(id="{self.id}", text="{self.text}", offsets={self.offsets}, class_="{self.class_}", instances={len(self.instances)})'
    
    def __hash__(self) -> int:
        """Hash based on text and id."""
        return hash((self.text, self.id))

    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'text': self.text,
            'offsets': self.offsets,
            'class': self.class_,
            'tense': self.tense,
            'pos': self.pos,
            'type': self.type,
            'nt_type': self.nt_type,
            'instances': [instance.to_dict() for instance in self.instances]
        }


@dataclass
class EventInstance:
    """
    Event Instance representing a MAKEINSTANCE tag in TimeML.
    
    Each Event can have multiple instances with different temporal attributes
    like tense, aspect, polarity, etc. TLinks reference EventInstances, not Events.
    
    Args:
        eiid (str): Event instance ID (e.g., 'ei392')
        event (Event): Reference to the parent Event object
        tense (str): Grammatical tense ('PAST', 'PRESENT', 'FUTURE', etc.)
        aspect (str): Grammatical aspect ('NONE', 'PERFECTIVE', 'PROGRESSIVE', etc.)
        polarity (str): Polarity ('POS', 'NEG')
        pos (str): Part of speech ('VERB', 'NOUN', 'ADJECTIVE', etc.)
        modality (str): Modal information if applicable
    """
    eiid: str
    event: Event
    tense: Optional[str] = None
    aspect: Optional[str] = None
    polarity: Optional[str] = None
    pos: Optional[str] = None
    modality: Optional[str] = None
    
    def __post_init__(self):
        """Add this instance to the parent event."""
        if self.event and self not in self.event.instances:
            self.event.add_instance(self)
    
    def __hash__(self) -> int:
        """Hash based on eiid for set operations."""
        return hash(self.eiid)
    
    def __eq__(self, other) -> bool:
        """Compare instances by eiid."""
        if isinstance(other, EventInstance):
            return self.eiid == other.eiid
        return False

    def __req__(self, other) -> bool:
        """Compare instances by eiid."""
        if isinstance(other, EventInstance):
            return self.eiid == other.eiid
        return False

    def __str__(self) -> str:
        """String representation showing the event instance text."""
        return f'EventInstance("{self.event.text}")'
    
    def __repr__(self) -> str:
        """Detailed representation for debugging and development."""
        return f'EventInstance(eiid="{self.eiid}", event="{self.event.text}", tense="{self.tense}", aspect="{self.aspect}", polarity="{self.polarity}", pos="{self.pos}", modality="{self.modality}")'

    def format_str(self) -> str:
        """Get formatted string for display."""
        return f'{self.event.text}({self.eiid})'
    
    def to_dict(self) -> dict:
        return {
            'eiid': self.eiid,
            'event_id': self.event.id,
            'tense': self.tense,
            'aspect': self.aspect,
            'polarity': self.polarity,
            'pos': self.pos,
            'modality': self.modality
        }

class TLink:
    """
    A TLink connects two temporal entities with a temporal relationship.
    
    Can connect EventInstance-EventInstance, EventInstance-Timex, or Timex-Timex.
    For events, uses EventInstance objects (eiid) rather than Event objects (eid).

    Args:
        source: Source temporal entity (EventInstance or Timex object)
        target: Target temporal entity (EventInstance or Timex object)
        relation: temporal_relations.Relations or string
        id: Unique identifier string
        explanation: string
        confidence: float
        calibrated_confidence_score: float
    """

    @staticmethod
    def get_id(source, target, relation: temporal_relations.Relations) -> str:
        source_id = source.eiid if hasattr(source, 'eiid') else source.id
        target_id = target.eiid if hasattr(target, 'eiid') else target.id
        return f"tl_{source_id}_{target_id}_{relation.name}"
    
    def __init__(self,
                 source = None, 
                 target = None, 
                 relation: Union[temporal_relations.Relations, str] = None, 
                 id: str=None, 
                 tieval_tlink: tieval.links.TLink=None,
                 explanation: str = None,
                 confidence_score: float = None,
                 calibrated_confidence_score: float = None):
        
        # ====== handle tieval_tlink ======
        if tieval_tlink is not None:
            try:
                self.source = Timex(tieval_timex=tieval_tlink.source) if isinstance(tieval_tlink.source, tieval.entities.Timex) else Event(tieval_event=tieval_tlink.source)
                self.target = Timex(tieval_timex=tieval_tlink.target) if isinstance(tieval_tlink.target, tieval.entities.Timex) else Event(tieval_event=tieval_tlink.target)
                self.relation = temporal_relations.get_relation(tieval_tlink.relation)
                self.id = TLink.get_id(self.source, self.target, self.relation)
            except Exception as e:
                print(f"Warning: Issue with TLink creation for {tieval_tlink.source} and {tieval_tlink.target}: {e}")
                # Create an empty set if TLink creation fails
        else:
            self.source = source
            self.target = target
            if isinstance(relation, temporal_relations.Relations):
                self.relation = relation
            else:
                self.relation = temporal_relations.get_relation(relation)
            if id is None:
                self.id = TLink.get_id(source, target, self.relation)
            else:
                self.id = id
        
        self.explanation = explanation
        self.confidence_score = confidence_score
        self.calibrated_confidence_score = calibrated_confidence_score

    def __hash__(self) -> int:
        """
        Hash based on source, target, and relation for set operations.

        """
        return hash((self.source, self.target, self.relation))
    
    def __eq__(self, other) -> bool:
        """
        Compare TLink objects by source, target, and relation.
        
        Compatible with tieval TLink objects. This enables comparison
        across different TLink implementations for evaluation.
        
        Args:
            other: Another TLink object or tieval TLink object
            
        Returns:
            True if source, target, and relation all match, False otherwise
        """
        if isinstance(other, tieval.links.TLink) or isinstance(other, TLink):
            return (self.source == other.source and 
                   self.target == other.target and 
                   self.relation == other.relation)
        return False
    
    def __req__(self, other) -> bool:
        """
        Compare TLink objects by source, target, and relation.
        
        Compatible with tieval TLink objects. This enables comparison
        across different TLink implementations for evaluation.
        """
        if isinstance(other, tieval.links.TLink) or isinstance(other, TLink):
            return (self.source == other.source and 
                   self.target == other.target and 
                   self.relation == other.relation)
        return False
    
    def __str__(self) -> str:
        """String representation showing the temporal relationship."""
        return f'TLink({self.source} {self.relation} {self.target})'
    
    def __repr__(self) -> str:
        """Detailed representation for debugging and development."""
        return f'TLink(source={self.source}, target={self.target}, relation={self.relation}, id="{self.id}")'
    def format_str(self) -> str:
        """Format the TLink as a string."""
        return f'{self.source.format_str()} -- {self.relation.name} --> {self.target.format_str()}'

