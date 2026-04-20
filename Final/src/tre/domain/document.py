import tieval.base
from typing import List, Union, Iterable, Literal, Tuple, Optional
import dspy

from tre.domain.entities import Timex, Event, TLink, Entity, Signal, EventInstance
from tre.domain import parser
from tre.domain.tlink_closure import TlinkClosure
from tre.domain.temporal_relations import Relations, all_relations

class Document:

    def __init__(self,
                 name: str = None,
                 text: str = None,
                 entities: set[Entity] = None,
                 tlinks: Iterable[TLink] = None,
                 language: str = "english",
                 tieval_doc: tieval.base.Document=None,
                 html_path: str = None,
                 create_closure: bool = True,
                 ignore_event_instances: bool = True,
                 start_point: bool = False,
                 isolation_threshold: float = 1.0,
                 nt_annotations: dict = None,
                ):

        # ====== handle html_path ======
        if html_path is not None:
            self.name, self.text, self.entities, self.tlinks, self.language = parser.from_timeml_file(html_path)
            self.timexs = {ent for ent in self.entities if isinstance(ent, Timex)}
            self.events = {ent for ent in self.entities if isinstance(ent, Event)}
            self.signals = {ent for ent in self.entities if isinstance(ent, Signal)}
            dct_timex = [tmx for tmx in self.timexs if tmx.is_dct]
            if dct_timex:
                self.dct = dct_timex[0]
            else:
                self.dct = None
        
        # ====== handle tieval_doc ======
        elif tieval_doc is not None:
            self.name = tieval_doc.name
            self.text = tieval_doc.text
            self.entities = {Timex(tieval_timex=ent) if isinstance(ent, tieval.entities.Timex) else Event(tieval_event=ent) for ent in tieval_doc.entities}
            self.timexs = {ent for ent in self.entities if isinstance(ent, Timex)}
            self.events = {ent for ent in self.entities if isinstance(ent, Event)}
            self.signals = set()  # tieval doesn't have signals, so empty set
            self.tlinks = set()

            def _entity_key(entity):
                if isinstance(entity, Timex) or isinstance(entity, tieval.entities.Timex):
                    return ("timex", entity.id)
                return ("event", entity.id)

            canonical_entities = {_entity_key(entity): entity for entity in self.entities}

            for tlink in tieval_doc.tlinks:
                try:
                    source_key = _entity_key(tlink.source)
                    target_key = _entity_key(tlink.target)

                    source_entity = canonical_entities.get(source_key)
                    target_entity = canonical_entities.get(target_key)

                    if source_entity is None:
                        source_entity = Timex(tieval_timex=tlink.source) if isinstance(tlink.source, tieval.entities.Timex) else Event(tieval_event=tlink.source)
                        canonical_entities[source_key] = source_entity
                        self.entities.add(source_entity)
                        if isinstance(source_entity, Timex):
                            self.timexs.add(source_entity)
                        else:
                            self.events.add(source_entity)

                    if target_entity is None:
                        target_entity = Timex(tieval_timex=tlink.target) if isinstance(tlink.target, tieval.entities.Timex) else Event(tieval_event=tlink.target)
                        canonical_entities[target_key] = target_entity
                        self.entities.add(target_entity)
                        if isinstance(target_entity, Timex):
                            self.timexs.add(target_entity)
                        else:
                            self.events.add(target_entity)

                    self.tlinks.add(TLink(source=source_entity, target=target_entity, relation=str(tlink.relation)))
                except Exception as e:
                    print(e)
                    continue
            dct_timex = [tmx for tmx in self.timexs if tmx.is_dct]
            if dct_timex:
                self.dct = dct_timex[0]
            else:
                self.dct = None
            self.language = tieval_doc._text.language
        
        # ====== handle name, text, entities, tlinks, language ======
        else:
            self.name = name
            self.text = text
            self.entities = entities if entities is not None else set()
            self.timexs = {ent for ent in self.entities if isinstance(ent, Timex)}
            self.events = {ent for ent in self.entities if isinstance(ent, Event)}
            self.signals = {ent for ent in self.entities if isinstance(ent, Signal)}
            self.tlinks = set(tlinks) if tlinks is not None else set()
            dct_timex = [tmx for tmx in self.timexs if tmx.is_dct]
            if dct_timex:
                self.dct = dct_timex[0]
            else:
                self.dct = None
            self.language = language

        # If DCT exists but has no offsets (e.g. TempEval3 format where DCT is
        # outside <TEXT>), prepend it to the text so it appears in marked_text
        # and has valid offsets for the prediction pipeline and closure ordering.
        if self.dct is not None and self.dct.offsets is None and self.text is not None:
            prefix = f"Document Creation Time: {self.dct.text}\n"
            prefix_len = len(prefix)
            # Shift all existing entity offsets forward
            for entity in self.entities:
                if entity.offsets is not None:
                    entity.offsets = (entity.offsets[0] + prefix_len, entity.offsets[1] + prefix_len)
            # Set DCT offsets to the span of the date text within the prefix
            dct_start = len("Document Creation Time: ")
            self.dct.offsets = (dct_start, dct_start + len(self.dct.text))
            self.text = prefix + self.text

        self.start_point = start_point
        self.tlinks = self._modify_tlinks()
        self.marked_text = self._get_marked_text() if self.text is not None else None
        
        self.isolation_threshold = isolation_threshold
        self.isolated_entities = []

        # NarrativeTime annotations: dict mapping entity IDs to NT metadata
        # Each entry: {nt_type: str, branch: str, time: str, factuality: str}
        self.nt_annotations = nt_annotations if nt_annotations is not None else {}

        if create_closure:  
            self.tlink_closure = self.create_closure()
            self._identify_isolated_entities()
        else:
            self.tlink_closure = None
    


    def __repr__(self) -> str:
        return f'Document(name={self.name})'

    def __str__(self) -> str:
        return self.text
    
    def _modify_tlinks(self, ignore_event_instances: bool = True):
        if ignore_event_instances:
            self.ignore_event_instances()
        if self.start_point:
            all_rel = all_relations(include_unknown = True, start_point = True)
            for tlink in self.tlinks:
                if tlink.relation not in all_rel:
                    if tlink.relation != Relations.UNKNOWN:
                        print(f"Relation {tlink.relation} not in all_relations")
                    tlink.relation = Relations.UNKNOWN_START_POINT
        return self.tlinks

            

    def _get_marked_text(self) -> str:
        """
        Mark entities in text with <entityType(id)> format.
        
        Adds markup to text that clearly identifies temporal entities for 
        relationship prediction. Entities are marked with their text and ID
        in a format that's easy for language models to process.
        
        Returns:
            Text with entities marked as <entityName(id)>
            
        Example:
            >>> get_marked_text("John arrived yesterday", events, timexs)
            "John <arrived(e1)> <yesterday(t1)>"
        """
        # Combine all entities and sort by position (forward to maintain offsets)
        all_entities = list(self.entities)

        all_entities.sort(key=lambda x: x.offsets[0] if x.offsets is not None else -1, reverse=False)
        
        marked_text = self.text
        offset = 0
        for entity in all_entities:
            if entity.offsets is None:
                continue
            start, end = entity.offsets[0], entity.offsets[1]
            original_text = entity.text
            
            # Create marked version: <entityText(id)>
            marked_entity = f"<{entity.format_str()}>"
            
            # Replace in text with offset adjustment
            marked_text = marked_text[:start + offset] + marked_entity + marked_text[end + offset:]
            offset += (len(marked_entity) - len(original_text))
        
        return marked_text
    

    def create_closure(self) -> TlinkClosure:
        return TlinkClosure(entities=self.entities, tlinks=self.tlinks, start_point=self.start_point)

    def is_isolated(self, entity: Entity, threshold: float = None) -> bool:
        """
        Check if an entity is isolated based on the proportion of its relations that are UNKNOWN.
        
        Args:
            entity: The entity to check.
            threshold: The threshold for the proportion of UNKNOWN relations. 
                       If None, uses self.isolation_threshold.
                       
        Returns:
            True if the proportion of UNKNOWN/UNKNOWN_START_POINT relations is >= threshold.
        """
        if threshold is None:
            threshold = self.isolation_threshold
            
        if self.tlink_closure is None:
            return False 
            
        # Get all tlinks involving this entity from the closure
        relevant_tlinks = [
            tlink for tlink in self.tlink_closure.all_tlinks.values()
            if tlink.source == entity or tlink.target == entity
        ]
        
        if not relevant_tlinks:
            return True # No relations -> Isolated
            
        total_relations = len(relevant_tlinks)
        unknown_relations = 0
        
        target_relations = {Relations.UNKNOWN, Relations.UNKNOWN_START_POINT}
        
        for tlink in relevant_tlinks:
            if tlink.relation in target_relations:
                unknown_relations += 1
                
        return (unknown_relations / total_relations) >= threshold

    def _identify_isolated_entities(self):
        """Populate self.isolated_entities with entities that are isolated."""
        isolated_entities = []
        if self.tlink_closure is None:
            return
            
        # Iterate over all entities
        for entity in self.entities:
             if self.is_isolated(entity):
                 isolated_entities.append(entity)
        
        self.isolated_entities = isolated_entities

    def get_nt_annotation(self, entity_id: str) -> Optional[dict]:
        """
        Get NarrativeTime annotation for an entity by ID.

        Args:
            entity_id: The entity ID (e.g., 'e1', 't0')

        Returns:
            Dict with NT metadata (nt_type, branch, time, factuality) or None if not found
        """
        return self.nt_annotations.get(entity_id)

    def set_nt_annotation(self, entity_id: str, nt_type: str = None, branch: str = None,
                          time: str = None, factuality: str = None):
        """
        Set NarrativeTime annotation for an entity by ID.

        Args:
            entity_id: The entity ID (e.g., 'e1', 't0')
            nt_type: NT event type (e.g., 'bounded', 'unbounded')
            branch: Branch information for the entity
            time: Time value
            factuality: Factuality value
        """
        self.nt_annotations[entity_id] = {
            'nt_type': nt_type,
            'branch': branch,
            'time': time,
            'factuality': factuality
        }

    def set_nt_annotations_bulk(self, annotations: dict):
        """
        Set multiple NarrativeTime annotations at once.

        Args:
            annotations: Dict mapping entity IDs to their NT metadata dicts
        """
        self.nt_annotations.update(annotations)

    def ignore_event_instances(self):
        for tlink in self.tlinks:
            if isinstance(tlink.source, EventInstance):
                tlink.source = tlink.source.event
            if isinstance(tlink.target, EventInstance):
                tlink.target = tlink.target.event
                
    def get_pairs_for_classification(self, all_pairs: bool = False, formated: bool = False) -> List[Union[Tuple[Entity, Entity], str]]:
        """
        Get entity pairs for temporal relationship classification.
              
        Args:
            all_pairs: Whether to generate all possible pairs from entities or to extract pairs from existing TLinks
            formated: Whether to return formatted pairs or not
            
        Returns:
            List of tuples representing entity pairs for classification
        """
        pairs = []

        if all_pairs:
            # Generate all possible pairs from entities
            all_entities = list(self.timexs) + list(self.events) + list(self.signals)
            for entity in all_entities:
                for other_entity in all_entities:
                    if entity != other_entity:
                        if formated:
                            pairs.append(entity.format_str() + " -- " + other_entity.format_str())
                        else:
                            pairs.append((entity, other_entity))
        else:
            for tlink in self.tlinks:
                if formated:
                    pairs.append(tlink.source.format_str() + " -- " + tlink.target.format_str())
                else:
                    pairs.append((tlink.source, tlink.target))
        
        return pairs

    
    def to_dspy_format(self, task: Literal["timex", "event", "tlink"], guidelines: str = None) -> dspy.Example:
        """
        Convert the document to a dspy example for timex, event, or tlink prediction.
        Args:
            task: The task to convert the document to (timex, event, or tlink)
        Returns:
            dspy example for timex, event, or tlink prediction
        """
        if task == "timex":
            return None # TODO: add timex examples
        elif task == "event":
            return None # TODO: add event examples
        elif task == "tlink":
            # Calculate tlink closure if not already done
            if self.tlink_closure is None:
                raise ValueError("Tlink closure not calculated")
            
            tlink_example = dspy.Example({
                "marked_text": self.marked_text,
                "entities_pairs": self.get_pairs_for_classification(all_pairs=True),
                "guidelines": guidelines,
                "tlink_annotations": self.tlink_closure.initial_tlinks.values(),
                "tlink_closure": self.tlink_closure.get_tlinks(relation_mode="all")
                }).with_inputs("marked_text", "entities_pairs", "guidelines")
            return tlink_example
        else:
            raise ValueError(f"Invalid task: {task}, task must be one of timex, event, or tlink")

    def to_dict(self) -> dict:
        """
        Convert document to a dictionary representation.

        Returns:
            Dictionary containing document data including NT annotations if present
        """
        result = {
            'name': self.name,
            'text': self.text,
            'language': self.language,
            'entities': [ent.to_dict() for ent in self.entities],
            'tlinks': [tlink.to_dict() for tlink in self.tlinks],
            'start_point': self.start_point,
            'isolation_threshold': self.isolation_threshold,
        }
        if self.nt_annotations:
            result['nt_annotations'] = self.nt_annotations
        return result
