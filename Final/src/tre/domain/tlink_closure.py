from tre.domain.entities import Entity, TLink, EventInstance
from typing import Dict, Iterable, Literal, Optional, Tuple
from tre.domain.temporal_relations import Relations, is_sub_relation, get_separate_relations
import numpy as np
from tre.domain import temporal_relations
import time
from collections import defaultdict, deque
from copy import deepcopy
import pickle
import random
import time
import networkx as nx
from tre.calibration.isotonic import _to_probability


class Chain:
    """
    A chain is a sequence of entities and relations and the result of the chain is the relation between the first and last entity.
    for example:
    e1 -r1-> e2 -r2-> e3 => e1 -r3-> e3

    the chain is represented as three entities and three relations:
    e1 -r1-> e2 -r2-> e3 => e1 -r3-> e3
    
    """

    def __init__(self, e1: Entity, e2: Entity, e3: Entity, r1: Relations, r2: Relations, r3: Relations):
        self.e1 = e1
        self.e2 = e2
        self.e3 = e3
        self.r1 = r1
        self.r2 = r2
        self.r3 = r3


    def __str__(self) -> str:
        return f"{self.e1.format_str()} -{temporal_relations.get_relations_names(self.r1)}-> {self.e2.format_str()} -{temporal_relations.get_relations_names(self.r2)}-> {self.e3.format_str()} ===> {self.e1.format_str()} -{temporal_relations.get_relations_names(self.r3)}-> {self.e3.format_str()}"
    
    def __hash__(self) -> int:
        return hash((self.e1, self.e2, self.e3, self.r1, self.r2, self.r3))
    
    def __eq__(self, other: 'Chain') -> bool:
        if not isinstance(other, Chain):
            return False
        return self.e1 == other.e1 and self.e2 == other.e2 and self.e3 == other.e3 and self.r1 == other.r1 and self.r2 == other.r2 and self.r3 == other.r3

class Relations_union:
    def __init__(self, current_relation: Iterable[Relations], new_relation: Iterable[Relations], result_relation: Iterable[Relations]):
        self.current_relation = current_relation
        self.new_relation = new_relation
        self.result_relation = result_relation

    def __str__(self) -> str:
        return f"{temporal_relations.get_relations_names(self.current_relation)} & {temporal_relations.get_relations_names(self.new_relation)} ===> {temporal_relations.get_relations_names(self.result_relation)}"
    
    def __hash__(self) -> int:
        return hash((self.current_relation, self.new_relation, self.result_relation))
    
    def __eq__(self, other: 'Relations_union') -> bool:
        if not isinstance(other, Relations_union):
            return False
        return self.current_relation == other.current_relation and self.new_relation == other.new_relation and self.result_relation == other.result_relation

class Trace:
    def __init__(self, change_nature: Literal["initial", "added", "closure", "set", "contradiction", "locked", "inverse", "fallback"],
                 relation: Relations, confidence: float = 0.0, explanation: str = "", chain: Chain = None, relations_union: Relations_union = None, related_pairs_depth: dict = None):
        self.change_nature = change_nature
        self.relation = relation
        self.confidence = confidence
        self.explanation = explanation
        self.chain = chain
        self.relations_union = relations_union
        self.related_pairs_depth = related_pairs_depth

        if change_nature == "closure" and chain is None and relations_union is None:
            raise ValueError("Explanation must be provided for closure change nature")

    def __str__(self) -> str:

        ret_str = f"\n\nchange_nature: {self.change_nature}\nrelation: {temporal_relations.get_relations_names(self.relation)}"
        if self.chain:
            ret_str += f"\nchain: {self.chain}"
        if self.relations_union:
            ret_str += f"\nrelations_union: {self.relations_union}"
        if self.related_pairs_depth:
            ret_str += f"\nrelated_pairs_depth: \n{self.related_pairs_depth}"
        return ret_str  
    
    def __repr__(self) -> str:
        return self.__str__()

    def __hash__(self) -> int:
        return hash((self.change_nature, self.relation, self.chain, self.relations_union))

    def __eq__(self, other: 'Trace') -> bool:
        if not isinstance(other, Trace):
            return False
        return self.change_nature == other.change_nature and self.relation == other.relation and self.chain == other.chain and self.relations_union == other.relations_union

class TlinkClosure:
    def __init__(self, entities: Iterable[Entity]=set(), tlinks: Iterable[TLink]=set(), start_point: bool = False, confidence_calibrator = None, conflict_resolution: Literal["accumulate", "confidence"] = "accumulate", confidence_threshold: float = 0.0):
        if not entities and not tlinks:
            raise ValueError("Either entities or tlinks must be provided")
        if entities:
            self.entities = entities
        else:
            self.entities = set()
            for tlink in tlinks:
                self.entities.add(tlink.source)
                self.entities.add(tlink.target)
        
        self.start_point = start_point
        # Confidence propagation
        self.confidence_calibrator = confidence_calibrator 
        self.tlinks_confidences = defaultdict(float) # key: (i, j), value: float
        self.conflict_resolution = conflict_resolution
        self.confidence_threshold = confidence_threshold
        self.unknown_relation = Relations.UNKNOWN_START_POINT if start_point else Relations.UNKNOWN
        
        self.entity_to_idx = {entity: i for i, entity in enumerate(sorted(self.entities))}
        self.idx_to_entity = {i: entity for entity, i in self.entity_to_idx.items()}
        self.initial_tlinks = {(self.entity_to_idx[self.leagal_entity(tlink.source)], self.entity_to_idx[self.leagal_entity(tlink.target)]): tlink for tlink in tlinks}
        self.all_tlinks = self._set_all_tlinks()
        self.added_tlinks = self.initial_tlinks.copy()
        self.unlabeled_pairs = self._reset_unlabeled_pairs()
        self.tlinks_matrices = self._set_initialize_matrix()
        self.traces = self._set_initialize_traces()
        self.contradiction = False
        self.difficulty_scores = None
        self.lookup_table = self._create_lookup_table() if not start_point else self._create_start_point_lookup_table()
        self.possible_contradiction_tlinks = defaultdict(dict)
        self.cash_added_tlinks = defaultdict(list)
        
        # Initialize ILP solver as instance variable (lazy initialization approach)
        self.ilp_solver = None  # Will be created when first needed
       
        self._reset_confidences()
        self.calculate_closure()

    def set_confidence_calibrator(self, calibrator):
        self.confidence_calibrator = calibrator

    def set_difficulty_scorer(self, scorer):
        """Set a DifficultyStrategy and compute scores for this closure."""
        self.difficulty_scores = scorer.compute_scores(self)
        # Reset cached sorted pairs so they're rebuilt with new scores
        if hasattr(self, '_difficulty_sorted_pairs'):
            self._difficulty_sorted_pairs = None

    def _update_confidence(self, i: int, j: int, new_confidence: float):
        if new_confidence is None:
            return
        # self.tlinks_confidences[(i, j)] = self._calibrate_confidence(new_confidence)
        if new_confidence < self.confidence_threshold:
            print(f"Confidence score for ({self.idx_to_entity[i]} - ({i}), {self.idx_to_entity[j]} - ({j})) is {new_confidence}")
        self.tlinks_confidences[(i, j)] = new_confidence
    
    def get_confidence(self, i: int, j: int) -> float:
        return self.tlinks_confidences.get((i, j), 0.0)

    def _calibrate_confidence(self, confidence: float) -> float:
        if self.confidence_calibrator:
            prob = _to_probability(confidence)
            calibrated = self.confidence_calibrator.predict([prob])[0]
            return calibrated
        return _to_probability(confidence)

    def calibrate_all_tlinks(self):
        for tlink in self.all_tlinks.values():

            tlink.calibrated_confidence_score = self._calibrate_confidence(tlink.confidence_score)


    def _reset_confidences(self):
        self.tlinks_confidences.clear()
        for (u, v), tlink in self.added_tlinks.items():
            if tlink.calibrated_confidence_score is not None:
                conf = tlink.calibrated_confidence_score
                if conf < self.confidence_threshold:
                    print(f"Confidence score for ({self.idx_to_entity[u]} - ({u}), {self.idx_to_entity[v]} - ({v})) is {conf}")
                self._update_confidence(u, v, conf)
                self._update_confidence(v, u, conf)
        for i in range(len(self.entities)):
            self._update_confidence(i, i, 100)


    def leagal_entity(self, entity: Entity):
        if isinstance(entity, EventInstance):
            return entity.event
        return entity

    def get_tlinks(self, relation_mode: Literal["single_relation", "multi_relation", "UNKNOWN", "all"] = "all"):
        if relation_mode == "all":
            return list(self.all_tlinks.values())
        elif relation_mode == "single_relation":
            return {tlink for tlink in self.all_tlinks.values() if tlink.relation.is_single_relation()}
        elif relation_mode == "multi_relation":
            return {tlink for tlink in self.all_tlinks.values() if not tlink.relation.is_single_relation()}
        elif relation_mode == "UNKNOWN":
            return {tlink for tlink in self.all_tlinks.values() if tlink.relation == self.unknown_relation}

    def reset_contradiction(self, mode: Literal["before", "after"], matrix=None, traces=None, set_changes=True, known_tlinks=None):
        if mode == "before":
            self.contradiction = False
            self.possible_contradiction_tlinks = defaultdict(dict)
            self.cash_added_tlinks = defaultdict(list)
        elif mode == "after":
            new_matrix = self.tlinks_matrices[-1].copy() if matrix is None else matrix.copy()
            temp_traces = self.traces.copy() if traces is None else traces.copy()
            for i in range(new_matrix.shape[0]):
                for j in range(new_matrix.shape[1]):
                    if new_matrix[i, j] == Relations.CONTRADICTION.value:
                        if known_tlinks and (i, j) in known_tlinks:
                            new_matrix[i, j] = known_tlinks[(i, j)].relation.value
                            new_matrix[j, i] = temporal_relations.get_inverse_relation(known_tlinks[(i, j)].relation).value
                            fallback_depth = len(temp_traces[(i, j)]) - 1
                            tlink = known_tlinks[(i, j)]

                            temp_traces[(i, j)].append(Trace(change_nature="fallback", relation=tlink.relation, confidence=tlink.calibrated_confidence_score, explanation=tlink.explanation, related_pairs_depth={(i, j): fallback_depth})) # need to think about this
                            temp_traces[(j, i)].append(Trace(change_nature="inverse", relation=temporal_relations.get_inverse_relation(tlink.relation), confidence=tlink.calibrated_confidence_score, explanation=tlink.explanation, related_pairs_depth={(i, j): fallback_depth})) # need to think about this
                            continue
                        relation, fallback_depth = self._find_last_relation(i, j, return_depth=True)
                        if fallback_depth == 0:
                            print(f"Warning: No fallback depth found for {self.idx_to_entity[i].format_str()} and {self.idx_to_entity[j].format_str()}")
                            # continue
                        new_matrix[i, j] = relation
                        trace = Trace(change_nature="fallback", relation=Relations(relation), related_pairs_depth={(i, j): fallback_depth})
                        temp_traces[(i, j)].append(trace)
            if set_changes:
                self._add_matrix(new_matrix)
                self.traces = temp_traces
            return new_matrix, temp_traces

    def confidence_merge_relations(self, i: int, j: int, orig_relation: Relations, orig_confidence: float, candidate_relation: Relations, candidate_confidence: float, deal_contradiction: bool = True) -> Relations:
        if not isinstance(orig_relation, Relations):
            orig_relation = Relations(orig_relation)
        if not isinstance(candidate_relation, Relations):
            candidate_relation = Relations(candidate_relation)
        if orig_relation == candidate_relation and orig_confidence == candidate_confidence:
            return orig_relation, orig_confidence
        new_relation = None
        new_confidence = None
        itersec_relations = orig_relation & candidate_relation
        if orig_relation == candidate_relation:
            new_relation = orig_relation
            new_confidence = max(orig_confidence, candidate_confidence)
        elif itersec_relations:
            if is_sub_relation(orig_relation, candidate_relation):
                new_relation = itersec_relations
                new_confidence = orig_confidence
            elif is_sub_relation(candidate_relation, orig_relation):
                new_relation = itersec_relations
                new_confidence = candidate_confidence
        else:
            if deal_contradiction:
                if orig_confidence >= candidate_confidence:
                    new_relation = orig_relation
                    new_confidence = orig_confidence
                else:
                    new_relation = candidate_relation
                    new_confidence = candidate_confidence
            else:
                new_relation = Relations.CONTRADICTION
                new_confidence = 1
        if new_confidence < self.confidence_threshold:
            print(f"Confidence score for ({self.idx_to_entity[i]} - ({i}), {self.idx_to_entity[j]} - ({j})) is {new_confidence}")
        self._update_confidence(i, j, new_confidence)
        return new_relation, new_confidence
        

    def update_tlinks(self, tlinks: Iterable[TLink], mode: Literal["add", "contradiction_correction"], skip_contradiction=False):
        new_matrix = self._get_added_tlinks_matrix()
        updated_traces = self._get_added_tlinks_traces()
        self._reset_confidences()

        for tlink in tlinks:
            source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
            target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
            if source not in self.entities or target not in self.entities:
                raise ValueError(f"one of the tlinks entities: {tlink.source.format_str()} {tlink.target.format_str()} has not found in the entities")
            
            source_idx = self.entity_to_idx[source]
            target_idx = self.entity_to_idx[target]
            current_relation = Relations(new_matrix[source_idx, target_idx])
            current_inverse_relation = Relations(new_matrix[target_idx, source_idx])
            trace_depth = len(updated_traces[(source_idx, target_idx)])

            # Use calibrated confidence if available, otherwise fall back to raw score
            effective_confidence = tlink.calibrated_confidence_score if tlink.calibrated_confidence_score is not None else tlink.confidence_score

            if mode == "add":
                if self.conflict_resolution == "confidence":
                    new_relation, _ = self.confidence_merge_relations(source_idx, target_idx, current_relation, self.get_confidence(source_idx, target_idx), tlink.relation, effective_confidence)
                    new_inverse_relation, _ = self.confidence_merge_relations(target_idx, source_idx, current_inverse_relation, self.get_confidence(target_idx, source_idx), temporal_relations.get_inverse_relation(tlink.relation), effective_confidence)
                else:
                    new_relation = current_relation & tlink.relation
                    new_inverse_relation = current_inverse_relation & temporal_relations.get_inverse_relation(tlink.relation)
                    if effective_confidence is not None:
                        self._update_confidence(source_idx, target_idx, effective_confidence)
                        self._update_confidence(target_idx, source_idx, effective_confidence)
                relations_union = Relations_union(current_relation=current_relation, new_relation=tlink.relation, result_relation=new_relation)
                trace = Trace(change_nature="added", relation=new_relation, confidence=effective_confidence, explanation=tlink.explanation, relations_union=relations_union)
                inverse_trace = Trace(change_nature="inverse", relation=new_inverse_relation, confidence=effective_confidence, explanation=tlink.explanation, related_pairs_depth={(source_idx, target_idx): trace_depth})# if new_inverse_relation != Relations.CONTRADICTION.value else Relations.UNKNOWN)
                self.added_tlinks[(source_idx, target_idx)] = tlink

            elif mode == "contradiction_correction":
                new_relation = tlink.relation
                new_inverse_relation = temporal_relations.get_inverse_relation(tlink.relation)
                trace = Trace(change_nature="set", relation=new_relation, confidence=tlink.calibrated_confidence_score, explanation=tlink.explanation)
                inverse_trace = Trace(change_nature="inverse", relation=new_inverse_relation, confidence=tlink.calibrated_confidence_score, explanation=tlink.explanation, related_pairs_depth={(source_idx, target_idx): trace_depth})# if new_inverse_relation != Relations.CONTRADICTION.value else Relations.UNKNOWN)
                self.added_tlinks[(source_idx, target_idx)] = tlink
                confidence = tlink.calibrated_confidence_score if tlink.calibrated_confidence_score is not None else 0.5
                self._update_confidence(source_idx, target_idx, confidence)

            if new_relation == Relations.CONTRADICTION or new_inverse_relation == Relations.CONTRADICTION:
                if not skip_contradiction:
                    self.contradiction = True
                    self._add_matrix(new_matrix)
                    return
            if new_relation != current_relation or new_relation == Relations.UNKNOWN:
                updated_traces[(source_idx, target_idx)].append(trace)
            if new_inverse_relation != current_inverse_relation or new_inverse_relation == Relations.UNKNOWN:
                updated_traces[(target_idx, source_idx)].append(inverse_trace)
            new_matrix[source_idx, target_idx] = new_relation.value
            new_matrix[target_idx, source_idx] = new_inverse_relation.value
            
        self._add_matrix(new_matrix)

        closed_matrix, updated_traces = self.calculate_closure(matrix=new_matrix, skip_contradiction=True, set_changes=False, traces=updated_traces)
        self._add_matrix(closed_matrix)
        self._update_contradictions(matrix=closed_matrix, traces=updated_traces)
        self._update_all_tlinks(matrix=closed_matrix)
        self.traces = updated_traces


    def calculate_closure(self, max_iter=10, skip_contradiction=False, matrix=None, traces=None, set_changes=True):
        if traces is None:
            traces = self.traces
        n = self.tlinks_matrices[-1].shape[0]
       
        M_relations = self.tlinks_matrices[-1].copy() if matrix is None else matrix.copy()

        print("--- Starting Transitive Closure Computation ---")

        start_time = time.time()
        number_of_contradictions = 0
        for iteration in range(max_iter):
            iteration_start_time = time.time()
            M_relations_prev = M_relations.copy()
            tlinks_confidences_prev = self.tlinks_confidences.copy()
   
            # First, calculate the combined constraint from all paths
            try:
                for i in range(n):
                    for j in range(n):
                        for k in range(n):
                            current_relation = M_relations[i, j]
                            if k == j or k == i or current_relation == Relations.CONTRADICTION.value:
                                continue 
                            relation_i_k = M_relations[i, k] if M_relations[i, k] != Relations.CONTRADICTION.value else self._find_last_relation(i, k, traces=traces, return_depth=False)
                            relation_k_j = M_relations[k, j] if M_relations[k, j] != Relations.CONTRADICTION.value else self._find_last_relation(k, j, traces=traces, return_depth=False)
                            if relation_k_j == self.unknown_relation.value or relation_i_k == self.unknown_relation.value:
                                pass
                                # print(f"Unknown relation found in relation between: ({i}, {j})")
                            confidence_i_k = self.get_confidence(i, k)
                            confidence_k_j = self.get_confidence(k, j)
            
                            allowed_relations = self.lookup_table[relation_i_k, relation_k_j] # was M_relations_prev[i, k], M_relations_prev[k, j]
                            if allowed_relations == Relations.CONTRADICTION.value:
                                print(f"Contradiction found in relation between: ({i}, {j})")

                            # new_relations = M_relations[i, j] & allowed_relations
                            candidate_confidence = min(confidence_i_k, confidence_k_j)
                            current_confidence = self.get_confidence(i, j)
                            if self.conflict_resolution == "confidence":
                                # TODO: deal with contradictions
                                new_relations, _ = self.confidence_merge_relations(i, j, current_relation, current_confidence, allowed_relations, candidate_confidence, deal_contradiction=True)
                            else:
                                new_relations = current_relation & allowed_relations
                            if new_relations != current_relation:
                                chain = Chain(self.idx_to_entity[i], self.idx_to_entity[k], self.idx_to_entity[j], relation_i_k, relation_k_j, allowed_relations) # was M_relations_prev[i, k], M_relations_prev[k, j]
                                i_k_depth = len(traces[(i, k)]) - 1
                                k_j_depth = len(traces[(k, j)]) - 1
                                related_pairs_depth = {(i, k): i_k_depth, (k, j): k_j_depth}
                                relations_union = Relations_union(current_relation=M_relations[i, j], new_relation=allowed_relations, result_relation=new_relations)
                                trace = Trace(change_nature="closure", relation=Relations(new_relations), chain=chain, relations_union=relations_union, related_pairs_depth=related_pairs_depth)
                                traces[(i, j)].append(trace)
                                if new_relations == Relations.CONTRADICTION.value: # or new_inverse_relations == Relations.CONTRADICTION.value:
                                    number_of_contradictions += 1
                                    if not skip_contradiction:
                                        self.contradiction = True
                                        self._add_matrix(M_relations)
                                        print(f"Contradiction found in relation between: ({i}, {j})")
                                        return
                            if isinstance(new_relations, Relations):
                                M_relations[i, j] = new_relations.value
                            else:
                                M_relations[i, j] = new_relations
            except Exception as e:
                print(f"Error in iteration {iteration+1}: {str(e)}")
                raise
            iteration_time = time.time() - iteration_start_time
            print(f"Iteration {iteration+1} completed in {iteration_time:.4f} seconds")
            
            if np.array_equal(M_relations, M_relations_prev) and tlinks_confidences_prev == self.tlinks_confidences:
                total_time = time.time() - start_time
                print(f"\n--- Converged after {iteration+1} iterations in {total_time:.4f} seconds. ---")
                break
        
        if iteration == max_iter - 1:
            total_time = time.time() - start_time
            print(f"\n--- Reached max {max_iter} iterations without convergence in {total_time:.4f} seconds. ---")
        return M_relations, traces


   

    def find_added_tlinks(self, entity_1: Entity, entity_2: Entity, depth: int = -1, traces = None, cash_added_tlinks = None, use_cash = True):
        if traces is None:
            traces = self.traces
        added_tlinks = set()
        depth = depth if depth != -1 else len(traces[(self.entity_to_idx[entity_1], self.entity_to_idx[entity_2])]) - 1
        cash_added_tlinks = self.cash_added_tlinks if cash_added_tlinks is None else cash_added_tlinks
        main_entity_1_idx = self.entity_to_idx[entity_1]
        main_entity_2_idx = self.entity_to_idx[entity_2]
        main_added_cash_key = (traces[(main_entity_1_idx, main_entity_2_idx)][depth], main_entity_1_idx, main_entity_2_idx)
        stack = deque([(entity_1, entity_2, depth)])
        seen = set()
        used_cash = False
        start_time = time.time()
        while stack:
            entity_1, entity_2, depth = stack.popleft()
            entity_1_idx = self.entity_to_idx[entity_1]
            entity_2_idx = self.entity_to_idx[entity_2]
            added_cash_key = (traces[(entity_1_idx, entity_2_idx)][depth], entity_1_idx, entity_2_idx)
            if cash_added_tlinks.get(added_cash_key) is not None and use_cash:
                added_tlinks.update(cash_added_tlinks[added_cash_key])
                used_cash = True
                continue
            try:
                if depth == -1:
                    depth = len(traces[(self.entity_to_idx[entity_1], self.entity_to_idx[entity_2])]) - 1
                trace = traces[(self.entity_to_idx[entity_1], self.entity_to_idx[entity_2])][depth]
            except KeyError:
                print(f"Warning: No trace found for {entity_1.format_str()} and {entity_2.format_str()} at depth {depth}")
                continue
            if depth == 0:
                continue
            #"initial", "added", "closure", "set", "contradiction", "locked", "inverse", "fallback"
            if trace.change_nature == "locked": # for debugging
                print(f"Locked trace found for {entity_1.format_str()} and {entity_2.format_str()} at depth {depth}") # for debugging
            if trace.change_nature == "fallback" or trace.change_nature == "contradiction":
                fallback_depth = trace.related_pairs_depth[(self.entity_to_idx[entity_1], self.entity_to_idx[entity_2])]
                if (entity_1, entity_2, fallback_depth) not in seen:
                    stack.append((entity_1, entity_2, fallback_depth))
                    seen.add((entity_1, entity_2, fallback_depth))
            elif (trace.change_nature == "added" or trace.change_nature == "set") and trace.relation != Relations.UNKNOWN:
                tlink = TLink(entity_1, entity_2, trace.relation, confidence_score=trace.confidence, explanation=trace.explanation)
                added_tlinks.add(tlink)
                if trace.change_nature == "added" and (entity_1, entity_2, depth-1) not in seen:
                    stack.append((entity_1, entity_2, depth-1))
                    seen.add((entity_1, entity_2, depth-1))
            elif trace.change_nature == "closure":
                if (entity_1, entity_2, depth-1) not in seen:
                    stack.append((entity_1, entity_2, depth-1))
                    seen.add((entity_1, entity_2, depth-1))
                entity_3 = trace.chain.e2
                depth1_3 = trace.related_pairs_depth[(self.entity_to_idx[entity_1], self.entity_to_idx[entity_3])]
                if (entity_1, entity_3, depth1_3) not in seen:
                    stack.append((entity_1, entity_3, depth1_3))
                    seen.add((entity_1, entity_3, depth1_3))
                depth3_2 = trace.related_pairs_depth[(self.entity_to_idx[entity_3], self.entity_to_idx[entity_2])]
                if (entity_3, entity_2, depth3_2) not in seen:
                    stack.append((entity_3, entity_2, depth3_2))
                    seen.add((entity_3, entity_2, depth3_2))
            elif trace.change_nature == "inverse":
                depth = trace.related_pairs_depth[(self.entity_to_idx[entity_2], self.entity_to_idx[entity_1])]
                if (entity_2, entity_1, depth) not in seen:
                    stack.append((entity_2, entity_1, depth))
                    seen.add((entity_2, entity_1, depth))
        end_time = time.time()
        if use_cash:
            cash_added_tlinks[main_added_cash_key] = list(added_tlinks) # if cash_added_tlinks has passed, it will be updated it otherwise it will update the global cash_added_tlinks        return list(added_tlinks)

        return list(added_tlinks)


    def print_matrix_relations(self, matrix_mode: Literal["initial", "final"], relation_mode: Literal["single_relation", "multi_relation", "all"] = "all"):
        M_relations = self.tlinks_matrices[-1] if matrix_mode == "final" else self.tlinks_matrices[0]
        n = M_relations.shape[0]
        for i in range(n):
            for j in range(n):
                val = M_relations[i, j]
                flag = Relations(val)
                possible_relations = [r.name for r in temporal_relations.all_relations() if r in flag and r != Relations.CONTRADICTION]
                
                source = self.idx_to_entity[i]
                target = self.idx_to_entity[j]
                if relation_mode == "all":
                    print(f"({source.format_str()}, {target.format_str()}): {', '.join(possible_relations) if possible_relations else '---CONTRADICTION---'}")
                elif relation_mode == "single_relation":
                    if len(possible_relations) == 1:
                        print(f"({source.format_str()}, {target.format_str()}): {possible_relations}")
                elif relation_mode == "multi_relation":
                    if len(possible_relations) > 1:
                        print(f"({source.format_str()}, {target.format_str()}): {', '.join(possible_relations)}")


    def print_traces(self, trace_modes: Iterable[Literal["initial", "added", "closure"]] = ["initial", "added", "closure"]):
        relevant_pairs = []
        for pair, traces in self.traces.items():
            if any(trace.change_nature in trace_modes for trace in traces):
                relevant_pairs.append((pair, traces))
        
        if not relevant_pairs:
            print("No traces found for the specified trace modes.")
            return
        
        print(f"\n{'='*80}")
        print(f"TRACE SUMMARY - Showing {', '.join(trace_modes)} traces")
        print(f"{'='*80}")
        
        for i, (pair, traces) in enumerate(relevant_pairs, 1):
            entity1 = self.idx_to_entity[pair[0]]
            entity2 = self.idx_to_entity[pair[1]]
            
            print(f"\n[{i}] Entity Pair: <{entity1.format_str()}> ⟷ <{entity2.format_str()}>")
            print("-" * 60)
            
            for j, trace in enumerate(traces, 1):

                print(f"{j}. {trace}")
        
        
        print(f"{'='*80}")
        print(f"Total pairs with traces: {len(relevant_pairs)}")
        print(f"{'='*80}\n")

    def get_unlabeled_pairs(self, n: int = -1):
        return [(self.idx_to_entity[pair[0]], self.idx_to_entity[pair[1]]) for pair in self.unlabeled_pairs][:n]

    def _get_text_position(self, entity: Entity) -> int:
        """
        Extract the start character offset for an entity.

        Handles both Entity objects (which have offsets directly) and
        EventInstance objects (which reference a parent Event with offsets).

        Args:
            entity: An Entity or EventInstance object

        Returns:
            The start character offset (first element of offsets tuple)
        """
        if isinstance(entity, EventInstance):
            offsets = entity.event.offsets
        else:
            offsets = entity.offsets
        if offsets is None:
            return -1
        return offsets[0]

    def _normalize_pair_order(self, i: int, j: int) -> tuple[int, int]:
        """
        Normalize a pair to text order (earlier entity first).

        Given two entity indices, returns them ordered so that the entity
        appearing earlier in the text (lower start offset) comes first.

        Args:
            i: First entity index
            j: Second entity index

        Returns:
            Tuple (earlier_idx, later_idx) based on text position
        """
        entity_i = self.idx_to_entity[i]
        entity_j = self.idx_to_entity[j]
        offset_i = self._get_text_position(entity_i)
        offset_j = self._get_text_position(entity_j)

        if offset_i <= offset_j:
            return (i, j)
        return (j, i)

    def get_allowed_relations(self, source_idx: int, target_idx: int):
        relations_to_return = Relations.UNKNOWN if self.start_point else Relations.UNKNOWN_START_POINT
        allowed_relations_counter = defaultdict(int)
        all_allowed_relations = Relations.CONTRADICTION # (OR of all possible single relations) in case of contradiction in the allowed relations I want to include all possible single relations
        allowed_relations = Relations.UNKNOWN if self.start_point else Relations.UNKNOWN_START_POINT # (AND of allowed relations of each k) 
        current_matrix = self.tlinks_matrices[-1].copy()
        for k in range(current_matrix.shape[0]):
            if k == source_idx or k == target_idx:
                continue
            relation_a = current_matrix[source_idx, k] if current_matrix[source_idx, k] != Relations.CONTRADICTION.value else self._find_last_relation(source_idx, k, return_depth=False)
            relation_b = current_matrix[k, target_idx] if current_matrix[k, target_idx] != Relations.CONTRADICTION.value else self._find_last_relation(k, target_idx, return_depth=False)
            k_allowed_relations = Relations(self.lookup_table[relation_a, relation_b])
            if k_allowed_relations == Relations.CONTRADICTION:
                continue
            # if allowed_relations &= k_allowed_relations is CONTRADICTION then I want to save the allowed_relations and start new allowed_relations with k_allowed_relations from the contradiction
            copy_allowed_relations = deepcopy(allowed_relations)
            for relation in get_separate_relations(k_allowed_relations):
                allowed_relations_counter[relation] += 1
            allowed_relations &= k_allowed_relations
            if allowed_relations == Relations.CONTRADICTION:
                all_allowed_relations |= copy_allowed_relations
                allowed_relations = k_allowed_relations
        if all_allowed_relations == Relations.CONTRADICTION:
            relations_to_return = allowed_relations
        else:
            relations_to_return = all_allowed_relations

        for relation in allowed_relations_counter:
            if relation not in get_separate_relations(relations_to_return):
                allowed_relations_counter[relation] = 0

        return relations_to_return, allowed_relations_counter


    def get_next_batch(self, matrix: np.ndarray=None, batch_size: int=50, mode: Literal["connectivity", "proximity", "difficulty", "random"] = "connectivity", seed: int = 42):
        """
        Select the next batch of entity pairs to predict relations for.

        Supports four selection modes:
        - "connectivity": Prioritizes pairs where entities have high graph connectivity
          (sum of node degrees). This maximizes the information gain for transitive
          closure by selecting well-connected nodes first.
        - "proximity": Prioritizes pairs where entities are closest in the text
          (smallest character offset distance). This follows the intuition that
          temporally related events often appear close together in narrative text.
        - "difficulty": Prioritizes pairs by ascending predicted difficulty (easiest first).
          On first call, sorts all unlabeled pairs by difficulty score and caches the order.
          Subsequent calls walk the cached list to select the next batch of still-unlabeled pairs.
          Requires difficulty_scores to be provided.
        - "random": Randomly samples pairs from the unlabeled pool. Uses a seeded RNG
          for reproducibility without affecting global random state.

        In all modes, pairs are normalized to text order: the entity appearing
        earlier in the document is always the source, and the later entity is
        the target. Both (i, j) and (j, i) are removed from unlabeled pairs when
        a pair is selected.

        Args:
            matrix: Optional relation matrix to use. Defaults to the current matrix.
            batch_size: Maximum number of pairs to return.
            mode: Selection strategy - "connectivity" (default), "proximity", "difficulty", or "random".
            seed: Random seed for reproducibility. Used only by "random" mode.

        Returns:
            List of (source_entity, target_entity) tuples in text order.
        """
        if mode == "difficulty" and self.difficulty_scores is None:
            raise ValueError("difficulty_scores must be set via set_difficulty_scorer() before using mode='difficulty'")

        unlabeled_pairs = set(self.unlabeled_pairs.copy())
        batch = []

        if mode == "connectivity":
            if matrix is None:
                matrix = self.tlinks_matrices[-1]

            # Build graph for connectivity mode
            G = nx.DiGraph()
            num_nodes = len(self.entities)
            G.add_nodes_from(range(num_nodes))

            for i in range(num_nodes):
                for j in range(i+1, num_nodes):
                    if matrix[i, j] != Relations.CONTRADICTION.value and matrix[i, j] != self.unknown_relation.value:
                        G.add_edge(i, j)
            G_simulated = G.copy()

            while len(batch) < batch_size and len(unlabeled_pairs) > 0:
                best_pair = None
                best_score = -1

                for (i, j) in unlabeled_pairs:
                    score = G_simulated.degree(i) + G_simulated.degree(j)
                    if score > best_score:
                        best_score = score
                        best_pair = (i, j)

                if best_pair is None:
                    best_pair = unlabeled_pairs.pop()
                    unlabeled_pairs.discard((best_pair[1], best_pair[0]))
                else:
                    unlabeled_pairs.discard(best_pair)
                    unlabeled_pairs.discard((best_pair[1], best_pair[0]))

                # Normalize pair to text order (earlier entity first)
                normalized_pair = self._normalize_pair_order(best_pair[0], best_pair[1])
                batch.append(normalized_pair)

                # Update simulated graph
                i, j = best_pair
                G_simulated.add_edge(i, j)
                G_simulated.add_edge(j, i)

        elif mode == "proximity":
            while len(batch) < batch_size and len(unlabeled_pairs) > 0:
                best_pair = None
                best_score = float('-inf')

                for (i, j) in unlabeled_pairs:
                    entity_i = self.idx_to_entity[i]
                    entity_j = self.idx_to_entity[j]
                    offset_i = self._get_text_position(entity_i)
                    offset_j = self._get_text_position(entity_j)
                    # Negative distance so smaller distance = higher score
                    score = -abs(offset_i - offset_j)

                    if score > best_score:
                        best_score = score
                        best_pair = (i, j)

                if best_pair is None:
                    best_pair = unlabeled_pairs.pop()
                    unlabeled_pairs.discard((best_pair[1], best_pair[0]))
                else:
                    unlabeled_pairs.discard(best_pair)
                    unlabeled_pairs.discard((best_pair[1], best_pair[0]))

                # Normalize pair to text order (earlier entity first)
                normalized_pair = self._normalize_pair_order(best_pair[0], best_pair[1])
                batch.append(normalized_pair)

        elif mode == "difficulty":
            # On first call, sort all pairs by difficulty ascending and cache
            if not hasattr(self, '_difficulty_sorted_pairs') or self._difficulty_sorted_pairs is None:
                # Sort difficulty_scores dict by value ascending (easiest first), keep only unlabeled pairs
                self._difficulty_sorted_pairs = [
                    pair for pair in sorted(self.difficulty_scores, key=self.difficulty_scores.get)
                    if (pair in unlabeled_pairs or (pair[1], pair[0]) in unlabeled_pairs)
                ]

            seen = set()
            for pair in self._difficulty_sorted_pairs:
                if len(batch) >= batch_size:
                    break
                i, j = pair
                # Skip if already seen symmetric counterpart
                if (j, i) in seen:
                    continue
                # Check if this pair is still unlabeled
                if (i, j) not in unlabeled_pairs and (j, i) not in unlabeled_pairs:
                    continue
                seen.add((i, j))
                unlabeled_pairs.discard((i, j))
                unlabeled_pairs.discard((j, i))
                normalized_pair = self._normalize_pair_order(i, j)
                batch.append(normalized_pair)

            # Fallback: if cached difficulty list misses some still-unlabeled pairs,
            # pick remaining pairs directly so callers always make progress.
            while len(batch) < batch_size and len(unlabeled_pairs) > 0:
                i, j = unlabeled_pairs.pop()
                unlabeled_pairs.discard((j, i))
                normalized_pair = self._normalize_pair_order(i, j)
                batch.append(normalized_pair)

        elif mode == "random":
            rng = random.Random(seed)
            pairs_list = list(unlabeled_pairs)
            sample_size = min(batch_size, len(pairs_list))
            sampled = rng.sample(pairs_list, sample_size)

            seen = set()
            for pair in sampled:
                i, j = pair
                if (j, i) in seen:
                    continue
                seen.add((i, j))
                unlabeled_pairs.discard((i, j))
                unlabeled_pairs.discard((j, i))
                normalized_pair = self._normalize_pair_order(i, j)
                batch.append(normalized_pair)

        else:
            raise ValueError(f"Unknown batch mode: {mode}")

        entities_batch = [(self.idx_to_entity[i], self.idx_to_entity[j]) for i, j in batch]
        return entities_batch

        

    def _ensure_ilp_solver(self):
        """
        Ensure ILP solver is initialized. Creates it if not already present.
        
        This lazy initialization pattern saves memory when ILP is not used,
        but keeps the solver instance reusable across multiple solve calls.
        """
        if self.ilp_solver is None:
            from tre.domain.temporal_ilp import TemporalILP
            self.ilp_solver = TemporalILP(
                lookup_table=self.lookup_table, 
                entity_to_idx=self.entity_to_idx,
                idx_to_entity=self.idx_to_entity,
                start_point=self.start_point
            )
    

    def solve_contradictions(self, method: str = "ilp", **kwargs) -> list:
        """
        Dispatch contradiction resolution to the appropriate strategy.

        Args:
            method: Resolution strategy — "ilp", "ilp_confidence", "confidence", or "naive".
            **kwargs: Forwarded to the underlying solver method.

        Returns:
            List[TLink]: Corrected relations, or empty list on failure.
        """
        if method == "ilp":
            return self.solve_contradictions_ilp(**kwargs)
        elif method == "ilp_confidence":
            return self.solve_contradictions_ilp(use_confidence=True, **kwargs)
        elif method == "naive":
            return []
        else:
            raise ValueError(f"Unknown solve_contradictions method: '{method}'. "
                             f"Note: 'confidence' mode is set via conflict_resolution='confidence' at TlinkClosure init.")

    def solve_contradictions_ilp(self, solver='HiGHS', time_limit=300, verbose=False, use_confidence=False):
        """
        Solve contradictions using Integer Linear Programming optimization.
        
        This method uses ILP to find a globally consistent assignment of temporal
        relations that resolves all contradictions while maximizing agreement with
        transitivity-derived probabilities.
        
        **Workflow:**
        1. Extract problematic pairs and their allowed relation counters
        2. Convert counters to probability distributions
        3. Set up ILP problem with current matrix state
        4. Solve to find optimal consistent assignment
        5. Return corrected TLinks for problematic pairs
        
        Args:
            solver: ILP solver to use ('HiGHS', 'CBC', 'GUROBI')
            time_limit: Maximum solving time in seconds
            verbose: Print detailed solver information
            
        Returns:
            List[TLink]: Corrected relations for problematic pairs, or empty list on failure
        """
        
        # Step 1: Prepare probability distributions for all problematic pairs
        possible_contradiction_tlinks_dict = {
            (self.entity_to_idx[tlink.source], self.entity_to_idx[tlink.target]): tlink for tlink in self.possible_contradiction_tlinks.keys()
        }

        self._ensure_ilp_solver()

        # Build confidence weights when requested
        confidence_weights = {}
        if use_confidence:
            confidence_weights = {
                pair: self.tlinks_confidences.get(pair, 0.5)
                for pair in possible_contradiction_tlinks_dict
            }

        # Step 3: Set up the optimization problem with current state
        try:
            # current_matrix = self.tlinks_matrices[-1].copy()
            added_tlinks_matrix = self._get_added_tlinks_matrix()
            self.ilp_solver.set_problem(added_tlinks_matrix, possible_contradiction_tlinks_dict, confidence_weights=confidence_weights)
            
            # Step 4: Solve the ILP problem
            success = self.ilp_solver.solve(solver_name=solver, time_limit=time_limit, verbose=verbose)
            
            if not success:
                print("[ILP] Failed to find optimal solution")
                return []
            
            # Step 5: Extract corrected TLinks
            corrected_tlinks = self.ilp_solver.get_corrected_tlinks()
            
            changed_pairs = dict()
            for tlink in corrected_tlinks:
                tlink.calibrated_confidence_score = 0.5
                tlink.explanation = "ILP"
                pair = (self.entity_to_idx[tlink.source], self.entity_to_idx[tlink.target])
                relation = tlink.relation
                if possible_contradiction_tlinks_dict[pair].relation != relation:
                    changed_pairs[pair] = relation
            
            print(f"Number of changed pairs: {len(changed_pairs)} / {len(possible_contradiction_tlinks_dict)}")
            return corrected_tlinks
            
        except Exception as e:
            print(f"[ILP] Error during solving: {e}")
            import traceback
            traceback.print_exc()
            return []
    



    #============== helper functions ==============
                  


    def _get_added_tlinks_matrix(self):
        added_tlinks_matrix = self._initialize_matrix(len(self.entities))
        for tlink in self.added_tlinks.values():
            source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
            target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
            added_tlinks_matrix[self.entity_to_idx[source], self.entity_to_idx[target]] = tlink.relation.value
            added_tlinks_matrix[self.entity_to_idx[target], self.entity_to_idx[source]] = temporal_relations.get_inverse_relation(tlink.relation).value
        return added_tlinks_matrix

    def _get_added_tlinks_traces(self):
        added_tlinks_traces = self._set_initialize_traces()
        for tlink in self.added_tlinks.values():
            source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
            target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
            trace_depth = len(added_tlinks_traces[(self.entity_to_idx[source], self.entity_to_idx[target])])
            added_tlinks_traces[(self.entity_to_idx[source], self.entity_to_idx[target])].append(Trace(change_nature="added", relation=tlink.relation, relations_union=Relations_union(current_relation=Relations.UNKNOWN, new_relation=tlink.relation, result_relation=tlink.relation)))
            added_tlinks_traces[(self.entity_to_idx[target], self.entity_to_idx[source])].append(Trace(change_nature="inverse", relation=temporal_relations.get_inverse_relation(tlink.relation), related_pairs_depth={(self.entity_to_idx[source], self.entity_to_idx[target]): trace_depth}))
        return added_tlinks_traces

    def _reset_unlabeled_pairs(self):
        return self.all_tlinks.keys() - self.initial_tlinks.keys()
    
    def _find_last_relation(self, source_idx: int, target_idx: int, traces = None, return_depth: bool = True):
        if traces is None:
            traces = self.traces
        depth = len(traces[(source_idx, target_idx)]) - 1
        for trace in reversed(traces[(source_idx, target_idx)]):
            if trace.relation != Relations.CONTRADICTION:
                break
            depth -= 1
        if return_depth:
            return self.unknown_relation.value, depth
        else:
            return self.unknown_relation.value

    def _update_contradictions(self, matrix: np.ndarray, set_changes = True, traces = None, cash_added_tlinks = None):
        if traces is None:
            traces = self.traces
        contradiction_pairs = defaultdict(set)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if matrix[i, j] == Relations.CONTRADICTION.value:
                    contradiction_pairs[i, j] = set()
        if len(contradiction_pairs) > 0 and set_changes:
            self.contradiction = True
        print(f"Number of contradictions: {len(contradiction_pairs)}") # for debugging
        possible_contradiction_tlinks = defaultdict(dict)
        for index_pair in contradiction_pairs:
            pair = (self.idx_to_entity[index_pair[0]], self.idx_to_entity[index_pair[1]])
            added_contradiction_tlinks = self.find_added_tlinks(pair[0], pair[1], traces=traces, cash_added_tlinks=cash_added_tlinks)
            same_relations_counter = 0
            for c, added_tlink in enumerate(added_contradiction_tlinks):
                if added_tlink not in possible_contradiction_tlinks:
                    allowed_relations, allowed_relations_counter = self.get_allowed_relations(self.entity_to_idx[added_tlink.source], self.entity_to_idx[added_tlink.target])
                    if allowed_relations == added_tlink.relation:
                        if same_relations_counter == len(added_contradiction_tlinks) - 1:
                            print(f"all allowed relations are the same as the added relation for {added_tlink.source.format_str()} and {added_tlink.target.format_str()}") # for debugging
                        same_relations_counter += 1
            
                    if allowed_relations == Relations.CONTRADICTION: # added Relations.CONTRADICTION for debugging
                        continue
                    possible_contradiction_tlinks[added_tlink]['allowed_relations'] = allowed_relations
                    possible_contradiction_tlinks[added_tlink]['allowed_relations_counter'] = allowed_relations_counter
                contradiction_pairs[index_pair].add(added_tlink)
                possible_contradiction_tlinks[added_tlink]['counter'] = possible_contradiction_tlinks[added_tlink]['counter'] + 1 if 'counter' in possible_contradiction_tlinks[added_tlink] else 1
                if 'contradiction_pairs' in possible_contradiction_tlinks[added_tlink]:
                    possible_contradiction_tlinks[added_tlink]['contradiction_pairs'].append(index_pair)
                else:
                    possible_contradiction_tlinks[added_tlink]['contradiction_pairs'] = [index_pair]
        if set_changes:
            self.possible_contradiction_tlinks = possible_contradiction_tlinks
            self.contradiction_pairs = contradiction_pairs
        return possible_contradiction_tlinks, contradiction_pairs

    def _set_initialize_matrix(self):
        tlinks_matrices = list()
        num_entities = len(self.entities)
        relations_matrix = self._initialize_matrix(num_entities)
        
        # Populate the matrix with known tlinks from the document
        for tlink in self.all_tlinks.values():
            source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
            target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
            
            if source in self.entity_to_idx and target in self.entity_to_idx:
                source_idx = self.entity_to_idx[source]
                target_idx = self.entity_to_idx[target]
                if isinstance(tlink.relation, Relations):
                    relation_enum = tlink.relation
                else:
                    relation_str = str(tlink.relation)
                    relation_enum = temporal_relations.get_relation(relation_str, self.start_point)
                
                # Update the existing relations with a bitwise AND
                current_relation = Relations(relations_matrix[source_idx, target_idx])
                new_relation = current_relation & relation_enum
                self._set_relation(relations_matrix, source_idx, target_idx, new_relation)
        

        tlinks_matrices.append(relations_matrix)
        return tlinks_matrices

    def _set_initialize_traces(self):
        traces = defaultdict(list)
        for i in range(len(self.entities)):
            for j in range(len(self.entities)):
                relations_i_j = Relations(self.tlinks_matrices[0][i, j])
                traces[(i, j)].append(Trace(change_nature="initial", relation=relations_i_j, confidence=1, explanation="initial"))
        return traces
        
    def _create_start_point_lookup_table(self):
        """
        Creates the 7x7 lookup table by first defining the logic in a readable
        dictionary and then "compiling" it into the integer table.
        """

        transitive_rules = defaultdict(lambda: Relations.UNKNOWN_START_POINT)
        b, a, s = temporal_relations.all_relations(start_point=True)

        for rel in temporal_relations.all_relations(start_point=True):
            transitive_rules[(rel, rel)] = rel
            transitive_rules[(rel, s)] = rel
            transitive_rules[(s, rel)] = rel
        
        # transitive_rules[(b, a)] = b | a | s

    
        copy_rules = transitive_rules.copy()
        for (r1, r2), r3s in copy_rules.items():
            r1_inv = temporal_relations.get_inverse_relation(r1)
            r2_inv = temporal_relations.get_inverse_relation(r2)
            if (r2_inv, r1_inv) not in transitive_rules:
                inverse_r3s = temporal_relations.get_inverse_relation(r3s)
                transitive_rules[(r2_inv, r1_inv)] = inverse_r3s

        # --- Part 2: "Compile" the rules into the fast 32x32 integer table ---
        num_bitmaps = Relations.UNKNOWN_START_POINT.value + 1
        T_7 = np.zeros((num_bitmaps, num_bitmaps), dtype=np.int8)

        for i in range(num_bitmaps):
            for j in range(num_bitmaps):
                bitmap1 = Relations(i)
                bitmap2 = Relations(j)
                
                # Start with an empty set of relations (CONTRADICTION = 0)
                result_flag = Relations.CONTRADICTION
                
                # OR the results for every possible combination of single relations
                for r1 in temporal_relations.all_relations(start_point=True):
                    if r1 in bitmap1:
                        for r2 in temporal_relations.all_relations(start_point=True):
                            if r2 in bitmap2:
                                result_flag |= transitive_rules[(r1, r2)]
                
                T_7[i, j] = result_flag.value
                
        return T_7

    def _create_lookup_table(self):
        """
        Creates the 32x32 lookup table by first defining the logic in a readable
        dictionary and then "compiling" it into the integer table.
        """

        transitive_rules = defaultdict(lambda: Relations.UNKNOWN)
        b, a, i, ii, s = temporal_relations.all_relations()

        for rel in temporal_relations.all_relations():
            transitive_rules[(rel, rel)] = rel
            transitive_rules[(rel, s)] = rel
            transitive_rules[(s, rel)] = rel
        
        transitive_rules[(b, i)] = b | i 
        transitive_rules[(b, ii)] = b | ii
        transitive_rules[(a, i)] = a | i
        transitive_rules[(a, ii)] = a | ii

    
        copy_rules = transitive_rules.copy()
        for (r1, r2), r3s in copy_rules.items():
            r1_inv = temporal_relations.get_inverse_relation(r1)
            r2_inv = temporal_relations.get_inverse_relation(r2)
            if (r2_inv, r1_inv) not in transitive_rules:
                inverse_r3s = temporal_relations.get_inverse_relation(r3s)
                transitive_rules[(r2_inv, r1_inv)] = inverse_r3s

        # --- Part 2: "Compile" the rules into the fast 32x32 integer table ---
        num_bitmaps = Relations.UNKNOWN.value + 1
        T_32 = np.zeros((num_bitmaps, num_bitmaps), dtype=np.int8)

        for i in range(num_bitmaps):
            for j in range(num_bitmaps):
                bitmap1 = Relations(i)
                bitmap2 = Relations(j)
                
                # Start with an empty set of relations (CONTRADICTION = 0)
                result_flag = Relations.CONTRADICTION
                
                # OR the results for every possible combination of single relations
                for r1 in Relations:
                    if r1 in bitmap1:
                        for r2 in Relations:
                            if r2 in bitmap2:
                                result_flag |= transitive_rules[(r1, r2)]
                
                T_32[i, j] = result_flag.value
                
        return T_32

    def _update_all_tlinks(self, matrix=None):
        self.unlabeled_pairs = self._reset_unlabeled_pairs()
        current_matrix = self.tlinks_matrices[-1] if matrix is None else matrix
        for i in range(current_matrix.shape[0]):
            for j in range(current_matrix.shape[1]):
                current_relation = Relations(current_matrix[i, j])
                # A pair counts as labeled if it has a direct prediction in either
                # direction (added_tlinks only stores the asked direction, but the
                # reverse direction was implicitly answered too) OR an inferred
                # single relation in the matrix via closure.
                if (i, j) in self.added_tlinks or (j, i) in self.added_tlinks or ((current_relation != Relations.CONTRADICTION) and (current_relation.is_single_relation())):
                    if ((i, j) in self.added_tlinks or (j, i) in self.added_tlinks) and self.get_confidence(i, j) < self.confidence_threshold:
                        print(f"Confidence score for ({self.idx_to_entity[i]} - ({i}), {self.idx_to_entity[j]} - ({j})) is {self.get_confidence(i,j)}")
                    self.all_tlinks[(i, j)] = TLink(self.idx_to_entity[i], self.idx_to_entity[j], current_relation, calibrated_confidence_score=self.get_confidence(i,j))
                    if (i, j) in self.unlabeled_pairs:
                        self.unlabeled_pairs.remove((i, j))

    def _is_added_UNKNOWN(self, i, j):
        for trace in self.traces[(i, j)]:
            if (trace.change_nature == "added" or trace.change_nature == "set") and trace.relation == Relations.UNKNOWN:
                return True
        return False

    def _set_all_tlinks(self):
        all_tlinks = dict()
        counter = 0 # for debugging
        for entity in self.entities:
            for other_entity in self.entities:
                if entity != other_entity:
                    found = False
                    for tlink in self.initial_tlinks.values():
                        source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
                        target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
                        if source == entity and target == other_entity:
                            all_tlinks[(self.entity_to_idx[entity], self.entity_to_idx[other_entity])] = tlink
                            found = True
                            counter += 1 # for debugging
                            break
                    if not found:
                        all_tlinks[(self.entity_to_idx[entity], self.entity_to_idx[other_entity])] = TLink(entity, other_entity, self.unknown_relation)
        print(f"Number of tlinks: {counter}") # for debugging
        return all_tlinks

    def _add_matrix(self, matrix: np.ndarray):
        if not np.array_equal(matrix, self.tlinks_matrices[-1]):
            self.tlinks_matrices.append(matrix)
    
    def _initialize_matrix(self,n):
        M_relations = np.full((n, n), self.unknown_relation.value, dtype=np.int8)
        for i in range(n):
            M_relations[i, i] = Relations.SIMULTANEOUS.value
            self._update_confidence(i, i, 100)
        return M_relations

    def _set_relation(self,M_relations, i, j, relation: Relations):
        M_relations[i, j] = relation.value
        M_relations[j, i] = temporal_relations.get_inverse_relation(relation).value