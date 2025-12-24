from entities import Entity, TLink, EventInstance
from typing import Iterable, Literal
from temporal_relations import Relations, get_separate_relations
import numpy as np
import temporal_relations
import time
from collections import defaultdict, deque
from copy import deepcopy
import pickle
import time
import networkx as nx

class SolveRecord():
    def __init__(self):
        self.solve_contradictions_time = 0 # value: time
        self.number_of_iterations = 0 # value: int
        self.corrected_tlinks = list() # value: TLink
        self.average_time_per_iteration = 0 # value: float
        self.average_best_score = (0,0) # value: tuple(int, int)

    def __str__(self) -> str:
        return f"solve_contradictions_time: {self.solve_contradictions_time}\nnumber_of_iterations: {self.number_of_iterations}\naverage_time_per_iteration: {self.average_time_per_iteration}\naverage_best_score: {self.average_best_score}\ncorrected_tlinks: {self.corrected_tlinks}"

    def __repr__(self) -> str:
        return self.__str__()

class RunRecord():
    def __init__(self, batch_size: int = 50):
        self.batch_size = batch_size
        self.batch_tlinks_closure = dict() # key: batch_number, value: TlinkClosure
        self.batch_predicted_tlinks = dict() # key: batch_number, value: list[TLink]
        self.auto_solve_info = defaultdict(dict) #key1: batch_number, key2: auto_solve_counter, value:SolveRecord
        self.ilp_solve_info = defaultdict(dict)  # key1: batch_number, key2: ilp_counter, value: SolveRecord
        self.LLMs_corrected_tlinks = defaultdict(dict) #key1: batch_number, key2: calling_contradictions_counter, value: list[TLink]
        self.contradiction_counter = dict() # key: batch_number, value: int
        self.batch_time = dict() # key: batch_number, value: time
        self.number_of_contradictions = dict() # key: batch_number, value: int
        self.running_time = 0 # value: time

    def __str__(self) -> str:
        return f"batch_size: {self.batch_size}\nbatch_tlinks_closure: {self.batch_tlinks_closure}\nbatch_predicted_tlinks: {self.batch_predicted_tlinks}\nauto_solve_info: {self.auto_solve_info}\nilp_solve_info: {self.ilp_solve_info}\nLLMs_corrected_tlinks: {self.LLMs_corrected_tlinks}\ncontradiction_counter: {self.contradiction_counter}\nbatch_time: {self.batch_time}\nnumber_of_contradictions: {self.number_of_contradictions}\nrunning_time: {self.running_time}"

    def __repr__(self) -> str:
        return self.__str__()

    def save_run_record(self, doc_name: str, path: str):
        with open(f"{path}_{doc_name}.pkl", "wb") as f:
            pickle.dump(self, f)
    @staticmethod
    def load_run_record(doc_name: str, batch_size: int = 50, path: str = None):
        try:
            with open(f"{path}_{doc_name}.pkl", "rb") as f:
                return pickle.load(f)
        except (FileNotFoundError, EOFError, pickle.UnpicklingError, KeyError):
            return RunRecord(batch_size=batch_size)

    def get_batch_predicted_tlinks(self, batch_number: int):
        return self.batch_predicted_tlinks.get(batch_number, None)

    def get_LLMs_corrected_tlinks(self, batch_number: int, calling_contradictions_counter: int):
        return self.LLMs_corrected_tlinks[batch_number].get(calling_contradictions_counter, None)

    def add_batch_tlinks_closure(self, batch_number: int, tlinks_closure: 'TlinkClosure'):
        self.batch_tlinks_closure[batch_number] = tlinks_closure

    def add_batch_predicted_tlinks(self, batch_number: int, predicted_tlinks: list[TLink]):
        self.batch_predicted_tlinks[batch_number] = predicted_tlinks

    def add_auto_solve_info(self, batch_number: int, auto_solve_counter: int, auto_solve_info: SolveRecord):
        self.auto_solve_info[batch_number][auto_solve_counter] = auto_solve_info
    
    def add_ilp_solve_info(self, batch_number: int, ilp_counter: int, solve_record: SolveRecord):
        """Add ILP solver statistics for a batch."""
        self.ilp_solve_info[batch_number][ilp_counter] = solve_record

    def add_LLMs_corrected_tlinks(self, batch_number: int, calling_contradictions_counter: int, corrected_tlinks: list[TLink]):
        self.LLMs_corrected_tlinks[batch_number][calling_contradictions_counter] = corrected_tlinks

    def add_contradiction_counter(self, batch_number: int, contradiction_counter: int):
        self.contradiction_counter[batch_number] = contradiction_counter
        
    def add_batch_time(self, batch_number: int, batch_time: time):
        self.batch_time[batch_number] = batch_time

    def add_running_time(self, running_time: time):
        self.running_time = running_time
        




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
                 relation: Relations, chain: Chain = None, relations_union: Relations_union = None, related_pairs_depth: dict = None):
        self.change_nature = change_nature
        self.relation = relation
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
    def __init__(self, entities: Iterable[Entity]=set(), tlinks: Iterable[TLink]=set(), start_point: bool = False):
        if not entities and not tlinks:
            raise ValueError("Either entities or tlinks must be provided")
        if entities:
            self.entities = entities
        else:
            self.entities = set()
            for tlink in tlinks:
                self.entities.add(tlink.source)
                self.entities.add(tlink.target)
        self.entity_to_idx = {entity: i for i, entity in enumerate(sorted(self.entities))}
        self.idx_to_entity = {i: entity for entity, i in self.entity_to_idx.items()}
        self.initial_tlinks = {(self.entity_to_idx[self.leagal_entity(tlink.source)], self.entity_to_idx[self.leagal_entity(tlink.target)]): tlink for tlink in tlinks}
        self.all_tlinks = self._set_all_tlinks()
        self.added_tlinks = self.initial_tlinks.copy()
        self.unlabeled_pairs = self._reset_unlabeled_pairs()
        self.tlinks_matrices = self._set_initialize_matrix()
        self.traces = self._set_initialize_traces()
        self.contradiction = False
        self.lookup_table = self._create_lookup_table() if not start_point else self._create_start_point_lookup_table()
        self.possible_contradiction_tlinks = defaultdict(dict)
        self.cash_added_tlinks = defaultdict(list)
        
        # Initialize ILP solver as instance variable (lazy initialization approach)
        self.ilp_solver = None  # Will be created when first needed
        self.start_point = start_point

        self.calculate_closure()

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
            return {tlink for tlink in self.all_tlinks.values() if tlink.relation == Relations.UNKNOWN}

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
                            temp_traces[(i, j)].append(Trace(change_nature="fallback", relation=known_tlinks[(i, j)].relation, related_pairs_depth={(i, j): fallback_depth})) # need to think about this
                            temp_traces[(j, i)].append(Trace(change_nature="inverse", relation=temporal_relations.get_inverse_relation(known_tlinks[(i, j)].relation),related_pairs_depth={(i, j): fallback_depth})) # need to think about this
                            continue
                        relation, fallback_depth = self._find_last_relation(i, j, return_depth=True)
                        if fallback_depth == 0:
                            print(f"Warning: No fallback depth found for {self.idx_to_entity[i].format_str()} and {self.idx_to_entity[j].format_str()}")
                            continue
                        new_matrix[i, j] = relation
                        trace = Trace(change_nature="fallback", relation=Relations(relation), related_pairs_depth={(i, j): fallback_depth})
                        temp_traces[(i, j)].append(trace)
            if set_changes:
                self._add_matrix(new_matrix)
                self.traces = temp_traces
            return new_matrix, temp_traces



    def update_tlinks(self, tlinks: Iterable[TLink], mode: Literal["add", "contradiction_correction", "auto_contradiction_correction"],skip_contradiction=False):
        new_matrix = self._get_added_tlinks_matrix()
        updated_traces = self._get_added_tlinks_traces()
        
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
        
            if mode == "add":
                new_relation = current_relation & tlink.relation
                new_inverse_relation = current_inverse_relation & temporal_relations.get_inverse_relation(tlink.relation)
                relations_union = Relations_union(current_relation=current_relation, new_relation=tlink.relation, result_relation=new_relation)
                trace = Trace(change_nature="added", relation=new_relation, relations_union=relations_union)
                inverse_trace = Trace(change_nature="inverse", relation=new_inverse_relation, related_pairs_depth={(source_idx, target_idx): trace_depth})# if new_inverse_relation != Relations.CONTRADICTION.value else Relations.UNKNOWN)
                self.added_tlinks[(source_idx, target_idx)] = tlink
                # self.unlabeled_pairs.remove((source_idx, target_idx)) # TODO: think about this

            elif mode == "contradiction_correction" or mode == "auto_contradiction_correction":
                new_relation = tlink.relation
                new_inverse_relation = temporal_relations.get_inverse_relation(tlink.relation)
                trace = Trace(change_nature="set", relation=new_relation)
                inverse_trace = Trace(change_nature="inverse", relation=new_inverse_relation, related_pairs_depth={(source_idx, target_idx): trace_depth})# if new_inverse_relation != Relations.CONTRADICTION.value else Relations.UNKNOWN)
                self.added_tlinks[(source_idx, target_idx)] = tlink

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

        closed_matrix, updated_traces = self.calculate_closure(matrix=new_matrix, traces=updated_traces, skip_contradiction=True, set_changes=False)
        self._add_matrix(closed_matrix)
        self._update_contradictions(matrix=closed_matrix, traces=updated_traces)
        self._update_all_tlinks(matrix=closed_matrix)
        self.traces = updated_traces


    # def propagate_changes(self, matrix: np.ndarray, changed_i: int, changed_j: int, traces: dict):
    #     start_time = time.time()
    #     n = matrix.shape[0]
    #     propagated_matrix = matrix.copy()
    #     propagated_traces = traces.copy()
    #     agenda = deque([(changed_i, changed_j), (changed_j, changed_i)])

    #     while agenda:
    #         i, j = agenda.popleft()
    #         # The relation R(i, j) has just been updated.
    #         # This can affect two types of paths:
    #         # 1. (k) -> (i) -> (j) : This can refine the R(k, j) relation
    #         # 2. (i) -> (j) -> (k) : This can refine the R(i, k) relation
    #         R_ij = propagated_matrix[i, j]
    #         if R_ij == Relations.CONTRADICTION.value:
    #             continue
    #         for k in range(n):
    #             if k == j or k == i:
    #                 continue
    #             # M_relations[i, k] if M_relations[i, k] != Relations.CONTRADICTION.value else self._find_last_relation(i, k, traces=traces, return_depth=False)
    #             R_ki = propagated_matrix[k, i] if propagated_matrix[k, i] != Relations.CONTRADICTION.value else self._find_last_relation(k, i, traces=propagated_traces, return_depth=False)
    #             current_R_kj = propagated_matrix[k, j] if propagated_matrix[k, j] != Relations.CONTRADICTION.value else self._find_last_relation(k, j, traces=propagated_traces, return_depth=False)
    #             allowed_kj_relations = self.lookup_table[R_ki, R_ij]
    #             new_R_kj = current_R_kj & allowed_kj_relations
    #             if new_R_kj != current_R_kj:

    #                 chain = Chain(self.idx_to_entity[k], self.idx_to_entity[i], self.idx_to_entity[j], R_ki, R_ij, allowed_kj_relations)
    #                 k_i_depth = len(propagated_traces[(k, i)]) - 1
    #                 i_j_depth = len(propagated_traces[(i, j)]) - 1
    #                 related_pairs_depth = {(k, i): k_i_depth, (i, j): i_j_depth}
    #                 relations_union = Relations_union(current_relation=current_R_kj, new_relation=allowed_kj_relations, result_relation=new_R_kj)
    #                 trace = Trace(change_nature="closure", relation=Relations(new_R_kj), chain=chain, relations_union=relations_union, related_pairs_depth=related_pairs_depth)
    #                 propagated_traces[(k, j)].append(trace)

    #                 propagated_matrix[k, j] = new_R_kj
    #                 agenda.append((k, j))

    #             R_jk = propagated_matrix[j, k] if propagated_matrix[j, k] != Relations.CONTRADICTION.value else self._find_last_relation(j, k, traces=propagated_traces, return_depth=False)
    #             current_R_ik = propagated_matrix[i, k] if propagated_matrix[i, k] != Relations.CONTRADICTION.value else self._find_last_relation(i, k, traces=propagated_traces, return_depth=False)
    #             allowed_ik_relations = self.lookup_table[R_ij, R_jk]
    #             new_R_ik = current_R_ik & allowed_ik_relations
    #             if new_R_ik != current_R_ik:

    #                 chain = Chain(self.idx_to_entity[i], self.idx_to_entity[j], self.idx_to_entity[k], R_ij, R_jk, allowed_ik_relations)
    #                 i_j_depth = len(propagated_traces[(i, j)]) - 1
    #                 j_k_depth = len(propagated_traces[(j, k)]) - 1
    #                 related_pairs_depth = {(i, j): i_j_depth, (j, k): j_k_depth}
    #                 relations_union = Relations_union(current_relation=current_R_ik, new_relation=allowed_ik_relations, result_relation=new_R_ik)
    #                 trace = Trace(change_nature="closure", relation=Relations(new_R_ik), chain=chain, relations_union=relations_union, related_pairs_depth=related_pairs_depth)
    #                 propagated_traces[(i, k)].append(trace)

    #                 propagated_matrix[i, k] = new_R_ik
    #                 agenda.append((i, k))
        
    #     print(f"Propagated changes for {changed_i} and {changed_j} took {time.time() - start_time:.4f} seconds")
    #     return propagated_matrix, propagated_traces

            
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
            # M_new_relations = np.full((n, n), Relations.UNKNOWN.value, dtype=np.int8)
            
            # First, calculate the combined constraint from all paths
            for i in range(n):
                for j in range(n):
                    for k in range(n):
                        if k == j or k == i or M_relations[i, j] == Relations.CONTRADICTION.value:
                            continue 
                        relation_i_k = M_relations[i, k] if M_relations[i, k] != Relations.CONTRADICTION.value else self._find_last_relation(i, k, traces=traces, return_depth=False)
                        relation_k_j = M_relations[k, j] if M_relations[k, j] != Relations.CONTRADICTION.value else self._find_last_relation(k, j, traces=traces, return_depth=False)
        
                        allowed_relations = self.lookup_table[relation_i_k, relation_k_j] # was M_relations_prev[i, k], M_relations_prev[k, j]
                        if allowed_relations == Relations.CONTRADICTION.value:
                            print(f"Contradiction found in relation between: ({i}, {j})")
                        
                        new_relations = M_relations[i, j] & allowed_relations


                        if new_relations != M_relations[i, j]:
                            if M_relations[i, j] == Relations.UNKNOWN.value and (i, j) in self.added_tlinks.keys():
                                print("unknown relation changed")
                            chain = Chain(self.idx_to_entity[i], self.idx_to_entity[k], self.idx_to_entity[j], relation_i_k, relation_k_j, allowed_relations) # was M_relations_prev[i, k], M_relations_prev[k, j]
                            i_k_depth = len(traces[(i, k)]) - 1
                            k_j_depth = len(traces[(k, j)]) - 1
                            related_pairs_depth = {(i, k): i_k_depth, (k, j): k_j_depth}
                            relations_union = Relations_union(current_relation=M_relations[i, j], new_relation=allowed_relations, result_relation=new_relations)
                            trace = Trace(change_nature="closure", relation=Relations(new_relations), chain=chain, relations_union=relations_union, related_pairs_depth=related_pairs_depth)
                            traces[(i, j)].append(trace)
                            if new_relations == Relations.CONTRADICTION.value: # or new_inverse_relations == Relations.CONTRADICTION.value:
                                # print(f"Contradiction found in relation between: ({i}, {j})")
                                number_of_contradictions += 1
                                if not skip_contradiction:
                                    self.contradiction = True
                                    self._add_matrix(M_relations)
                                    print(f"Contradiction found in relation between: ({i}, {j})")
                                    return
                                # else:
                                #     self._skip_contradiction(self.idx_to_entity[i], self.idx_to_entity[j], M_relations)
                                #     break
                            M_relations[i, j] = new_relations
                            # M_relations[j, i] = new_inverse_relations
            
            iteration_time = time.time() - iteration_start_time
            print(f"Iteration {iteration+1} completed in {iteration_time:.4f} seconds")
            
            if np.array_equal(M_relations, M_relations_prev):
                total_time = time.time() - start_time
                print(f"\n--- Converged after {iteration+1} iterations in {total_time:.4f} seconds. ---")
                break
        
        if iteration == max_iter - 1:
            total_time = time.time() - start_time
            print(f"\n--- Reached max {max_iter} iterations without convergence in {total_time:.4f} seconds. ---")
        if set_changes:
            self.traces = traces
        print(f"Number of contradictions: {number_of_contradictions}") # for debugging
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
        # if cash_added_tlinks.get(added_cash_key) is not None:
        #     return self.cash_added_tlinks[added_cash_key]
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
                # print("Using cash added tlinks")
                continue
            # if cash_added_tlinks.get(to_add) is not None:
            #     added_tlinks.update(cash_added_tlinks[to_add])
            #     # print("Using cash added tlinks")
            #     used_cash = True
            #     continue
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
                tlink = TLink(entity_1, entity_2, trace.relation)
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
        # print(f"Time taken to find added tlinks: {end_time - start_time} seconds, used cash: {used_cash}")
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

    def get_allowed_relations(self, source_idx: int, target_idx: int):
        relations_to_return = Relations.UNKNOWN
        allowed_relations_counter = defaultdict(int)
        all_allowed_relations = Relations.CONTRADICTION # (OR of all possible single relations) in case of contradiction in the allowed relations I want to include all possible single relations
        allowed_relations = Relations.UNKNOWN # (AND of allowed relations of each k) 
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


    def get_next_batch(self, matrix: np.ndarray=None, batch_size: int=50):
        unlabeled_pairs = set(self.unlabeled_pairs.copy())
        if matrix is None:
            matrix = self.tlinks_matrices[-1]
        G = nx.DiGraph()
        num_nodes = len(self.entities)
        G.add_nodes_from(range(num_nodes))

        for i in range(num_nodes):
            for j in range(i+1, num_nodes):
                if matrix[i, j] != Relations.CONTRADICTION.value and matrix[i, j] != Relations.UNKNOWN.value:
                    G.add_edge(i, j)
        G_simulated = G.copy()
        batch = []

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
                
            batch.append(best_pair)
            

            i, j = best_pair
            G_simulated.add_edge(i, j)
            G_simulated.add_edge(j, i)

        entities_batch = [(self.idx_to_entity[i], self.idx_to_entity[j]) for i, j in batch]
        return entities_batch

        

    def _ensure_ilp_solver(self):
        """
        Ensure ILP solver is initialized. Creates it if not already present.
        
        This lazy initialization pattern saves memory when ILP is not used,
        but keeps the solver instance reusable across multiple solve calls.
        """
        if self.ilp_solver is None:
            from temporal_ilp import TemporalILP
            self.ilp_solver = TemporalILP(
                lookup_table=self.lookup_table, 
                entity_to_idx=self.entity_to_idx,
                idx_to_entity=self.idx_to_entity,
                start_point=self.start_point
            )
    
    def _convert_counter_to_distribution(self, allowed_relations_counter: dict) -> np.ndarray:
        """
        Convert allowed relations counter to probability distribution.
        
        This method transforms the counter dictionary from get_allowed_relations()
        Args:
            allowed_relations_counter: Dict mapping Relations to occurrence count
                                      (number of transitivity paths supporting each relation)
            
        Returns:
            np.ndarray of shape (6,) with probabilities for [BEFORE, AFTER, INCLUDES, 
            IS_INCLUDED, SIMULTANEOUS, UNKNOWN]. Order matches TemporalILP.relation_list.
        """
        # Import here to avoid circular dependency at module load time
        from temporal_ilp import TemporalILP
        
        # Get the canonical relation order from ILP class - this ensures the array
        # indices align perfectly with ILP's internal variable indexing
        relation_order = TemporalILP.get_relation_order()
        if self._only_unknown(allowed_relations_counter):
            distribution = np.zeros(6)
            distribution[5] = 1

        else:
            # Extract counts for each relation in the canonical order
            # If a relation isn't in the counter, it gets 0 (no transitivity support)
            counts = np.array([allowed_relations_counter.get(r, 0) for r in relation_order], 
                            dtype=float)
            
            # Normalize counts to create a probability distribution
            # This makes different pairs comparable even if they have different total support
            total = counts.sum()
            if total > 0:
                # Standard normalization: probability = count / sum(all counts)
                # Relations with more transitivity paths get higher probabilities
                distribution = counts / total
            else:
                # Edge case: all counts are zero (no transitivity information available)
                # Use uniform distribution so ILP relies purely on other constraints
                distribution = np.ones(6) / 6
        
        return distribution
    def _only_unknown(self, allowed_relations_counter: dict) -> bool:
        for relation, count in allowed_relations_counter.items():
            if relation != Relations.UNKNOWN and count > 0:
                return False
            if relation == Relations.UNKNOWN and count > 0:
                return True
        return False

    def get_contradiction_pairs(self, possibly_wrong_tlinks: dict = None):
        if possibly_wrong_tlinks is None:
            possibly_wrong_tlinks = self.possible_contradiction_tlinks
        contradiction_pairs = defaultdict(set)
        for tlink, data in possibly_wrong_tlinks.items():
            for pair in data['contradiction_pairs'] if 'contradiction_pairs' in data else []:
                contradiction_pairs[pair].add(tlink)
        return contradiction_pairs

    # def solve_contradiction_old(self):
    #     corrected_tlinks = []
    #     contradiction_pairs_possibly_wrong = self.get_contradiction_pairs()
    #     for pair, tlinks in contradiction_pairs_possibly_wrong.items():
    #         if len(tlinks) == 1:
    #             single_tlink = tlinks.pop()
    #             relations = self.possible_contradiction_tlinks[single_tlink]['allowed_relations'] if 'allowed_relations' in self.possible_contradiction_tlinks[single_tlink] else Relations.UNKNOWN
    #             if relations.is_single_relation():
    #                 corrected_tlinks.append(TLink(single_tlink.source, single_tlink.target, relations))
    #                 self.possible_contradiction_tlinks.pop(single_tlink)
    #                 print(f"Solved contradiction for {single_tlink.source.format_str()} and {single_tlink.target.format_str()} with relation {relations}") # for debugging
    #     return list(set(corrected_tlinks))

    def _get_options_to_correct(self, possibly_wrong_tlinks: dict, contradiction_pairs: dict):
        optional_to_correct = deque()
        # # contradiction_pairs = self.get_contradiction_pairs(possibly_wrong_tlinks)
        # for pair, tlinks in contradiction_pairs.items():
        #     if len(tlinks) == 1:
        #         tlink = tlinks.pop()
        #         if tlink not in possibly_wrong_tlinks:
        #             continue
        #         relations = possibly_wrong_tlinks[tlink]['allowed_relations'] if 'allowed_relations' in possibly_wrong_tlinks[tlink] else Relations.UNKNOWN
        #         to_add = ((self.entity_to_idx[tlink.source], self.entity_to_idx[tlink.target]), relations)
        #         if to_add not in optional_to_correct:
        #             optional_to_correct.append(to_add)
        #         # possibly_wrong_tlinks.pop(tlink)
        sorted_possibly_wrong_tlinks = sorted(possibly_wrong_tlinks.items(), key=lambda x: x[1]['counter'], reverse=True)
        # sorted_possibly_wrong_tlinks = [item for item in sorted_possibly_wrong_tlinks if (item[0].source, item[0].target, item[1]['allowed_relations']) not in optional_to_correct]
        optional_to_correct.extend(((self.entity_to_idx[item[0].source], self.entity_to_idx[item[0].target]), item[1]['allowed_relations']) for item in sorted_possibly_wrong_tlinks)
        return optional_to_correct
    
    def _calculate_vagueness(self, relation_bitmask):
        """
        Helper function to calculate the "vagueness" of a relation.
                
        A more precise relation (like 'BEFORE', 1 bit) is less vague
        than an imprecise one ('BEFORE | MEETS | OVERLAPS', 3 bits).
        We simply count the number of set bits.
        """
        # This is a fast way to count set bits in an integer
        count = 0
        n = int(relation_bitmask)
        while n > 0:
            n &= (n - 1)
            count += 1
        return count
    def solve_contradictions_greedy_enhanced(self):
        """
        Enhanced greedy search to resolve contradictions.
        
        This version includes three major improvements:
        1.  INCREMENTAL PROPAGATION: Uses 'propagate_change' instead of 'calculate_closure' for a massive speedup.
        2.  BETTER SCORING: Uses a 3-part score to break ties by preferring less "vague" (more precise) results.
        """
        #--- Initial setup ---
        solve_record = SolveRecord()
        start_time = time.time()
        #  = self._get_added_tlinks_traces()
        final_matrix, final_traces = self.calculate_closure(matrix=self._get_added_tlinks_matrix(), traces=self._get_added_tlinks_traces(), skip_contradiction=True, set_changes=False)
        final_possibly_wrong_tlinks = self.possible_contradiction_tlinks
        final_contradiction_pairs = self.contradiction_pairs

        corrected_tlinks = dict()
        seen_pairs_to_correct = defaultdict(list)
        options_to_correct = self._get_options_to_correct(final_possibly_wrong_tlinks, final_contradiction_pairs)

        #--- Main loop ---
        while options_to_correct:
            indeces, relations = options_to_correct.popleft()
            source_idx, target_idx = indeces

            if (source_idx, target_idx) in corrected_tlinks:
                continue
            separate_relations = temporal_relations.get_separate_relations(relations)
            best_relation = None
            best_score = (-1,-1, float('-inf'))
            best_resulting_matrix = None
            best_new_possibly_wrong_tlinks = None
            best_new_contradiction_pairs = None
            best_new_traces = None

            #--- Inner loop ---
            for relation in separate_relations:
                if relation in seen_pairs_to_correct[indeces]:
                    continue
                seen_pairs_to_correct[indeces].append(relation)
                inverse_relation = temporal_relations.get_inverse_relation(relation)
                temp_matrix = final_matrix.copy()
                temp_traces = deepcopy(final_traces)
                temp_matrix[source_idx, target_idx] = relation.value
                temp_matrix[target_idx, source_idx] = inverse_relation.value

                temp_matrix, temp_traces = self.propagate_changes(temp_matrix, source_idx, target_idx, temp_traces)
                temp_possibly_wrong_tlinks, temp_contradiction_pairs = self._update_contradictions(matrix=temp_matrix, set_changes=False, traces=temp_traces)
                contradictions_reduced = len(final_contradiction_pairs) - len(temp_contradiction_pairs)
                links_reduced = len(final_possibly_wrong_tlinks) - len(temp_possibly_wrong_tlinks)
                
                # NEW: Add vagueness as a tie-breaker
                # This score is expensive to calculate, but much cheaper than O(n^3)
                total_vagueness = 0
                for r in temp_matrix.flat:
                    total_vagueness += self._calculate_vagueness(r)
                    
                # We use -total_vagueness so a smaller vagueness results in a higher score.
                score = (contradictions_reduced, links_reduced, -total_vagueness)

                if score > best_score:
                    best_relation = relation
                    best_score = score
                    best_resulting_matrix = temp_matrix
                    best_new_possibly_wrong_tlinks = temp_possibly_wrong_tlinks
                    best_new_contradiction_pairs = temp_contradiction_pairs
                    best_new_traces = temp_traces

            if best_relation is not None and (best_score[0] > 0 or best_score[1] > 0):
                print(f"Best score: {best_score}")

                corrected_tlinks[(source_idx, target_idx)] = TLink(self.idx_to_entity[source_idx], self.idx_to_entity[target_idx], best_relation)
                final_matrix = best_resulting_matrix
                final_traces = best_new_traces
                final_possibly_wrong_tlinks = best_new_possibly_wrong_tlinks
                final_contradiction_pairs = best_new_contradiction_pairs
                options_to_correct = self._get_options_to_correct(final_possibly_wrong_tlinks, final_contradiction_pairs)
        
        print(f"Greedy search solved {len(corrected_tlinks)} contradictions in {time.time() - start_time} seconds")
        return solve_record, list(corrected_tlinks.values())
        



    def solve_contradictions_greedy(self):
        solve_record = SolveRecord()
        final_contradiction_pairs = self.contradiction_pairs
        final_possibly_wrong_tlinks = self.possible_contradiction_tlinks
        final_matrix = self._get_added_tlinks_matrix()
        final_traces = self._get_added_tlinks_traces()
        # final_matrix, final_traces = self.reset_contradiction(mode="after", matrix=self.tlinks_matrices[-1], set_changes=False)
        # final_cash_added_tlinks = deepcopy(self.cash_added_tlinks) #TODO: think about this
        final_cash_added_tlinks = defaultdict(list)
        corrected_tlinks = dict()
        options_to_correct = self._get_options_to_correct(final_possibly_wrong_tlinks, final_contradiction_pairs)
        # final_traces = self.traces
        seen_pairs_to_correct = defaultdict(list)
        start_time = time.time()
        number_of_iterations = 0
        average_time_per_iteration = 0
        average_best_score = (0,0)
        while options_to_correct:
            iteration_start_time = time.time()
            number_of_iterations += 1
            indeces, relations = options_to_correct.popleft()
            source_idx, target_idx = indeces
            separate_relations = temporal_relations.get_separate_relations(relations)
            best_relation = None
            best_score = (0,0)

            new_possibly_wrong_tlinks = deepcopy(final_possibly_wrong_tlinks)
            # new_matrix = final_matrix.copy()
            # new_traces = deepcopy(final_traces)
            new_cash_added_tlinks = deepcopy(final_cash_added_tlinks)

            for relation in separate_relations:
                if relation in seen_pairs_to_correct[indeces]:
                    continue
                seen_pairs_to_correct[indeces].append(relation)
                inverse_relation = temporal_relations.get_inverse_relation(relation)
                temp_traces = deepcopy(final_traces)
                temp_matrix = final_matrix.copy()
                temp_cash_added_tlinks = deepcopy(final_cash_added_tlinks)

                temp_matrix[source_idx, target_idx] = relation.value
                temp_matrix[target_idx, source_idx] = inverse_relation.value

                trace_depth = len(temp_traces[(source_idx, target_idx)])
                temp_traces[(source_idx, target_idx)].append(Trace(change_nature="set", relation=relation))
                temp_traces[(target_idx, source_idx)].append(Trace(change_nature="inverse", relation=inverse_relation, related_pairs_depth={(source_idx, target_idx): trace_depth}))
                temp_cash_added_tlinks = self._remove_from_cash_added_tlinks(temp_cash_added_tlinks, source_idx, target_idx)
                temp_cash_added_tlinks = self._remove_from_cash_added_tlinks(temp_cash_added_tlinks, target_idx, source_idx)

                temp_matrix, temp_traces = self.calculate_closure(skip_contradiction=True, matrix=temp_matrix, traces=temp_traces, set_changes=False)
                temp_possibly_wrong_tlinks, temp_contradiction_pairs = self._update_contradictions(matrix=temp_matrix, set_changes=False, traces=temp_traces, cash_added_tlinks=temp_cash_added_tlinks)
                #FOR DEBUGGING
                #===========================================================================================================
                pairs_counter_dict = defaultdict(list)
                for tlink in temp_possibly_wrong_tlinks.keys():
                    pairs_counter_dict[(tlink.source, tlink.target)].append(tlink)
                for pair, tlinks in pairs_counter_dict.items():
                    if len(tlinks) > 1:
                        print(f"Pair: {pair}, have more than 1 tlink: {tlinks} in temp_possibly_wrong_tlinks")
                        temp_possibly_wrong_tlinks, temp_contradiction_pairs = self._update_contradictions(matrix=temp_matrix, set_changes=False, traces=temp_traces, cash_added_tlinks=temp_cash_added_tlinks)


                #===========================================================================================================
                # temp_matrix = self.reset_contradiction(mode="after", matrix=temp_matrix, set_changes=False)
                # temp_contradiction_pairs = self.get_contradiction_pairs(temp_possibly_wrong_tlinks)
                score = ((len(final_contradiction_pairs) - len(temp_contradiction_pairs)) , (len(final_possibly_wrong_tlinks) - len(temp_possibly_wrong_tlinks)))
                if set(temp_contradiction_pairs.keys()).issubset(set(final_contradiction_pairs.keys())) and set([(tlink.source, tlink.target) for tlink in temp_possibly_wrong_tlinks.keys()]).issubset(set([(tlink.source, tlink.target) for tlink in final_possibly_wrong_tlinks.keys()])):
                    if score[0] < 0 or score[1] < 0:
                        print(f"Score is negative: {score}" )
                if score > best_score: # FOR TEST: all of this if block was inside the issubset if block #TODO: think about it.
                    best_relation = relation
                    best_score = score
                    new_possibly_wrong_tlinks = temp_possibly_wrong_tlinks
                    # new_matrix = temp_matrix
                    # new_traces = temp_traces
                    new_cash_added_tlinks = temp_cash_added_tlinks
            if best_relation is not None and best_score > (0,0):
                if (source_idx, target_idx) in corrected_tlinks:
                    print(f"Warning: {self.idx_to_entity[source_idx].format_str()} and {self.idx_to_entity[target_idx].format_str()} already has a corrected tlink")
                corrected_tlinks[(source_idx, target_idx)] = TLink(self.idx_to_entity[source_idx], self.idx_to_entity[target_idx], best_relation)
                final_possibly_wrong_tlinks = new_possibly_wrong_tlinks
                final_contradiction_pairs = self.get_contradiction_pairs(final_possibly_wrong_tlinks)
                options_to_correct = self._get_options_to_correct(final_possibly_wrong_tlinks, final_contradiction_pairs)
                
                # final_matrix, final_traces = self.reset_contradiction(mode="after", matrix=new_matrix, traces=new_traces, set_changes=False, known_tlinks=corrected_tlinks)
                final_cash_added_tlinks = new_cash_added_tlinks
                final_matrix[source_idx, target_idx] = best_relation.value
                final_matrix[target_idx, source_idx] = temporal_relations.get_inverse_relation(best_relation).value
                trace_depth = len(final_traces[(source_idx, target_idx)])
                final_traces[(source_idx, target_idx)].append(Trace(change_nature="set", relation=best_relation))
                final_traces[(target_idx, source_idx)].append(Trace(change_nature="inverse", relation=temporal_relations.get_inverse_relation(best_relation), related_pairs_depth={(source_idx, target_idx): trace_depth}))
                # final_cash_added_tlinks = self._remove_from_cash_added_tlinks(final_cash_added_tlinks, source_idx, target_idx)
                # final_cash_added_tlinks = self._remove_from_cash_added_tlinks(final_cash_added_tlinks, target_idx, source_idx)
                average_best_score = best_score[0] + average_best_score[0], best_score[1] + average_best_score[1]
            average_time_per_iteration += (time.time() - iteration_start_time)

        solve_record.solve_contradictions_time = time.time() - start_time
        solve_record.number_of_iterations = number_of_iterations
        solve_record.average_time_per_iteration = average_time_per_iteration / number_of_iterations
        solve_record.average_best_score = (average_best_score[0] / number_of_iterations, average_best_score[1] / number_of_iterations)
        solve_record.corrected_tlinks = list(corrected_tlinks.values())
        return solve_record, list(corrected_tlinks.values())
    



    def solve_contradictions_ilp(self, solver='HiGHS', time_limit=300, verbose=False):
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
            Tuple of (SolveRecord, List[TLink]) containing:
            - SolveRecord: Statistics about the solving process
            - List[TLink]: Corrected relations for problematic pairs
        """
        solve_record = SolveRecord()
        start_time = time.time()
        
        # Step 1: Prepare probability distributions for all problematic pairs
        possible_contradiction_tlinks_dict = {
            (self.entity_to_idx[tlink.source], self.entity_to_idx[tlink.target]): tlink for tlink in self.possible_contradiction_tlinks.keys()
        }

        self._ensure_ilp_solver()
        
        # Step 3: Set up the optimization problem with current state
        try:
            # current_matrix = self.tlinks_matrices[-1].copy()
            added_tlinks_matrix = self._get_added_tlinks_matrix()
            self.ilp_solver.set_problem(added_tlinks_matrix, possible_contradiction_tlinks_dict) # was pairs_distributions
            
            # Step 4: Solve the ILP problem
            success = self.ilp_solver.solve(solver_name=solver, time_limit=time_limit, verbose=verbose)
            
            if not success:
                print("[ILP] Failed to find optimal solution")
                solve_record.solve_contradictions_time = time.time() - start_time
                return solve_record, []
            
            # Step 5: Extract corrected TLinks
            corrected_tlinks = self.ilp_solver.get_corrected_tlinks()
            
            changed_pairs = dict()
            for tlink in corrected_tlinks:
                pair = (self.entity_to_idx[tlink.source], self.entity_to_idx[tlink.target])
                relation = tlink.relation
                if possible_contradiction_tlinks_dict[pair].relation != relation:
                    changed_pairs[pair] = relation
            
            print(f"Number of changed pairs: {len(changed_pairs)} / {len(possible_contradiction_tlinks_dict)}")
            # Step 6: Build comprehensive solve record
            stats = self.ilp_solver.get_stats()
            solve_record.solve_contradictions_time = time.time() - start_time
            solve_record.number_of_iterations = 1  # ILP is single-shot optimization
            solve_record.corrected_tlinks = corrected_tlinks
            solve_record.average_time_per_iteration = stats['solve_time']
            return solve_record, corrected_tlinks
            
        except Exception as e:
            print(f"[ILP] Error during solving: {e}")
            import traceback
            traceback.print_exc()
            solve_record.solve_contradictions_time = time.time() - start_time
            return solve_record, []
    
    def solve_contradictions(self, method:Literal["ilp", "greedy", "greedy_enhanced"] = "ilp", **kwargs):
        """
        Solve contradictions using specified method.
        
        Provides a unified interface for contradiction resolution with automatic
        fallback support.
        
        Args:
            method: Solver strategy:
                    - 'ilp': Use ILP optimization (best for global consistency)
                    - 'greedy': Use greedy iterative solver (faster, local optimization)
                    - 'auto': Try ILP first, fall back to greedy if it fails
            **kwargs: Arguments passed to the selected solver
            
        Returns:
            Tuple of (SolveRecord, List[TLink])
        """
        if method == 'ilp':
            return self.solve_contradictions_ilp(**kwargs)
        elif method == 'greedy':
            return self.solve_contradictions_greedy()
        elif method == 'greedy_enhanced':
            return self.solve_contradictions_greedy_enhanced()
        else:
            raise ValueError(f"Unknown method '{method}'. Use 'greedy', 'greedy_enhanced' or 'ilp'")
        





    def lock_relations(self):
        for tlink in self.all_tlinks.values():
            if tlink.relation.is_single_relation():
                source = tlink.source.event if isinstance(tlink.source, EventInstance) else tlink.source
                target = tlink.target.event if isinstance(tlink.target, EventInstance) else tlink.target
                self.traces[(self.entity_to_idx[source], self.entity_to_idx[target])].append(Trace(change_nature="locked", relation=tlink.relation))

    #============== helper functions ==============
    def _remove_from_cash_added_tlinks(self, cash_added_tlinks, source_idx, target_idx):
        copy_cash_added_tlinks = deepcopy(cash_added_tlinks)
        for key, tlinks in copy_cash_added_tlinks.items():
            for tlink in tlinks:
                if self.entity_to_idx[tlink.source] == source_idx and self.entity_to_idx[tlink.target] == target_idx:
                    # print(f"Removing {tlink.source.format_str()} and {tlink.target.format_str()} from cash_added_tlinks") # for debugging
                    cash_added_tlinks.pop(key)
                    break
        return cash_added_tlinks
                    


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
            return Relations.UNKNOWN.value, depth
        else:
            return Relations.UNKNOWN.value

    def _update_contradictions(self, matrix: np.ndarray, set_changes = True, traces = None, cash_added_tlinks = None):
        # print(f"Updating contradictions") # for debugging
        if traces is None:
            traces = self.traces
        contradiction_pairs = defaultdict(set)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if matrix[i, j] == Relations.CONTRADICTION.value:
                    contradiction_pairs[i, j] = set()
                    # contradiction_pairs[i, j] = (self.idx_to_entity[i], self.idx_to_entity[j])
        if len(contradiction_pairs) > 0 and set_changes:
                self.contradiction = True
        print(f"Number of contradictions: {len(contradiction_pairs)}") # for debugging
        possible_contradiction_tlinks = defaultdict(dict)
        for index_pair in contradiction_pairs:
            pair = (self.idx_to_entity[index_pair[0]], self.idx_to_entity[index_pair[1]])
            added_contradiction_tlinks = self.find_added_tlinks(pair[0], pair[1], traces=traces, cash_added_tlinks=cash_added_tlinks)
            # contradiction_pairs[index_pair].update(added_contradiction_tlinks)
            # self.traces[(index_pair[0], index_pair[1])].append(Trace(change_nature="contradiction", relation=Relations.CONTRADICTION))
            same_relations_counter = 0
            for c, added_tlink in enumerate(added_contradiction_tlinks):
                if added_tlink not in possible_contradiction_tlinks:
                    allowed_relations, allowed_relations_counter = self.get_allowed_relations(self.entity_to_idx[added_tlink.source], self.entity_to_idx[added_tlink.target])
                    if allowed_relations == added_tlink.relation:
                        if same_relations_counter == len(added_contradiction_tlinks) - 1:
                            print(f"all allowed relations are the same as the added relation for {added_tlink.source.format_str()} and {added_tlink.target.format_str()}") # for debugging
                        # print(f"Allowed relations is the same as the added relation for {added_tlink.source.format_str()} and {added_tlink.target.format_str()}") # for debugging
                        same_relations_counter += 1
                        # allowed_relations = Relations.UNKNOWN
                        # else:
                        #     continue
                    # if added_tlink.relation in temporal_relations.get_separate_relations(allowed_relations) and allowed_relations != Relations.UNKNOWN:
                    #     allowed_relations = allowed_relations ^ added_tlink.relation # remove the added relation from the allowed relations
                    if allowed_relations == Relations.CONTRADICTION: # added Relations.CONTRADICTION for debugging
                        continue
                    # print(f"Allowed relations: {allowed_relations} for {added_tlink.source.format_str()} and {added_tlink.target.format_str()}") # for debugging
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
        # reset_matrix = self.reset_contradiction(mode="after", matrix=matrix, set_changes=set_changes)
        return possible_contradiction_tlinks, contradiction_pairs

    # def _skip_contradiction(self, source: Entity, target: Entity, matrix: np.ndarray):
    #     added_contradiction_tlinks = self.find_added_tlinks(source, target)
    #     source_idx = self.entity_to_idx[source]
    #     target_idx = self.entity_to_idx[target]
    #     matrix[source_idx, target_idx] = Relations.CONTRADICTION.value
    #     self.all_tlinks[(source_idx, target_idx)] = TLink(source, target, Relations.CONTRADICTION)
    #     self.traces[(source_idx, target_idx)].append(Trace(change_nature="contradiction", relation=Relations.CONTRADICTION))
    #     for added_tlink in added_contradiction_tlinks:
    #         # added_source = added_tlink.source.event if isinstance(added_tlink.source, EventInstance) else added_tlink.source
    #         # added_target = added_tlink.target.event if isinstance(added_tlink.target, EventInstance) else added_tlink.target
    #         # source_idx = self.entity_to_idx[added_source]
    #         # target_idx = self.entity_to_idx[added_target]
    #         # if added_tlink not in self.contradiction_tlinks:
    #         #     matrix[source_idx, target_idx] = Relations.CONTRADICTION.value
    #         #     self.all_tlinks[(source_idx, target_idx)] = TLink(added_source, added_target, Relations.CONTRADICTION)
    #         #     self.traces[(source_idx, target_idx)].append(Trace(change_nature="contradiction", relation=Relations.CONTRADICTION))
    #         self.contradiction_tlinks[added_tlink] += 1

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
                    relation_enum = temporal_relations.get_relation(relation_str)
                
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
                traces[(i, j)].append(Trace(change_nature="initial", relation=relations_i_j))
        return traces
        
    def _create_start_point_lookup_table(self):
        """
        Creates the 32x32 lookup table by first defining the logic in a readable
        dictionary and then "compiling" it into the integer table.
        """

        transitive_rules = defaultdict(lambda: Relations.UNKNOWN)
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
        num_bitmaps = Relations.UNKNOWN.value + 1
        T_32 = np.zeros((num_bitmaps, num_bitmaps), dtype=np.int8)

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
                
                T_32[i, j] = result_flag.value
                
        return T_32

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
                if (i, j) in self.added_tlinks or ((current_relation != Relations.CONTRADICTION) and (current_relation.is_single_relation())):
                # if ((current_relation != Relations.CONTRADICTION) and (current_relation.is_single_relation())):
                    self.all_tlinks[(i, j)] = TLink(self.idx_to_entity[i], self.idx_to_entity[j], current_relation)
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
                        all_tlinks[(self.entity_to_idx[entity], self.entity_to_idx[other_entity])] = TLink(entity, other_entity, Relations.UNKNOWN)
        print(f"Number of tlinks: {counter}") # for debugging
        return all_tlinks

    def _add_matrix(self, matrix: np.ndarray):
        if not np.array_equal(matrix, self.tlinks_matrices[-1]):
            self.tlinks_matrices.append(matrix)
    
    def _initialize_matrix(self,n):
        M_relations = np.full((n, n), Relations.UNKNOWN.value, dtype=np.int8)
        for i in range(n):
            M_relations[i, i] = Relations.SIMULTANEOUS.value
        return M_relations

    def _set_relation(self,M_relations, i, j, relation: Relations):
        M_relations[i, j] = relation.value
        M_relations[j, i] = temporal_relations.get_inverse_relation(relation).value