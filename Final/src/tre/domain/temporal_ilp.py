"""
Integer Linear Programming (ILP) Solver for Temporal Contradictions

This module implements an ILP-based approach to resolve contradictions in temporal
relations by finding a globally consistent assignment that maximizes agreement
with predicted probability distributions.
"""

import numpy as np
import pulp
import time
from typing import Dict, Tuple, List
from tre.domain.temporal_relations import Relations, get_inverse_relation, get_separate_relations
from tre.domain.entities import Entity, TLink
from collections import defaultdict


class TemporalILP:
    """
    Integer Linear Programming solver for temporal contradiction resolution.
    
    This class formulates the temporal consistency problem as an ILP optimization
    where the goal is to find a consistent assignment of temporal relations that
    maximizes agreement with predicted probability distributions while enforcing:
    - Uniqueness: Each problematic pair has exactly one relation
    - Symmetry: Inverse relations are consistent
    - Transitivity: Relations follow transitive closure rules
    - Fixed constraints: Non-problematic relations remain unchanged
    - UNKNOWN handling: UNKNOWN is treated as a valid 6th relation option that
      can be assigned when it's the only allowed relation for a pair
    """
    
    def __init__(self, 
                 lookup_table: np.ndarray,
                 entity_to_idx: Dict[Entity, int],
                 idx_to_entity: Dict[int, Entity],
                 start_point: bool = False):
        """
        Initialize the ILP solver.
        
        Args:
            lookup_table: Transitivity lookup table (32x32) from TlinkClosure
            entity_to_idx: Mapping from Entity to matrix index
            idx_to_entity: Mapping from matrix index to Entity
        """
        self.lookup_table = lookup_table
        self.entity_to_idx = entity_to_idx
        self.idx_to_entity = idx_to_entity
        
        # ILP model and variables
        self.model = None
        self.variables = dict()  # {(i, j): {relation: variable}}
        
        # Problem data
        self.current_matrix = None
        self.possible_contradiction_tlinks_dict = None # was pairs_distributions
        self.problematic_pairs = set()
        
        # Relation to index mapping for distributions
        # Order: BEFORE, AFTER, INCLUDES, IS_INCLUDED, SIMULTANEOUS
        self.relation_list = TemporalILP.get_relation_order(start_point)
        self.relation_to_idx = {rel: idx for idx, rel in enumerate(self.relation_list)}
        
        # Statistics
        self.constraints_counter = 0
        self.solve_time = 0
        self.status = None
        self.start_point = start_point
    
    @staticmethod
    def get_relation_order(start_point: bool = False):
        """
        Get the canonical order of relations used by the ILP solver.
        
        This static method allows other modules to access the relation ordering
        without creating an instance, ensuring consistency across the codebase.
        
        Returns:
            List of Relations in the order: [BEFORE, AFTER, INCLUDES, IS_INCLUDED, SIMULTANEOUS, UNKNOWN]
        """
        if start_point:
            return [
                Relations.BEFORE,
                Relations.AFTER,
                Relations.SIMULTANEOUS,
                # Relations.UNKNOWN
            ]
        else:
            return [
                Relations.BEFORE,
                Relations.AFTER,
                Relations.INCLUDES,
                Relations.IS_INCLUDED,
                Relations.SIMULTANEOUS,
                # Relations.UNKNOWN
            ]
            
    def set_problem(self,
                   current_matrix: np.ndarray,
                   possible_contradiction_tlinks_dict: Dict[Tuple[int, int], TLink],
                   confidence_weights: Dict[Tuple[int, int], float] = {}): # was pairs_distributions
        """
        Set up the ILP problem with current state and distributions.

        Args:
            current_matrix: Current relation matrix (n x n) with Relations flag values
            possible_contradiction_tlinks_dict: Dict mapping (source_idx, target_idx) to TLink
            confidence_weights: Optional dict mapping (source_idx, target_idx) to calibrated
                              confidence score. When empty, all pairs get uniform weight (0.5).
                              When provided, high-confidence predictions are harder to override.
        """
        self.current_matrix = current_matrix
        self.possible_contradiction_tlinks_dict = possible_contradiction_tlinks_dict
        self.confidence_weights = confidence_weights
        self.problematic_pairs = set(possible_contradiction_tlinks_dict.keys())
        
        # Initialize the ILP model
        self.model = pulp.LpProblem("TemporalConsistency", pulp.LpMaximize)
        self.variables = dict()
        self.constraints_counter = 0
        
        # Set up the optimization problem
        print("[ILP] Creating indicator variables...")
        self._create_indicator_variables()
        
        print("[ILP] Setting objective function...")
        self._set_objective_function()
        
        print("[ILP] Adding uniqueness constraints...")
        self._add_uniqueness_constraints()
        
        print("[ILP] Adding symmetry constraints...")
        self._add_symmetry_constraints()
        
        print("[ILP] Adding fixed relation constraints...")
        self._add_fixed_constraints()
        
        print("[ILP] Adding transitivity constraints...")
        self._add_transitivity_constraints_new()
        
        print(f"[ILP] Problem setup complete: {len(self.variables)} pairs, "
              f"{self.constraints_counter} constraints")
    
    def _create_indicator_variables(self):
        """
        Create binary indicator variables for each pair and relation.
        
        For each entity pair (i, j), creates binary variables I_{i,j}^r
        indicating whether the pair has relation r.
        """
        n = self.current_matrix.shape[0]
        
        # Create variables for all pairs (not just problematic ones)
        # This is needed for transitivity constraints
        for i in range(n):
            for j in range(n):
                if i == j:
                    # Skip diagonal (entity to itself)
                    continue
                    
                self.variables[(i, j)] = {}
                
                for relation in self.relation_list:
                    var_name = (f"I_{self.idx_to_entity[i].id}_"
                              f"{self.idx_to_entity[j].id}_{relation.name}")
                    self.variables[(i, j)][relation] = pulp.LpVariable(
                        var_name, cat='Binary'
                    )
    
    def _set_objective_function(self):
        """

        """
        objective_terms = []
        problematic_pairs_relations_weights = defaultdict(float)
        for pair, tlink in self.possible_contradiction_tlinks_dict.items():
            weight = self.confidence_weights.get(pair, 0.5)
            relations = tlink.relation
            for relation in get_separate_relations(relations):
                problematic_pairs_relations_weights[(pair[0], pair[1], relation)] += weight
        
        for pair, tlink in self.possible_contradiction_tlinks_dict.items():
            for relation in self.relation_list:
                objective_terms.append(problematic_pairs_relations_weights[(pair[0], pair[1], relation)] * self.variables[pair][relation])
        self.model += pulp.lpSum(objective_terms)
        

        
        # for pair, distribution in self.pairs_distributions.items():
        #     for rel_idx, relation in enumerate(self.relation_list):
        #         prob = distribution[rel_idx]
        #         objective_terms.append(prob * self.variables[pair][relation])
        
        # self.model += pulp.lpSum(objective_terms)
    
    def _add_uniqueness_constraints(self):
        """
        Add uniqueness constraints: each pair must have exactly one relation.
        
        Constraint: Σ_{r in Relations} I^r_{i,j} = 1, for all pairs (i,j)
        """
        for pair in self.variables.keys():
            constraint = pulp.lpSum([
                self.variables[pair][r] for r in self.relation_list
            ]) == 1
            self.model += constraint
            self.constraints_counter += 1
    
    def _add_symmetry_constraints(self):
        """
        Add symmetry constraints for temporal relations.
        
        Constraint: I^r_{i,j} = I^{inverse(r)}_{j,i}, for all pairs and relations
        """
        processed_pairs = set()
        
        for pair in self.variables.keys():
            reverse_pair = (pair[1], pair[0])
            
            # Only process each pair once
            if reverse_pair in processed_pairs or pair in processed_pairs:
                continue
            
            if reverse_pair in self.variables:
                processed_pairs.add(pair)
                processed_pairs.add(reverse_pair)
                
                for relation in self.relation_list:
                    inverse_relation = get_inverse_relation(relation)
                    constraint = (self.variables[pair][relation] == 
                                self.variables[reverse_pair][inverse_relation])
                    self.model += constraint
                    self.constraints_counter += 1
    
    def _add_fixed_constraints(self):
        """
        Add constraints to respect non-problematic relations.
        
        - Single relation: fix to that relation
        - Multi-relation: constrain to choose only from allowed set
        """
        for pair in self.variables.keys():
            if pair in self.problematic_pairs or (pair[1], pair[0]) in self.problematic_pairs:
                # Problematic pairs should be optimized freely
                continue
            
            current_relation = Relations(self.current_matrix[pair[0], pair[1]])
            
            if current_relation.is_single_relation():
                # Fix to this specific relation
                constraint = self.variables[pair][current_relation] == 1
                self.model += constraint
                self.constraints_counter += 1
            else:
                # Multi-relation: force zero for all non-allowed relations
                allowed_relations = get_separate_relations(current_relation)
                if allowed_relations:
                    for relation in self.relation_list:
                        if relation not in allowed_relations:
                            # This relation is NOT allowed, set it to 0
                            constraint = self.variables[pair][relation] == 0
                            self.model += constraint
                            self.constraints_counter += 1
    
    def _add_transitivity_constraints_new(self):
        n = self.current_matrix.shape[0]
        possibly_contradiction_pairs = set(self.possible_contradiction_tlinks_dict.keys())
                
        for i in range(n):
            for k in range(n):
                for j in range(n):
                    # Skip if any are the same entity
                    if i == j or i == k or k == j:
                        continue

                    if not ((i,k) in possibly_contradiction_pairs or (k,j) in possibly_contradiction_pairs or (i,j) in possibly_contradiction_pairs):
                        continue
                    
                    # Check if all pairs have variables
                    if ((i, k) not in self.variables or 
                        (k, j) not in self.variables or 
                        (i, j) not in self.variables):
                        continue
                    
                    # For each combination of relations r1 and r2
                    for r1 in self.relation_list:
                        for r2 in self.relation_list:
                            # Get allowed r3 relations from lookup table
                            allowed_bitmap = self.lookup_table[r1.value, r2.value]
                            allowed_r3_relations = get_separate_relations(Relations(allowed_bitmap), exclude_unknown=True, start_point=self.start_point)
                            
                            if not allowed_r3_relations:
                                # If no relations allowed, this combination is impossible
                                continue
                            
                            # Add constraint: if r1(i,k) and r2(k,j), then one of allowed r3(i,j)
                            constraint = (
                                self.variables[(i, k)][r1] +
                                self.variables[(k, j)][r2] -
                                pulp.lpSum([self.variables[(i, j)][r3] 
                                          for r3 in allowed_r3_relations])
                            ) <= 1
                            
                            self.model += constraint
                            self.constraints_counter += 1

    def _add_transitivity_constraints(self):
        """
        Add transitivity constraints using the lookup table.
        
        For each triple (i, k, j) and each pair of relations (r1, r2):
        If I^{r1}_{i,k} = 1 and I^{r2}_{k,j} = 1, then I^{r3}_{i,j} = 1
        where r3 must be in the set of allowed relations from lookup_table[r1, r2]
        
        Formulated as: I^{r1}_{i,k} + I^{r2}_{k,j} - Σ_{r3 in allowed} I^{r3}_{i,j} ≤ 1
        """
        n = self.current_matrix.shape[0]
        
        for i in range(n):
            for k in range(n):
                for j in range(n):
                    # Skip if any are the same entity
                    if i == j or i == k or k == j:
                        continue
                    
                    # Check if all pairs have variables
                    if ((i, k) not in self.variables or 
                        (k, j) not in self.variables or 
                        (i, j) not in self.variables):
                        continue
                    
                    # For each combination of relations r1 and r2
                    for r1 in self.relation_list:
                        for r2 in self.relation_list:
                            # Get allowed r3 relations from lookup table
                            allowed_bitmap = self.lookup_table[r1.value, r2.value]
                            allowed_r3_relations = get_separate_relations(Relations(allowed_bitmap), exclude_unknown=True, start_point=self.start_point)
                            
                            if not allowed_r3_relations:
                                # If no relations allowed, this combination is impossible
                                continue
                            
                            # Add constraint: if r1(i,k) and r2(k,j), then one of allowed r3(i,j)
                            constraint = (
                                self.variables[(i, k)][r1] +
                                self.variables[(k, j)][r2] -
                                pulp.lpSum([self.variables[(i, j)][r3] 
                                          for r3 in allowed_r3_relations])
                            ) <= 1
                            
                            self.model += constraint
                            self.constraints_counter += 1
    
    def solve(self, 
             solver_name: str = 'HiGHS',
             time_limit: int = 300,
             verbose: bool = False) -> bool:
        """
        Solve the ILP problem using the specified solver.
        
        Args:
            solver_name: Name of solver to use ('HiGHS', 'CBC', 'GUROBI')
            time_limit: Time limit in seconds
            verbose: Whether to print detailed solver information
            
        Returns:
            True if optimal solution found, False otherwise
        """
        if self.model is None:
            raise ValueError("Problem not set up. Call set_problem() first.")
        
        print(f"[ILP] Solving with {solver_name} solver (time limit: {time_limit}s)...")
        start_time = time.time()
        
        # Select solver
        solver = self._get_solver(solver_name, time_limit, verbose)
        
        # Solve the problem
        try:
            self.model.solve(solver)
            self.solve_time = time.time() - start_time
            self.status = pulp.LpStatus[self.model.status]
            
            if verbose:
                print(f"[ILP] Solving took {self.solve_time:.2f} seconds")
                print(f"[ILP] Status: {self.status}")
            
            if self.model.status == pulp.LpStatusOptimal:
                if verbose:
                    print(f"[ILP] Optimal objective value: "
                          f"{pulp.value(self.model.objective):.4f}")
                return True
            else:
                print(f"[ILP] No optimal solution found: {self.status}")
                return False
                
        except Exception as e:
            print(f"[ILP] Solver error: {e}")
            self.solve_time = time.time() - start_time
            self.status = "Error"
            return False
    
    def _get_solver(self, solver_name: str, time_limit: int, verbose: bool):
        """
        Get the appropriate solver based on name and availability.
        
        Args:
            solver_name: Requested solver name
            time_limit: Time limit in seconds
            verbose: Verbosity flag
            
        Returns:
            PuLP solver object
        """
        solver_name_upper = solver_name.upper()
        
        if solver_name_upper == 'HIGHS':
            try:
                import highspy
                return pulp.HiGHS(timeLimit=time_limit, msg=verbose)
            except ImportError:
                print("[ILP] HiGHS not available, falling back to CBC")
                return self._get_solver('CBC', time_limit, verbose)
                
        elif solver_name_upper == 'CBC':
            return pulp.PULP_CBC_CMD(timeLimit=time_limit, msg=verbose)
            
        elif solver_name_upper == 'GUROBI':
            try:
                return pulp.GUROBI_CMD(timeLimit=time_limit, msg=verbose)
            except Exception as e:
                print(f"[ILP] Gurobi not available ({e}), falling back to CBC")
                return self._get_solver('CBC', time_limit, verbose)
        else:
            # Default to CBC
            print(f"[ILP] Unknown solver '{solver_name}', using CBC")
            return pulp.PULP_CBC_CMD(timeLimit=time_limit, msg=verbose)
    
    def get_solution(self) -> Dict[Tuple[int, int], Relations]:
        """
        Extract the temporal relations from the optimal solution.
        
        Returns:
            Dictionary mapping (source_idx, target_idx) -> Relations
        """
        if self.model is None or self.model.status != pulp.LpStatusOptimal:
            return {}
        
        solution = {}
        
        for pair in self.variables.keys():
            for relation in self.relation_list:
                var_value = pulp.value(self.variables[pair][relation])
                if var_value is not None and var_value > 0.5:  # Binary, so > 0.5 means 1
                    solution[pair] = relation
                    break
        
        return solution
    
    def get_corrected_tlinks(self) -> List[TLink]:
        """
        Get corrected TLinks for problematic pairs only.
        
        Returns:
            List of TLink objects with corrected relations
        """
        solution = self.get_solution()
        corrected_tlinks = []
        
        for pair in self.problematic_pairs:
            if pair in solution and solution[pair] != self.possible_contradiction_tlinks_dict[pair].relation:
                tlink = TLink(
                    source=self.idx_to_entity[pair[0]],
                    target=self.idx_to_entity[pair[1]],
                    relation=solution[pair]
                )
                corrected_tlinks.append(tlink)
        
        return corrected_tlinks
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the ILP problem and solution.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'num_pairs': len(self.variables),
            'num_problematic_pairs': len(self.problematic_pairs),
            'num_constraints': self.constraints_counter,
            'solve_time': self.solve_time,
            'status': self.status,
            'objective_value': (pulp.value(self.model.objective) 
                              if self.model and self.model.status == pulp.LpStatusOptimal 
                              else None)
        }

