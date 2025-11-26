
import dspy
import json
import os
from typing import List, Literal, Tuple
from entities import TLink, EventInstance
from temporal_relations import Relations, RELATION_STRING_TO_ENUM
import re
import pickle
import temporal_relations
from tlink_closure import TlinkClosure
import tiktoken
import time
from openrouter_client import OpenRouterClient
from collections import defaultdict
from tlink_closure import RunRecord
from pprint import pprint

def configure_dspy_llm(model_label=None, stream=False, openrouter_client=False) -> bool:
    """
    Configure DSPy with a language model for temporal annotation.
    
    Sets up the DSPy framework with the specified language model and parameters.
    Handles various model providers and API configurations.
    
    Args:
        model_name: Name/identifier of the language model to use
        temperature: Sampling temperature for generation (0.0-1.0)
        max_tokens: Maximum number of tokens to generate
        api_key: API key for the model provider
        base_url: Base URL for API endpoints (if using custom endpoints)
        
    Returns:
        True if configuration successful, False otherwise
    """
    from dotenv import load_dotenv
    extra_body_config = {}
    # Load environment variables from .env file
    load_dotenv()
    try:
        if model_label:
            with open("models_settings.json", "r") as f:
                models_settings = json.load(f)
            models_setting = models_settings[model_label]
            model_name = models_setting["model_name"]
            base_url = models_setting["api_base_url"]
            temperature = models_setting["temperature"]
            max_tokens = models_setting["max_tokens"]
            api_key = os.getenv(models_setting["api_key_name"])
            provider = models_setting["provider"]

        # Handle None/null base_url for models that don't need a custom base URL
        if base_url is None or base_url == "None":
            base_url = None
        

        if openrouter_client:
            lm = OpenRouterClient(model=model_name, 
                                  temperature=temperature,
                                  max_tokens=max_tokens, 
                                  api_key=api_key, 
                                  base_url=base_url, 
                                  stream=stream, 
                                  extra_body=extra_body_config,
                                  provider=provider)
        else:
            lm = dspy.LM(model=model_name, 
                        temperature=temperature,
                        max_tokens=max_tokens, 
                        api_key=api_key, 
                        base_url=base_url, 
                        stream=stream, 
                        extra_body=extra_body_config)
        dspy.settings.configure(lm=lm, cache_turn_on=False, history_track_on=True)
        dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
        print(f"DSPy configured with model: {model_name}")
        return True
    except Exception as e:
        print(f"Warning: Could not configure {model_name}. Error: {e}")
        print("Ensure API_KEY environment variable is set.")
        return False

# =================================================================
# STEP 1: DEFINE THE SIGNATURES (WITH BATCH CLASSIFICATION)
# =================================================================


class BatchTLinkClassificationSignature(dspy.Signature):
    """
    Given a text and a list of entity pairs, classify the temporal relation for EACH pair.
    """
    marked_text: str = dspy.InputField(desc="The full text containing the entities id's.")
    entities_pairs: str = dspy.InputField(desc="A numbered list of entity pairs to determine the temporal relationship between them")
    guidelines = dspy.InputField(
        desc="temporal relationship guidelines covering relationship types and short explanation of each relationship type"
    )
    timeline_analysis: str = dspy.OutputField(
        desc="Step 1: Provide a detailed explanation of the story timeline based on the marked events and temporal expressions. "
             "Analyze the temporal structure, sequence of events, and temporal anchoring. "
             "This analysis will inform the relationship classification in step 2."
    )
    
    temporal_relationships: str = dspy.OutputField(
        desc="""Step 2: Based on your timeline analysis, provide temporal relationships in JSON Lines format.
        for each relationship provide a short explanation of why you chose this relationship based on the timeline analysis and the text.

        RELATION_TYPE must be one of: BEFORE, AFTER, INCLUDES, IS_INCLUDED, SIMULTANEOUS or UNKNOWN.

        Requirements:
        - Classify the temporal relationship for each pair in the list, do not add any other pairs.
        - Use exact entity text and IDs from the provided pairs as keys in the JSON Lines format
        - Use the following format:
        {"source_entity": source_entity, "target_entity": target_entity, "explanation": explanation, "relationship_type": relationship_type}
        ...

        """
    )

class TLinksContradictionsSignature(dspy.Signature):
    """
    Given a marked text and a list of possibly wrong relations between entities with their allowed alternative relations, reflect on the entities relations and provide the list with the corrected relations from the allowed relations if you think they are incorrect.
    """
    marked_text: str = dspy.InputField(desc="The full text containing the entities id's.")
    possibly_wrong_tlinks: str = dspy.InputField(desc="A list of possibly wrong temporal links between entities with their allowed alternative relations.")
    corrected_tlinks: str = dspy.OutputField(
        desc="""
        Requirements:
        - From each group, at list one correction is required.
        - If a specific tlink repeat in multiple groups, it can be an indication that the relation is incorrect.
        - If you think the relation is incorrect, provide the corrected relation from the allowed relations.
        - If you are not sure about the relation, make it UNKNOWN.
        - Use exact entity text and IDs from the provided pairs as keys in the JSON Lines format
        - Use the following format:
        {"source_entity": source_entity, "target_entity": target_entity, "relationship_type": relationship_type}
        ...
        """
    )

# =================================================================
class ReflectionSignature(dspy.Signature):
    """
    Given a text and a list of entity pairs with their temporal relationships, reflect on the relationships and provide a python dictionary with the pairs and their corrected relationships if you think they are incorrect.
    """
    marked_text: str = dspy.InputField(desc="The full text containing the entities id's.")
    pairs_with_relationships: str = dspy.InputField(desc="JSON Lines format with the pairs and their temporal relationships with explanations")
    guidelines: str = dspy.InputField(desc="temporal relationship guidelines covering relationship types and short explanation of each relationship type")
    reflection: str = dspy.OutputField(desc="Step 1: Provide a detailed reflection on the relationships.")
    corrected_relationships: str = dspy.OutputField(
        desc="""Step 2: Provide a JSON Lines format with the pairs and their corrected temporal relationships with explanations if mistakes were found.
        if no mistakes were found, return an empty JSON Lines format.
        use the following format:
        {"source_entity": source_entity, "target_entity": target_entity, "explanation": explanation, "relationship_type": corrected_relationship_type}
        ...
        each JSON Line should be in a new line.
        """)

# class ConflictResolutionSignature(dspy.Signature):
#     """
#     Given a text and a set of logically conflicting temporal relations, correct them to be consistent.
#     """
#     annotated_text: str = dspy.InputField(desc="The full text containing the entities.")
#     conflicting_relations: str = dspy.InputField(desc="A list of contradictory relations")
#     pairs_to_correct: str = dspy.InputField(desc="The list of entity pairs to correct")

#     corrected_relations: str = dspy.OutputField(
#         desc="""
#         RELATION_TYPE must be one of: BEFORE, AFTER, INCLUDES, IS_INCLUDED, SIMULTANEOUS or UNKNOWN.

#         Requirements:
#         - Use exact entity text and IDs from the marked document as keys in the json object
#         - Use the relationship type as the value in the json object
#         - Use the following format: {"(entity1,entity2)":relationship_type, ...}
#         """
#     )

# =================================================================
# STEP 2 & 4: BUILD THE MAIN MODULE WITH BATCH LOGIC
# =================================================================

class IterativeTLinkExtractor(dspy.Module):
    def __init__(self):
        super().__init__()
        # Use the new batch signature for the classifier
        self.classifier = dspy.ChainOfThought(BatchTLinkClassificationSignature)
        # self.reflector = dspy.ChainOfThought(ReflectionSignature)
        self.contradictions_dealing = dspy.ChainOfThought(TLinksContradictionsSignature)
        self.run_record = RunRecord()

    


    def forward(self, 
                marked_text: str, 
                entities_pairs: List[tuple], 
                doc_name: str,
                guidelines: str = None, 
                batch_size: int = 100, 
                correction_method: str = "greedy",
                verbose: bool = False, 
                record_run: bool = False,
                replay_run: bool = False,
                replay_path: str = "run_record_1.pkl",
                record_path: str = "run_record_2.pkl",
                initial_tlinks: List[TLink] = set(),
                ):
        if guidelines is None:
            with open("tlinks_guidelines.txt", "r") as f:
                guidelines = f.read()
        print("Starting IterativeTLinkExtractor")
        if verbose:
            print(f"Marked text: {marked_text}")
            print(f"Entities pairs: {len(entities_pairs)}")
            
        all_entities = set()
        for pair in entities_pairs:
            all_entities.add(pair[0])
            all_entities.add(pair[1])
        tlinks_closure = TlinkClosure(entities=all_entities, tlinks=initial_tlinks)
        loaded_run_record = RunRecord.load_run_record(doc_name=doc_name, batch_size=batch_size, path=replay_path)
        run_record = RunRecord(batch_size=batch_size)
        batch_number = 0
        prev_batch = None
        overall_contradiction_counter = 0
        predictions_responses = dict()


        direct_predictions = dict()
        all_corrected_tlinks = dict()
        inferred_tlinks = dict()


        running_start_time = time.time()
        while len(tlinks_closure.unlabeled_pairs) > 0:
            batch_start_time = time.time()
            batch_number += 1
            print("="*100)
            print(f"Unlabeled pairs: {len(tlinks_closure.unlabeled_pairs)}")
            print(f"Batch number: {batch_number}")
            print("="*100)
            batch_predicted_tlinks = loaded_run_record.get_batch_predicted_tlinks(batch_number)
            if not replay_run or batch_predicted_tlinks is None:
                batch_predicted_tlinks = []

                # run_record.add_batch_tlinks_closure(batch_number, deepcopy(tlinks_closure))
                # batch_to_predict = tlinks_closure.get_unlabeled_pairs(n=batch_size)
                batch_to_predict = tlinks_closure.get_next_batch(batch_size=batch_size)
                batch_repeat_indicator = prev_batch is not None and batch_to_predict == prev_batch
                if batch_repeat_indicator:
                    batch_predicted_tlinks = [TLink(pair[0], pair[1], Relations.UNKNOWN) for pair in batch_to_predict]
                    print("Auto batch prediction")
                    prev_batch = None
                else:
                    prev_batch = batch_to_predict
                    formatted_batch_str = self._format_batch_for_llm(batch_to_predict, mode="classifier")


                    # ====================== CLASSIFIER MODULE ======================
                    print("Running classifier")
                    print("="*100)
                    input_string = f"{marked_text}\n{formatted_batch_str}\n{guidelines}"
                    classifier_total_tokens = count_tokens(input_string)
                    print(f"Classifier input tokens: {classifier_total_tokens}")

                    start_time = time.time()
                    try:
                        prediction = self.classifier(marked_text=marked_text, entities_pairs=formatted_batch_str, guidelines=guidelines)
                    except Exception as e:
                        print(f"Error in classifier: {e}")
                        if "AdapterParseError" in str(e) or "JSONDecodeError" in str(e):
                            print("Detected parsing error, likely due to malformed LM response. Creating fallback predictions.")
                            # Create fallback predictions with UNKNOWN relations
                            # batch_predicted_tlinks = [TLink(pair[0], pair[1], Relations.UNKNOWN) for pair in batch_to_predict]
                            # run_record.add_batch_predicted_tlinks(batch_number, batch_predicted_tlinks)
                            # Skip to the next iteration to process these fallback tlinks
                            break
                        else:
                            raise  # Re-raise if it's not a parsing error
                    end_time = time.time()
                    print(f"Classifier time: {end_time - start_time} seconds")

                    if prediction is None or not hasattr(prediction, "temporal_relationships"):
                        print(f"Warning: Failed to parse output from classifier: {prediction}")
                        continue
                    parsed_results = self._parse_json_lines(prediction.temporal_relationships)          

                    # Process the parsed results
                    for (ent1, ent2) in batch_to_predict:
                        string_key = f"({ent1.format_str()}, {ent2.format_str()})"
                        
                        relation = parsed_results.get(string_key)
                        if relation:
                            if relation not in RELATION_STRING_TO_ENUM:
                                print(f"Warning: Invalid relation found for {string_key}: {relation}")
                                # relation = "UNKNOWN"
                                break
                            enum_relation = RELATION_STRING_TO_ENUM[relation]
                            tlink = TLink(ent1, ent2, enum_relation)
                            batch_predicted_tlinks.append(tlink)
                            if verbose:
                                print(f"Predicted: {tlink.format_str()}")
                        else:
                            print(f"Warning: No relation found for {string_key}")
                            # tlink = TLink(ent1, ent2, Relations.UNKNOWN)
                            # batch_predicted_tlinks.append(tlink)
            
            full_llm_response = self._get_full_llm_response()
            for tlink in batch_predicted_tlinks:
                predictions_responses[(tlink.source.format_str(), tlink.target.format_str())] = full_llm_response
                direct_predictions[(tlink.source.format_str(), tlink.target.format_str())] = (tlink.source, tlink.target, tlink.relation)
            run_record.add_batch_predicted_tlinks(batch_number, batch_predicted_tlinks)
            if record_run:
                run_record.save_run_record(doc_name=doc_name, path=record_path)
            tlinks_closure.reset_contradiction(mode="before")
            tlinks_closure.update_tlinks(batch_predicted_tlinks, mode="add", skip_contradiction=True)
            tlinks_closure.reset_contradiction(mode="after")

            contradiction_counter = 0
            auto_solve_counter = 0
            calling_contradictions_counter = 0
            solve_contradiction_counter = 0
            seen_contradictions = defaultdict(int)
            while tlinks_closure.contradiction:
                contradiction_counter += 1
                
                corrected_tlinks = []
                possibly_wrong_tlinks = tlinks_closure.possible_contradiction_tlinks
                if len(possibly_wrong_tlinks) == 0: 
                    break
                if contradiction_counter > 7 or seen_contradictions[frozenset(possibly_wrong_tlinks.keys())] >= 2:
                    corrected_tlinks = [TLink(tlink.source, tlink.target, Relations.UNKNOWN) for tlink in possibly_wrong_tlinks.keys()]
                    # contradiction_counter = 0
                elif auto_solve_counter < 2:
                    seen_contradictions[frozenset(possibly_wrong_tlinks.keys())] += 1
                    print(f"Contradiction counter: {contradiction_counter}") # debug
                    print("="*100)
                    solve_contradiction_counter += 1
                    auto_solve_counter += 1
                    # Use the correction_method parameter instead of hardcoded method
                    solve_record, corrected_tlinks = tlinks_closure.solve_contradictions(method=correction_method)
                    run_record.add_auto_solve_info(batch_number, solve_contradiction_counter, solve_record)

                if len(corrected_tlinks) == 0:
                    auto_solve_counter = 0
                    calling_contradictions_counter += 1
                    corrected_tlinks = run_record.get_LLMs_corrected_tlinks(batch_number, calling_contradictions_counter)
                    if not replay_run or corrected_tlinks is None:
                        corrected_tlinks = []
                        formatted_possibly_wrong_tlinks = self._format_batch_for_llm(possibly_wrong_tlinks, mode="contradictions")
                        input_string = f"{marked_text}\n{formatted_possibly_wrong_tlinks}\n{guidelines}"
                        contradictions_total_tokens = count_tokens(input_string)
                        print(f"Contradictions input tokens: {contradictions_total_tokens}")
                        start_time = time.time()
                        try:
                            prediction = self.contradictions_dealing(marked_text=marked_text, possibly_wrong_tlinks=formatted_possibly_wrong_tlinks, guidelines=guidelines)
                        except Exception as e:
                            print(f"Error in contradictions_dealing: {e}")
                            if "AdapterParseError" in str(e) or "JSONDecodeError" in str(e):
                                print("Detected parsing error, likely due to malformed LM response. Skipping this batch.")
                                # Create fallback corrected_tlinks with UNKNOWN relations
                                corrected_tlinks = [TLink(tlink.source, tlink.target, Relations.UNKNOWN) for tlink in possibly_wrong_tlinks]
                                run_record.add_LLMs_corrected_tlinks(batch_number, calling_contradictions_counter, corrected_tlinks)
                                break
                            else:
                                raise  # Re-raise if it's not a parsing error
                        end_time = time.time()
                        print(f"Contradictions time: {end_time - start_time} seconds")
                        if prediction is None or not hasattr(prediction, "corrected_tlinks"):
                            print(f"Warning: Failed to parse output from contradictions dealing: {prediction}")
                            continue
                        corrected_tlinks_parsed = self._parse_json_lines(prediction.corrected_tlinks)

                        for (ent1, ent2, prev_relation) in [(tlink.source, tlink.target, tlink.relation) for tlink in possibly_wrong_tlinks]:
                            string_key = f"({ent1.format_str()}, {ent2.format_str()})"
                            
                            relation = corrected_tlinks_parsed.get(string_key)

                            if relation:
                                enum_relation = RELATION_STRING_TO_ENUM[relation]
                            else:
                                print(f"Warning: No relation found for {string_key} using previous relation: {prev_relation}")
                                enum_relation = prev_relation
                            if enum_relation == prev_relation:
                                continue
                            tlink = TLink(ent1, ent2, enum_relation)
                            corrected_tlinks.append(tlink)
                            if verbose:
                                print(f"Corrected: {tlink.format_str()}")
                    run_record.add_LLMs_corrected_tlinks(batch_number, calling_contradictions_counter, corrected_tlinks)
                    if record_run:
                        run_record.save_run_record(doc_name=doc_name, path=record_path)
                tlinks_closure.reset_contradiction(mode="before")
                tlinks_closure.update_tlinks(corrected_tlinks, mode="contradiction_correction", skip_contradiction=True)
                tlinks_closure.reset_contradiction(mode="after", known_tlinks=corrected_tlinks)
                for tlink in corrected_tlinks:
                    all_corrected_tlinks[(tlink.source.format_str(), tlink.target.format_str())] = (tlink.source, tlink.target, tlink.relation)
            run_record.add_contradiction_counter(batch_number, contradiction_counter)
            overall_contradiction_counter += contradiction_counter
            # tlinks_closure.lock_relations()
            batch_end_time = time.time()
            batch_time = batch_end_time - batch_start_time
            run_record.add_batch_time(batch_number, batch_time)
            print(f"finished batch {batch_number} in {batch_time} seconds")


        
        inferred_tlinks = []
        for tlink in tlinks_closure.all_tlinks.values():
            if (tlink.source.format_str(), tlink.target.format_str()) not in direct_predictions:
                inferred_tlinks[(tlink.source.format_str(), tlink.target.format_str())] = (tlink.source, tlink.target, tlink.relation)
               

        run_data ={
            "direct_predictions": direct_predictions,
            "inferred_tlinks": inferred_tlinks,
            "all_corrected_tlinks": all_corrected_tlinks,
            "predictions_responses": predictions_responses,
            "contradiction_counter": overall_contradiction_counter,
            "number_of_iterations": batch_number,
        }
        running_end_time = time.time()
        run_record.add_running_time(running_end_time - running_start_time)
        run_record.save_run_record(doc_name=doc_name, path=record_path)
        
        return list(tlinks_closure.all_tlinks.values()), run_data

    # -----------------------------------------------------------------
    # Helper methods for formatting and parsing
    # -----------------------------------------------------------------
    def _get_full_llm_response(self) -> str:
        last_call = dspy.settings.lm.history[-1]
        raw_input = last_call.get('prompt')
        if not isinstance(raw_input, str):
            full_input = json.dumps(raw_input, indent=2)
        else:
            full_input = raw_input

        raw_output = last_call.get('response')
        if not isinstance(raw_output, str):
            full_output = json.dumps(raw_output, indent=2)
        else:
            full_output = raw_output

        return full_input + "\n\n" + full_output
    
    def _format_batch_for_llm(self, batch: List, mode: Literal["classifier", "contradictions"] = "classifier") -> str:
        if len(batch) == 0:
            return ""
        if mode == "classifier":
            return "\n".join([f"{i+1}. ({p[0].format_str()}, {p[1].format_str()})" for i, p in enumerate(batch)])
        elif mode == "contradictions":
            return_str = ""
            contradiction_pairs_possibly_wrong = defaultdict(set)
            for tlink, data in batch.items():
                for pair in data['contradiction_pairs']:
                    contradiction_pairs_possibly_wrong[pair].add(tlink)
            added_groups = []
            i = 0
            for (pair, tlinks) in contradiction_pairs_possibly_wrong.items():
                if tlinks not in added_groups:
                    return_str += f"group {i+1}:\n"
                    for tlink in tlinks:
                        return_str += f"current relation: {tlink.format_str()}, alternative relations: {temporal_relations.get_relations_names(batch[tlink]['allowed_relations']) if batch[tlink]['allowed_relations'] != Relations.CONTRADICTION else '[]'}\n"
                    i += 1
                added_groups.append(tlinks)
            
            return return_str
        else:
            raise ValueError(f"Invalid type for pair batch: {type(batch[0])}")

    def _check_for_conflicts(self, tlinks: List[TLink]) -> List[TLink]:
        """
        Check for conflicts in the tlinks.
        """
        tlink_closure = TlinkClosure(document=None, tlinks=tlinks)
        return tlink_closure.contradiction

    def _parse_json_lines(self, json_lines: str) -> dict:
        """
        Parse a JSON string and extract all {JSON_LINE} objects into a dictionary.
        """
        if json_lines is None:
            return {}
        parsed_results = {}
        # Find all JSON objects wrapped in curly braces
        json_pattern = r'\{[^{}]*\}'
        json_objects = re.findall(json_pattern, json_lines)
        
        for obj in json_objects:
            try:
                json_line = json.loads(obj)
                parsed_results[f"({json_line['source_entity']}, {json_line['target_entity']})"] = json_line['relationship_type']
            except json.JSONDecodeError:
                print(f"Warning: Failed to parse JSON object: {obj}")
                continue
            except KeyError:
                print(f"Warning: Missing key in JSON object: {obj}")
                continue
        return parsed_results
                

class BatchTLinkPredictor(dspy.Module):
    """
    Simplified temporal link predictor that focuses only on batch classification.
    
    This module takes a marked text and a batch of entity pairs and predicts
    temporal relations without any iterative processing or contradiction resolution.
    """
    
    def __init__(self):
        super().__init__()
        self.classifier = dspy.ChainOfThought(BatchTLinkClassificationSignature)
    
    def forward(self, marked_text: str, entity_pairs: List[Tuple], guidelines: str):
        """
        Predict temporal relations for a batch of entity pairs.
        
        Args:
            marked_text: Text with marked entities
            entity_pairs: List of (entity1, entity2) tuples to classify
            guidelines: Temporal relation guidelines
        
        Returns:
            List of TLink objects with predicted relations
        """
        if not entity_pairs:
            return []

        predicted_tlinks = []
        unpredicted_pairs = []
        pairs_to_predict = [pair for pair in entity_pairs if pair not in predicted_tlinks]
        predictions_responses = dict()

        
        while len(pairs_to_predict) > 0:

            # Format entity pairs for the LLM
            formatted_pairs = "\n".join([
                f"{i+1}. ({pair[0].format_str()}, {pair[1].format_str()})" 
                for i, pair in enumerate(pairs_to_predict)
            ])
            
            try:
                prediction = self.classifier(
                    marked_text=marked_text,
                    entities_pairs=formatted_pairs,
                    guidelines=guidelines
                )
                
                if not hasattr(prediction, "temporal_relationships"):
                    print(f"Warning: No temporal_relationships in prediction: {prediction}")
                    # return self._create_unknown_tlinks(entity_pairs)
                    break
                
                # Parse the JSON Lines output
                parsed_results = self._parse_json_lines(prediction.temporal_relationships)
                
                # Convert to TLink objects

                for (ent1, ent2) in pairs_to_predict:
                    string_key = f"({ent1.format_str()}, {ent2.format_str()})"
                    if string_key in parsed_results:
                        relation_str = parsed_results[string_key]
                    else:
                        print(f"Warning: No relation found for {string_key}")
                        unpredicted_pairs.append((ent1, ent2))
                        # relation_str = "UNKNOWN"
                        break
                    
                    # Validate relation
                    if relation_str not in RELATION_STRING_TO_ENUM:
                        print(f"Warning: Invalid relation '{relation_str}' for {string_key}, using UNKNOWN")
                        unpredicted_pairs.append((ent1, ent2))
                        # relation_str = "UNKNOWN"
                        break
                    
                    relation = RELATION_STRING_TO_ENUM[relation_str]
                    tlink = TLink(ent1, ent2, relation)
                    predicted_tlinks.append(tlink)
                    predictions_responses[(ent1.format_str(), ent2.format_str())] = self._get_full_llm_response()
                
            
            except Exception as e:
                print(f"Error in BatchTLinkPredictor.forward: {e}")
                # return self._create_unknown_tlinks(entity_pairs), unpredicted_pairs
                break

        return predicted_tlinks, {"unpredicted_pairs": unpredicted_pairs, "predictions_responses": predictions_responses}

    def _get_full_llm_response(self) -> str:
        last_call = dspy.settings.lm.history[-1]
        raw_input = last_call.get('prompt')
        if not isinstance(raw_input, str):
            full_input = json.dumps(raw_input, indent=2)
        else:
            full_input = raw_input
        raw_output = last_call.get('response')
        if not isinstance(raw_output, str):
            full_output = json.dumps(raw_output, indent=2)
        else:
            full_output = raw_output
        return full_input + "\n\n" + full_output

    def _create_unknown_tlinks(self, entity_pairs: List[Tuple]) -> List[TLink]:
        """Create TLinks with UNKNOWN relations as fallback."""
        return [TLink(pair[0], pair[1], Relations.UNKNOWN) for pair in entity_pairs]
    
    def _parse_json_lines(self, json_lines: str) -> dict:
        """
        Parse a JSON string and extract all {JSON_LINE} objects into a dictionary.
        """
        if json_lines is None:
            return {}
        parsed_results = {}
        # Find all JSON objects wrapped in curly braces
        json_pattern = r'\{[^{}]*\}'
        json_objects = re.findall(json_pattern, json_lines)
        
        for obj in json_objects:
            try:
                json_line = json.loads(obj)
                parsed_results[f"({json_line['source_entity']}, {json_line['target_entity']})"] = json_line['relationship_type']
            except json.JSONDecodeError:
                print(f"Warning: Failed to parse JSON object: {obj}")
                continue
            except KeyError:
                print(f"Warning: Missing key in JSON object: {obj}")
                continue
        return parsed_results


def count_tokens(text: str) -> int:
    """
    Count the tokens in a text.
    """
    
    encoder = tiktoken.get_encoding("cl100k_base")  # GPT-4 encoding
    return len(encoder.encode(text))

def score_tlinks(gold_tlinks: List[TLink], predicted_tlinks: List[TLink]) -> float:
    """
    Score the temporal links.
    """
    correct = 0
    if len(predicted_tlinks) == 0:
        return 0
    for predicted_tlink in predicted_tlinks:
        if predicted_tlink in gold_tlinks:
            correct += 1
    return correct / len(predicted_tlinks)

def temp_metric(example, pred, ignore_unknown=True, trace=None, pred_name=None, pred_trace=None):
    gold_tlinks_closure = example['tlink_closure']
    if isinstance(pred, list): # TODO: create a better way to handle this
        predicted_tlinks = pred
    else:
        predicted_tlinks = pred.temporal_relationships
    
    correct = 0
    not_unknown = 0
    gold_pairs = dict()
    for tlink in gold_tlinks_closure:
        if isinstance(tlink.source, EventInstance):
            source = tlink.source.event
        else:
            source = tlink.source
        if isinstance(tlink.target, EventInstance):
            target = tlink.target.event
        else:
            target = tlink.target
        gold_pairs[(source, target)] = tlink.relation
    # gold_pairs = {(tlink.source, tlink.target): tlink.relation for tlink in gold_tlinks_closure}

    predicted_pairs = {(tlink.source, tlink.target): tlink.relation for tlink in predicted_tlinks}
    for (source, target), relation in gold_pairs.items():
        if relation != Relations.UNKNOWN:
            not_unknown += 1
        if ignore_unknown and relation == Relations.UNKNOWN:
            continue
        if (source, target) not in predicted_pairs:
            print(f"Warning: ({source} , {target}) not in predicted pairs")
            continue
        if predicted_pairs[(source, target)] in temporal_relations.get_separate_relations(relation):
            correct += 1
    if ignore_unknown:
        return correct / not_unknown
    return correct / len(gold_pairs)


def tlink_metric(example, pred, trace=None, pred_name=None, pred_trace=None):
    """
    Score the temporal links.
    """
    gold_tlinks_closure = example['tlink_closure']
    if isinstance(pred, list): # TODO: create a better way to handle this
        predicted_tlinks = pred
    else:
        predicted_tlinks = pred.temporal_relationships


    return score_tlinks(gold_tlinks_closure, predicted_tlinks)


def analyze_results(predicted_tlinks_list: List[List[TLink]], gold_tlinks_list: List[List[TLink]]):
    """
    Analyze the results of the temporal link extraction.
    """
    correct_relations_dict = defaultdict(int)
    wrong_relations_dict = defaultdict(dict)
    for predicted_tlinks, gold_tlinks in zip(predicted_tlinks_list, gold_tlinks_list):
        predicted_pairs_relations = {(tlink.source, tlink.target): tlink.relation for tlink in predicted_tlinks}
        gold_pairs_relations = {}
        for tlink in gold_tlinks:
            if isinstance(tlink.source, EventInstance):
                source = tlink.source.event
            else:
                source = tlink.source
            if isinstance(tlink.target, EventInstance):
                target = tlink.target.event
            else:
                target = tlink.target
            gold_pairs_relations[(source, target)] = tlink.relation
        for (source, target), gold_relation in gold_pairs_relations.items():
            if (source, target) not in predicted_pairs_relations:
                wrong_relations_dict[gold_relation]["MISSING"] = wrong_relations_dict[gold_relation].get("MISSING", 0) + 1
            else:
                predicted_relation = predicted_pairs_relations[(source, target)]
                if predicted_relation == gold_relation:
                    correct_relations_dict[predicted_relation] += 1
                else:
                    wrong_relations_dict[gold_relation][predicted_relation] = wrong_relations_dict[gold_relation].get(predicted_relation, 0) + 1
    return correct_relations_dict, wrong_relations_dict

if __name__ == "__main__":

    from batch_tlink_predictor import BatchTLinkPredictor

    # mlflow.set_tracking_uri("http://localhost:5000")
    # mlflow.set_experiment("DSPy_tlinks")

    # mlflow.dspy.autolog(
    # # Log the optimization progress
    # log_compiles=True,
    # # Log the evaluation results
    # log_evals=True,
    # # Log traces from module executions
    # log_traces=True
    # )



    # model_label = "GPT OSS 120B"
    model_label = "MiniMax M2"
    # model_label = "DeepSeek V3.1"
    # model_label = "Gemini 2.5 Flash"
    success = configure_dspy_llm(
        model_label=model_label,
        openrouter_client=True
    )
    if not success:
        raise Exception("Failed to configure DSPy LLM")

    # with open("timebank_docs.pkl", "rb") as f:
    with open("timebankNT_docs.pkl", "rb") as f:
        timebank_docs = pickle.load(f)
    with open("tlinks_guidelines.txt", "r") as f:
            guidelines = f.read()
    dspy_test_data = {doc.name: doc.to_dspy_format(task="tlink", guidelines=guidelines) for doc in timebank_docs.values()}
    docs_to_select = ["ABC19980114.1830.0611" ,"ABC19980304.1830.1636"]
    # docs_to_select = ["ABC19980114.1830.0611" ,"ABC19980304.1830.1636", "APW19980213.1320"]
    # docs_to_select = ["ABC19980304.1830.1636", "APW19980213.1320"]
    # docs_to_select = ["ABC19980114.1830.0611" ,"ABC19980304.1830.1636", "APW19980213.1320", "APW19980227.0487", "APW19980227.0494"]
    # docs_to_select = ["APW19980227.0487", "APW19980227.0494"]
    dspy_test_data_selected = {doc_name: dspy_test_data[doc_name] for doc_name in docs_to_select}
    # dspy_test_data = dspy_test_data[1, 3, 7] # TODO: remove this #["ABC19980114.1830.0611" ,"ABC19980304.1830.1636", "APW19980213.1320", "APW19980227.0487", "APW19980227.0494"]
    tlink_module = IterativeTLinkExtractor()
    optimized_predictor = BatchTLinkPredictor()
    # optimized_predictor.load("optimized_batch_tlink_predictor.json")
    # tlink_module.classifier = optimized_predictor.classifier
    scores = []
    predicted_tlinks_list = []
    start_time = time.time()
    for doc_name, data_point in dspy_test_data_selected.items():
    # data_point = dspy_test_data[0]
        print(f"Processing data point {doc_name}")
        predicted_tlinks = tlink_module(marked_text=data_point.marked_text, 
                                        entities_pairs=data_point.entities_pairs, 
                                        guidelines=guidelines,
                                        batch_size=70,
                                        record_run=False,
                                        replay_run=False,
                                        doc_name=doc_name,
                                        replay_path="run_record_1", # "run_record_3.pkl"
                                        record_path="run_record_2") # "run_record_4.pkl"
    # with open("pred_tlinks.pkl", "rb") as f:
    #     predicted_tlinks = pickle.load(f)
    # print(len(predicted_tlinks))


    # score = tlink_metric(data_point, predicted_tlinks)
        score = temp_metric(data_point, predicted_tlinks, ignore_unknown=True)
        print(f"Score: {score}")
        scores.append(score)
        predicted_tlinks_list.append(predicted_tlinks)
    end_time = time.time()
    print("="*100)
    print(scores)
    print("="*100)
    print(f"Average score: {sum(scores) / len(scores)}")
    gold_tlinks_list = [data_point['tlink_closure'] for data_point in dspy_test_data_selected.values()]
    correct_relations_dict, wrong_relations_dict = analyze_results(predicted_tlinks_list, gold_tlinks_list)
    pprint(correct_relations_dict)
    pprint(wrong_relations_dict)
    print(f"Time: {end_time - start_time} seconds")
    print("finished")
    # evaluate = dspy.Evaluate(
    # devset=dspy_test_data,
    # metric=tlink_metric,
    # num_threads=1,
    # display_table=True,
    # display_progress=True
    # )

    # evaluate(tlink_module)