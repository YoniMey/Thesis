
import dspy
import json
import os
from typing import List, Literal, Tuple
from tre.domain.entities import TLink, EventInstance
from tre.domain.temporal_relations import Relations, RELATION_STRING_TO_ENUM, RELATION_STRING_TO_ENUM_START_POINT
import re
import pickle
from tre.domain import temporal_relations
from tre.domain.tlink_closure import TlinkClosure
import tiktoken
import time
from tre.utils.openrouter_client import OpenRouterClient
from collections import defaultdict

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
            with open("config/models_settings.json", "r") as f:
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
class BatchStartPointClassificationSignature(dspy.Signature):
    """
    Given a text and a list of entity pairs, classify the temporal relation strictly between the STARTING POINTS of the events.
    Ignore the duration or end time of the events.
    """
    
    marked_text: str = dspy.InputField(
        desc="The full text containing the entities id's."
    )
    
    entities_pairs: str = dspy.InputField(
        desc="A numbered list of entity pairs. We want to determine if the first entity STARTED before, after, or at the same time as the second entity."
    )
    
    guidelines = dspy.InputField(
        desc="Guidelines focusing on determining the temporal order of event onsets/start times."
    )
    
    timeline_analysis: str = dspy.OutputField(
        desc="Step 1: Analyze the timeline specifically focusing on *when events begin*. "
             "Look for aspectual markers (e.g., 'began', 'started', 'since') and syntactic cues that indicate the order of onsets. "
             "Ignore how long events last; focus only on their anchoring to the timeline's start."
    )
    
    temporal_relationships: str = dspy.OutputField(
        desc="""Step 2: Based on your timeline analysis, provide start-point relationships in JSON Lines format for each pair in the list add short explanation of why you chose this relationship and confidence score between 0 and 100.
        
        For each relationship, explain the reasoning strictly based on the starting time of the events.

        RELATION_TYPE must be one of: 
        - BEFORE (Source starts before Target starts)
        - AFTER (Source starts after Target starts)
        - SIMULTANEOUS (Source and Target start at the same time)
        - VAGUE (It is impossible or not clear to determine the order of start points)

        Requirements:
        - Classify the start-point relationship for each pair in the list.
        - Use exact entity text and IDs from the provided pairs.
        - Use the following format:
        {"source_entity": source_entity, "target_entity": target_entity, "explanation": explanation, "relationship_type": relationship_type, "confidence_score": confidence_score}
        ...
        """
    )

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

class BatchIsolationClassificationSignature(dspy.Signature):
    """
    Given a text and a list of entities, classify if each entity is "isolated" or not.
    An isolated entity is one that has no clear temporal relation (BEFORE, AFTER, SIMULTANEOUS, INCLUDES, IS_INCLUDED) 
    with the rest of the narrative or most other entities. It often stays floating/disconnected.
    """
    marked_text: str = dspy.InputField(desc="The full text containing the entities id's.")
    entities: str = dspy.InputField(desc="A numbered list of entities to classify.")
    guidelines = dspy.InputField(
        desc="Guidelines for identifying isolated entities."
    )
    
    rationale: str = dspy.OutputField(
        desc="Analyze the temporal connectivity of the provided entities. For each entity, determine if it is firmly anchored in the timeline or if it is isolated."
    )
    
    isolation_classifications: str = dspy.OutputField(
        desc="""Provide isolation classifications in JSON Lines format.
        
        Requirements:
        - Classify each entity in the list.
        - Use exact entity text and IDs.
        - Use the following format:
        {"entity": entity_str, "is_isolated": bool, "confidence_score": float, "explanation": str}
        ...
        """
    )

class IterativeTLinkExtractor(dspy.Module):
    def __init__(self, start_point: bool = False, confidence_mode: bool = False, confidence_calibrator = None, confidence_threshold: float = 0.0, batch_mode: Literal["connectivity", "proximity"] = "connectivity"):
        super().__init__()
        self.confidence_mode = confidence_mode
        signature = BatchStartPointClassificationSignature if start_point else BatchTLinkClassificationSignature
        self.classifier = dspy.ChainOfThought(signature)
        self.start_point = start_point
        self.confidence_calibrator = confidence_calibrator
        self.confidence_threshold = confidence_threshold
        self.batch_mode = batch_mode

    def forward(self, 
                marked_text: str, 
                entities_pairs: List[tuple], 
                guidelines: str = None, 
                batch_size: int = 100,
                initial_tlinks: List[TLink] = set(),
                ):
        if guidelines is None:
            if self.start_point:
                with open("data/guidelines/start_points_guidelines.txt", "r") as f:
                    guidelines = f.read()
            else:
                with open("data/guidelines/tlinks_guidelines.txt", "r") as f:
                    guidelines = f.read()
            
        print("Starting IterativeTLinkExtractor")

            
        all_entities = set()
        for pair in entities_pairs:
            all_entities.add(pair[0])
            all_entities.add(pair[1])
        tlinks_closure = TlinkClosure(entities=all_entities, tlinks=initial_tlinks, start_point=self.start_point, confidence_mode=self.confidence_mode, confidence_threshold=self.confidence_threshold)
        
        # Set calibrator if available
        if self.confidence_calibrator:
            print("Setting confidence calibrator")
            tlinks_closure.set_confidence_calibrator(self.confidence_calibrator)
            
        batch_number = 0
        overall_contradiction_counter = 0
        predictions_responses = dict()
        direct_predictions = dict()
        all_corrected_tlinks = dict()
        inferred_tlinks = dict()
        input_tokens = 0
        output_tokens = 0


        running_start_time = time.time()
        while len(tlinks_closure.unlabeled_pairs) > 0:
            batch_start_time = time.time()
            batch_number += 1
            print("="*100)
            print(f"Unlabeled pairs: {len(tlinks_closure.unlabeled_pairs)}")
            print(f"Batch number: {batch_number}")
            print("="*100)
            batch_predicted_tlinks = []

            batch_to_predict = tlinks_closure.get_next_batch(batch_size=batch_size, mode=self.batch_mode)
            formatted_batch_str = self._format_batch_for_llm(batch_to_predict, mode="classifier")


            # ====================== CLASSIFIER MODULE ======================
            print("Running classifier")
            print("="*100)
            input_string = f"{marked_text}\n{formatted_batch_str}\n{guidelines}"
            input_tokens += count_tokens(input_string)
            classifier_total_tokens = count_tokens(input_string)
            print(f"Classifier input tokens: {classifier_total_tokens}")

            start_time = time.time()
            try:
                prediction = self.classifier(marked_text=marked_text, entities_pairs=formatted_batch_str, guidelines=guidelines)
            except Exception as e:
                print(f"Error in classifier: {e}")
                if "AdapterParseError" in str(e) or "JSONDecodeError" in str(e):
                    print("Detected parsing error, likely due to malformed LM response. Creating fallback predictions.")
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
                result_data = parsed_results.get(string_key)
                if result_data:
                    relation = result_data.get('relationship_type')
                    explanation = result_data.get('explanation')
                    confidence_score = result_data.get('confidence_score')
                    if self.confidence_calibrator:
                        calibrated_confidence_score = tlinks_closure._calibrate_confidence(confidence_score)
                        if calibrated_confidence_score < self.confidence_threshold:
                            calibrated_confidence_score = max(1-calibrated_confidence_score, self.confidence_threshold)
                            relation = Relations.UNKNOWN_START_POINT.name if self.start_point else Relations.UNKNOWN.name
                            explanation = "Calibrated confidence score below threshold"                            
                        
                    relations_map = RELATION_STRING_TO_ENUM if not self.start_point else RELATION_STRING_TO_ENUM_START_POINT
                    if relation not in relations_map:
                        print(f"Warning: Invalid relation found for {string_key}: {relation}")
                        break
                    enum_relation = relations_map[relation]
                    tlink = TLink(ent1, ent2, enum_relation, explanation=explanation, confidence_score=confidence_score, calibrated_confidence_score=calibrated_confidence_score)
                    batch_predicted_tlinks.append(tlink)
                else:
                    print(f"Warning: No relation found for {string_key}")
    
            full_llm_response = self._get_full_llm_response()
            output_tokens += count_tokens(full_llm_response)
            for tlink in batch_predicted_tlinks:
                predictions_responses[(tlink.source.format_str(), tlink.target.format_str())] = full_llm_response
                direct_predictions[(tlink.source.format_str(), tlink.target.format_str())] = tlink
            tlinks_closure.reset_contradiction(mode="before")
            tlinks_closure.update_tlinks(batch_predicted_tlinks, mode="add", skip_contradiction=True)
            tlinks_closure.reset_contradiction(mode="after")

            contradiction_counter = 0
            while tlinks_closure.contradiction:
                contradiction_counter += 1
                corrected_tlinks = []
                possibly_wrong_tlinks = tlinks_closure.possible_contradiction_tlinks
                if len(possibly_wrong_tlinks) == 0: 
                    break
                print(f"Contradiction counter: {contradiction_counter}") # debug
                print("="*100)
                corrected_tlinks = tlinks_closure.solve_contradictions_ilp()
                tlinks_closure.reset_contradiction(mode="before")
                tlinks_closure.update_tlinks(corrected_tlinks, mode="contradiction_correction", skip_contradiction=True)
                tlinks_closure.reset_contradiction(mode="after", known_tlinks=corrected_tlinks)
                for tlink in corrected_tlinks:
                    all_corrected_tlinks[(tlink.source.format_str(), tlink.target.format_str())] = tlink
            overall_contradiction_counter += contradiction_counter
            batch_end_time = time.time()
            batch_time = batch_end_time - batch_start_time
            print(f"finished batch {batch_number} in {batch_time} seconds")

        # tlinks_closure.calibrate_all_tlinks()
        
        for tlink in tlinks_closure.all_tlinks.values():
            if (tlink.source.format_str(), tlink.target.format_str()) not in direct_predictions:
                inferred_tlinks[(tlink.source.format_str(), tlink.target.format_str())] = tlink
               
        running_end_time = time.time()

        run_data ={
            "direct_predictions": direct_predictions,
            "inferred_tlinks": inferred_tlinks,
            "all_corrected_tlinks": all_corrected_tlinks,
            "predictions_responses": predictions_responses,
            "contradiction_counter": overall_contradiction_counter,
            "number_of_iterations": batch_number,
            "running_time": running_end_time - running_start_time,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens
        }
        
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
                # Store the entire object, not just relationship_type
                parsed_results[f"({json_line['source_entity']}, {json_line['target_entity']})"] = json_line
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
    
    def __init__(self, start_point: bool = False, confidence_mode: bool = False, confidence_calibrator = None, apply_closure: bool = False):
        super().__init__()
        self.start_point = start_point
        signature = BatchStartPointClassificationSignature if start_point else BatchTLinkClassificationSignature
        self.classifier = dspy.ChainOfThought(signature)
        self.confidence_mode = confidence_mode
        self.confidence_calibrator = confidence_calibrator
        self.apply_closure = apply_closure    
    

    def _format_batch_for_llm(self, batch: List[Tuple]) -> str:
        if len(batch) == 0:
            return ""
        return "\n".join([f"{i+1}. ({p[0].format_str()}, {p[1].format_str()})" for i, p in enumerate(batch)])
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
        pairs_to_predict = entity_pairs
        predictions_responses = dict()
        if guidelines is None:
            with open("data/guidelines/tlinks_guidelines.txt", "r") as f:
                guidelines = f.read()

        
        while len(pairs_to_predict) > 0:

            # Format entity pairs for the LLM
            formatted_pairs = self._format_batch_for_llm(pairs_to_predict)
            
            try:
                prediction = self.classifier(
                    marked_text=marked_text,
                    entities_pairs=formatted_pairs,
                    guidelines=guidelines
                )
                
                if prediction is None or not hasattr(prediction, "temporal_relationships"):
                    print(f"Warning: No temporal_relationships in prediction: {prediction}")
                    continue
                
                # Parse the JSON Lines output
                parsed_results = self._parse_json_lines(prediction.temporal_relationships)
                
                # Convert to TLink objects
                copy_pairs_to_predict = pairs_to_predict.copy()
                for (ent1, ent2) in copy_pairs_to_predict:
                    string_key = f"({ent1.format_str()}, {ent2.format_str()})"
                    if string_key in parsed_results:
                        result_data = parsed_results[string_key]
                        relation_str = result_data.get('relationship_type')
                        explanation = result_data.get('explanation')
                        confidence_score = result_data.get('confidence_score')
                    else:
                        print(f"Warning: No relation found for {string_key}")
                        unpredicted_pairs.append((ent1, ent2))
                        continue
                    
                    # Validate relation
                    relations_map = RELATION_STRING_TO_ENUM if not self.start_point else RELATION_STRING_TO_ENUM_START_POINT
                    if relation_str not in relations_map:
                        print(f"Warning: Invalid relation '{relation_str}' for {string_key}")
                        unpredicted_pairs.append((ent1, ent2))
                        continue
                    
                    relation = relations_map[relation_str]
                    tlink = TLink(ent1, ent2, relation, explanation=explanation, confidence_score=confidence_score)
                    predicted_tlinks.append(tlink)
                    pairs_to_predict.remove((ent1, ent2))
                    predictions_responses[(ent1.format_str(), ent2.format_str())] = self._get_full_llm_response()
                
            
            except Exception as e:
                print(f"Error in BatchTLinkPredictor.forward: {e}")
                break
        if self.apply_closure:
            predicted_tlinks, corrected_tlinks = self._apply_closure(predicted_tlinks, entity_pairs)

        return predicted_tlinks, {"unpredicted_pairs": unpredicted_pairs, "predictions_responses": predictions_responses}

    def _apply_closure(self, tlinks: List[TLink], entity_pairs: List[tuple]) -> List[TLink]:
        all_entities = set()
        for pair in entity_pairs:
            all_entities.add(pair[0])
            all_entities.add(pair[1])

        tlinks_closure = TlinkClosure(entities=all_entities, tlinks=tlinks, start_point=self.start_point, confidence_mode=self.confidence_mode)
        if self.confidence_calibrator:
            tlinks_closure.set_confidence_calibrator(self.confidence_calibrator)
        tlinks_closure.reset_contradiction(mode="before")
        tlinks_closure.update_tlinks(tlinks, mode="add", skip_contradiction=True)
        tlinks_closure.reset_contradiction(mode="after")
        corrected_tlinks = []
        if tlinks_closure.contradiction:
            possibly_wrong_tlinks = tlinks_closure.possible_contradiction_tlinks
            if len(possibly_wrong_tlinks) == 0: 
                return tlinks
            corrected_tlinks = tlinks_closure.solve_contradictions_ilp()
            tlinks_closure.reset_contradiction(mode="before")
            tlinks_closure.update_tlinks(corrected_tlinks, mode="contradiction_correction", skip_contradiction=True)
            tlinks_closure.reset_contradiction(mode="after", known_tlinks=corrected_tlinks)
        return list(tlinks_closure.all_tlinks.values()), corrected_tlinks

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
                # Store the entire object, not just relationship_type
                parsed_results[f"({json_line['source_entity']}, {json_line['target_entity']})"] = json_line
            except json.JSONDecodeError:
                print(f"Warning: Failed to parse JSON object: {obj}")
                continue
            except KeyError:
                print(f"Warning: Missing key in JSON object: {obj}")
                continue
        return parsed_results


class BatchIsolationPredictor(dspy.Module):
    """
    Predictor for identifying isolated entities in a document.
    """
    def __init__(self):
        super().__init__()
        self.classifier = dspy.ChainOfThought(BatchIsolationClassificationSignature)

    def _format_batch_for_llm(self, batch: List) -> str:
        if len(batch) == 0:
            return ""
        return "\n".join([f"{i+1}. {e.format_str()}" for i, e in enumerate(batch)])
        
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
                # Key by entity string
                parsed_results[json_line['entity']] = json_line
            except json.JSONDecodeError:
                print(f"Warning: Failed to parse JSON object: {obj}")
                continue
            except KeyError:
                print(f"Warning: Missing key in JSON object: {obj}")
                continue
        return parsed_results

    def forward(self, marked_text: str, entities: List, guidelines: str = None, batch_size: int = 10):
        """
        Predict isolation status for a list of entities.
        """
        if not entities:
            return {}
            
        if guidelines is None:
             with open("data/guidelines/isolated_entity_guidelines.txt", "r") as f:
                guidelines = f.read()

        results = {}
        # Simple batching
        for i in range(0, len(entities), batch_size):
            batch = entities[i:i + batch_size]
            formatted_entities = self._format_batch_for_llm(batch)
            
            try:
                prediction = self.classifier(
                    marked_text=marked_text,
                    entities=formatted_entities,
                    guidelines=guidelines
                )
                
                parsed = self._parse_json_lines(prediction.isolation_classifications)
                results.update(parsed)
                
            except Exception as e:
                print(f"Error in BatchIsolationPredictor batch {i}: {e}")
                
        return results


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
    pass
