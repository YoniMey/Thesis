import os
import requests
from dspy import LM
import time
import json

class OpenRouterClient(LM):
    """A custom DSPy LM client for full compatibility with OpenRouter.ai."""

    ALLOWED_PARAMS = {
        "temperature", "max_tokens", "top_p", "frequency_penalty",
        "presence_penalty", "n", "stop", "stream", "user", "provider",
        "response_format", "tool_choice", "tools"
    }
    
    def __init__(self, model: str, api_key: str = None, base_url: str = "https://openrouter.ai/api/v1", temperature=0.7, max_tokens=1024, **kwargs):
        """
        Initializes the OpenRouterClient.

        Args:
            model (str): The model name as specified by OpenRouter (e.g., 'anthropic/claude-3.5-sonnet').
            api_key (str, optional): Your OpenRouter API key. Defaults to OPENROUTER_API_KEY env var.
            base_url (str, optional): The base URL for the OpenRouter API.
            **kwargs: Additional default parameters to pass to the API on every call,
                      including the 'provider' object or 'extra_headers'.
        """
        super().__init__(model)
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OpenRouter API key not provided or found in environment variables.")
            
        self.base_url = base_url
        self.provider = "openai"  # Maintain compatibility with DSPy's internal tooling
        self.history = []
        
        # Set default parameters for every request
        self.kwargs = dict(temperature=temperature, max_tokens=max_tokens, **kwargs)

    def basic_request(self, messages: list, max_retries: int = 3, retry_delay: float = 1.0, **kwargs):
        """Sends a raw request to the OpenRouter API with retry logic."""
        
        # Merge class-level kwargs with call-level kwargs
        # Start with default kwargs and update with call-specific ones
        merged_kwargs = self.kwargs.copy()
        merged_kwargs.update(kwargs)
        
        # Sanitize the final kwargs to only include allowed API parameters
        sanitized_kwargs = {k: v for k, v in merged_kwargs.items() if k in self.ALLOWED_PARAMS}

        extra_headers = merged_kwargs.get("extra_headers", {})
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **extra_headers
        }
        
        # Construct the JSON payload
        data = {
            "model": self.model,
            "messages": messages,
            **sanitized_kwargs
        }
        
        last_exception = None
        
        for attempt in range(max_retries + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=data,
                    timeout=60  # Add timeout to prevent hanging
                )
                response.raise_for_status()
                
                # Check if response content is empty or not JSON
                if not response.content:
                    raise ValueError("Empty response from API")
                
                try:
                    response_data = response.json()
                    
                    # Validate response structure
                    if not isinstance(response_data, dict):
                        raise ValueError(f"Invalid response format: expected dict, got {type(response_data)}")
                    
                    if "choices" not in response_data:
                        raise ValueError("Response missing 'choices' field")
                    
                    if not response_data["choices"]:
                        raise ValueError("Response has empty 'choices' array")
                    
                    # Check if the first choice has the expected structure
                    first_choice = response_data["choices"][0]
                    if "message" not in first_choice:
                        raise ValueError("Response choice missing 'message' field")
                    
                    if "content" not in first_choice["message"]:
                        raise ValueError("Response message missing 'content' field")
                    
                    # Success - return the validated response
                    break
                    
                except (ValueError, KeyError) as json_error:
                    print(f"JSON decode/validation error on attempt {attempt + 1}: {json_error}")
                    print(f"Response status: {response.status_code}")
                    print(f"Response headers: {dict(response.headers)}")
                    print(f"Response content (first 1000 chars): {response.text[:1000]}")
                    
                    if attempt == max_retries:
                        raise requests.exceptions.JSONDecodeError(
                            f"Failed to decode/validate JSON response after {max_retries + 1} attempts: {json_error}",
                            response.text,
                            0
                        )
                    else:
                        last_exception = json_error
                        
            except (requests.exceptions.RequestException, ValueError) as e:
                print(f"Request failed on attempt {attempt + 1}: {e}")
                if hasattr(e, 'response') and e.response is not None:
                    print(f"Response status: {e.response.status_code}")
                    print(f"Response body: {e.response.text}")
                
                last_exception = e
                
                if attempt == max_retries:
                    print(f"All {max_retries + 1} attempts failed. Raising last exception.")
                    raise
                else:
                    print(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
        entry = {
            "prompt": messages[-1]['content'],
            "response": response_data,
            "kwargs": sanitized_kwargs
        }
        super().update_history(entry)
        
        return response_data

    def __call__(self, prompt: str = None, **kwargs):
        """
        The main entry point for a DSPy module call.
        It now handles both string prompts and pre-formatted 'messages' lists.
        """
        # DSPy modules like Predict pass a 'messages' list in kwargs.
        if "messages" in kwargs:
            messages = kwargs.pop("messages")
        # Direct calls like lm("question") will use the 'prompt' argument.
        elif prompt is not None:
            messages = [{"role": "user", "content": prompt}]
        else:
            raise ValueError("Either 'prompt' or 'messages' must be provided.")

        # Extract retry parameters if provided
        max_retries = kwargs.pop("max_retries", 3)
        retry_delay = kwargs.pop("retry_delay", 1.0)
        
        response_data = self.basic_request(messages=messages, max_retries=max_retries, retry_delay=retry_delay, **kwargs)
        completions = [choice["message"]["content"] if choice else None for choice in response_data.get("choices", [])]
        return completions

# --- Usage Example ---
# import dspy

# # Ensure your OPENROUTER_API_KEY is set as an environment variable
# # os.environ = "sk-or-..."

# # Instantiate the custom client with provider routing and custom headers
# open_router_lm = OpenRouterClient(
#     model="anthropic/claude-3.5-sonnet",
#     provider={"order": ["anthropic", "google"]},  # This is now handled correctly
#     extra_headers={
#         "HTTP-Referer": "https://my-dspy-app.com",
#         "X-Title": "My DSPy Application"
#     }
# )

# # Configure DSPy to use the custom client globally
# dspy.configure(lm=open_router_lm)

# # Use any DSPy module as usual
# class BasicQA(dspy.Signature):
#     """Answer questions with short factoid answers."""
#     question = dspy.InputField()
#     answer = dspy.OutputField(desc="often between 1 and 5 words")

# generate_answer = dspy.Predict(BasicQA)
# prediction = generate_answer(question="What is the tallest mountain on Earth?")

# print(prediction.answer)