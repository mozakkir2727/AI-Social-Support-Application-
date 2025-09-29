import os
import requests
import json

DEFAULT_URL = os.getenv("LLM_API_URL", "http://localhost:11434/api/generate")
DEFAULT_MODEL = os.getenv("LLM_MODEL", "llama3")

class LLMClient:
    def __init__(self, api_url: str = None, model: str = None):
        self.api_url = api_url or DEFAULT_URL
        self.model = model or DEFAULT_MODEL

    def generate(self, prompt: str, max_tokens: int | None = None,
                 temperature: float = 0.0, stream: bool = False, **kwargs) -> str:
        """
        Backwards-compatible wrapper for calling an Ollama-like /api/generate endpoint.

        - Accepts `max_tokens` (mapped to Ollama's `options.num_predict`).
        - Accepts `temperature`, `stream` and additional `options` via kwargs.
        - If stream==False it returns a string (full response).
        - If stream==True it collects streaming lines (best-effort).
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": bool(stream),
            "options": {"temperature": float(temperature)}
        }

        # map legacy max_tokens -> num_predict
        if max_tokens is not None:
            try:
                payload["options"]["num_predict"] = int(max_tokens)
            except Exception:
                payload["options"]["num_predict"] = max_tokens

        # allow callers to pass extra options via kwargs (e.g. options={"top_k":5})
        if "options" in kwargs and isinstance(kwargs["options"], dict):
            payload["options"].update(kwargs["options"])

        try:
            resp = requests.post(self.api_url, json=payload, timeout=120, stream=stream)
            resp.raise_for_status()
        except requests.RequestException as e:
            # bubble up with more context or return a safe string
            raise

        # Non-streaming: return response text / json field
        if not stream:
            data = resp.json()
            if isinstance(data, dict):
                # Ollama: {"response": "..."} when stream=False
                if "response" in data:
                    return data["response"]
                if "text" in data:
                    return data["text"]
                if "generated_text" in data:
                    return data["generated_text"]
                # fallback: pretty-print json
                return json.dumps(data, indent=2)
            return str(data)

        # Streaming mode: iterate lines and collect "response" fragments
        text_parts = []
        try:
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw:
                    continue
                # each line may be JSON (Ollama streaming) or plain text
                try:
                    obj = json.loads(raw)
                    if isinstance(obj, dict):
                        # Ollama streaming can send {"response": "..."} chunks
                        if "response" in obj:
                            text_parts.append(obj["response"])
                        elif "text" in obj:
                            text_parts.append(obj["text"])
                except json.JSONDecodeError:
                    # raw text fallback
                    text_parts.append(raw)
        except Exception:
            # if streaming fails, fallback to whole body
            try:
                return resp.text
            except Exception:
                return ""

        return "".join(text_parts)

