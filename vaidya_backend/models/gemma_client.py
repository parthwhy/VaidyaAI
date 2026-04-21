# models/gemma_client.py — Ollama API wrapper for Gemma 4
import requests
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT


class GemmaClient:
    """Thin wrapper around Ollama's REST API for Gemma 4 inference."""

    def __init__(self):
        self.base_url = OLLAMA_BASE_URL
        self.model = OLLAMA_MODEL
        self.timeout = OLLAMA_TIMEOUT

    def generate(self, prompt: str) -> str:
        """
        Send a prompt to Gemma via Ollama and return the response text.
        Raises RuntimeError on timeout or HTTP errors.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,   # Disable chain-of-thought — cuts latency by 3-5x on CPU
            "options": {
                "temperature": 0.1,   # Low temp for deterministic medical extraction
                "num_predict": 1024,
            },
        }
        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "").strip()
        except requests.exceptions.Timeout:
            raise RuntimeError(f"Gemma inference timed out after {self.timeout}s")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Ollama request failed: {e}")

    def is_loaded(self) -> bool:
        """
        Check if Ollama is running and the model is available.
        Used by GET /health endpoint.
        """
        try:
            resp = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5,
            )
            if resp.status_code != 200:
                return False
            models = resp.json().get("models", [])
            return any(self.model in m.get("name", "") for m in models)
        except Exception:
            return False
