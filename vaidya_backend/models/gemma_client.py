# models/gemma_client.py — Ollama API wrapper for Gemma 4
import requests
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT

# Token budgets by call type:
# - CHUNK: JSON extraction only → fits in ~300-350 tokens → budget 400
# - END_SESSION: batch (complaint + all Hindi + full summary) → budget 700
NUM_PREDICT_CHUNK = 400
NUM_PREDICT_END_SESSION = 700


class GemmaClient:
    """Thin wrapper around Ollama's REST API for Gemma 4 inference."""

    def __init__(self):
        self.base_url = OLLAMA_BASE_URL
        self.model = OLLAMA_MODEL
        self.timeout = OLLAMA_TIMEOUT

    def generate(self, prompt: str, num_predict: int = NUM_PREDICT_CHUNK) -> str:
        """
        Send a prompt to Gemma via Ollama and return the response text.
        Raises RuntimeError on timeout or HTTP errors.

        Args:
            prompt:      The full prompt string.
            num_predict: Max tokens to generate. Use NUM_PREDICT_CHUNK for
                         per-chunk extraction (400), NUM_PREDICT_END_SESSION (700)
                         for the batch end-session call.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,   # Disable chain-of-thought — cuts latency by 3-5x on CPU
            "options": {
                "temperature": 0.1,   # Low temp for deterministic medical extraction
                "num_predict": num_predict,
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

    def gpu_info(self) -> dict:
        """
        Query Ollama for running model GPU vs CPU split.
        Returns dict with processor info, useful for /health diagnostics.
        """
        try:
            resp = requests.get(f"{self.base_url}/api/ps", timeout=5)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                for m in models:
                    if self.model in m.get("name", ""):
                        return {
                            "size_vram": m.get("size_vram", 0),
                            "processor": m.get("details", {}).get("families", ["cpu"])[0],
                        }
        except Exception:
            pass
        return {}
