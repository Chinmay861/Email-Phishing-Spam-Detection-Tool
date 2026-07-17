"""
model_ollama.py — interface to local Ollama model for advanced analysis
"""

import requests
import json
import re
from typing import Dict, Any

# ✅ Correct API endpoint for current Ollama versions
OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.1"  # or 'mistral' if you installed that


def call_ollama(prompt: str, model: str = DEFAULT_MODEL, timeout: int = 60) -> str:
    """Call Ollama model with a prompt and return its text response."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,  # ensures complete JSON response
        "options": {"temperature": 0.3, "num_predict": 512}
    }

    # POST to /api/generate
    resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"Ollama API error {resp.status_code}: {resp.text}")

    data = resp.json()

    # Extract text response safely
    if isinstance(data, dict):
        if "response" in data:
            return data["response"]
        elif "text" in data:
            return data["text"]
        elif "output" in data:
            return data["output"]
    return str(data)


def classify_email_with_ollama(email_meta: Dict[str, Any], model: str = DEFAULT_MODEL) -> Dict[str, Any]:
    """Ask the Ollama model to classify an email for spam/malware/phishing."""
    prompt = f"""
You are an email security assistant. Given the following email metadata and content,
respond with a JSON object containing:
- verdict: one of ["clean", "spam", "phishing", "malware"]
- confidence: number between 0 and 1
- reasons: short list of reasons

Email metadata:
{email_meta}

Respond with ONLY JSON.
"""

    response = call_ollama(prompt, model=model)

    # Attempt to parse JSON from model output
    try:
        return json.loads(response)
    except Exception:
        match = re.search(r"\{.*\}", response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
        return {"verdict": "unknown", "raw": response}
