"""
detector.py — combines ML spam model with Ollama analysis
"""

import joblib
from model_ollama import classify_email_with_ollama
from feature_extractor import extract_basic


class EmailDetector:
    def __init__(self, spam_model_path=None, ollama_model="llama3.1"):
        self.spam_pipe = None
        if spam_model_path:
            self.spam_pipe = joblib.load(spam_model_path)
        self.ollama_model = ollama_model

    def analyze(self, eml_text: str) -> dict:
        feats = extract_basic(eml_text)
        result = {"features": feats}

        # Classic ML spam detection
        if self.spam_pipe:
            score = self.spam_pipe.predict_proba([feats["body"]])[0, 1]
            result["spam_score"] = float(score)
            result["spam_label"] = "spam" if score > 0.5 else "ham"

        # Ollama LLM analysis
        meta = {
            "subject": feats["headers"].split("\n")[0] if feats["headers"] else "",
            "body_snippet": feats["body"][:200],
            "links": feats["links"][:10],
        }

        ollama_result = classify_email_with_ollama(meta, model=self.ollama_model)
        result["ollama"] = ollama_result

        # Merge both results for final policy
        policy = "clean"
        if result.get("spam_score", 0) > 0.9 or ollama_result.get("verdict") in ["phishing", "malware"]:
            policy = "quarantine"
        elif result.get("spam_score", 0) > 0.6 or ollama_result.get("verdict") == "spam":
            policy = "mark-spam"

        result["policy_action"] = policy
        return result
