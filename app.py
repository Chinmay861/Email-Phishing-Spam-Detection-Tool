"""
app.py — CLI to analyze an .eml email file
"""

import argparse
import json
from detector import EmailDetector


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eml", help="path to .eml file", required=True)
    parser.add_argument("--model", help="path to spam model (pkl)", default=None)
    args = parser.parse_args()

    with open(args.eml, "r", errors="ignore") as f:
        eml_text = f.read()

    detector = EmailDetector(spam_model_path=args.model)
    result = detector.analyze(eml_text)

    print(json.dumps(result, indent=2))
