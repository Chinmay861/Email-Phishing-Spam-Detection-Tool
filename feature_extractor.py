"""
feature_extractor.py — extract useful info from raw email text
"""

from bs4 import BeautifulSoup
import re
from typing import Dict, Any

URL_REGEX = re.compile(r"https?://[\w./?=&%#-]+", re.IGNORECASE)


def extract_basic(eml_text: str) -> Dict[str, Any]:
    parts = eml_text.split("\n\n", 1)
    headers = parts[0] if parts else ""
    body = parts[1] if len(parts) > 1 else ""

    soup = BeautifulSoup(body, "html.parser")
    text_body = soup.get_text(separator=" ", strip=True)
    links = URL_REGEX.findall(body)

    suspicious = []
    if "attachment" in headers.lower():
        suspicious.append("has-attachment")

    return {
        "headers": headers,
        "body": text_body,
        "raw_body": body,
        "links": links,
        "suspicious_tags": suspicious,
    }
