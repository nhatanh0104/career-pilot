"""Text clean-up shared by every parser, so chunking and hashing see one consistent format."""

import hashlib
import re
import unicodedata

# Characters parsers emit as list bullets. \x7f and \uf0b7 are what pypdf returns for bullets
# drawn with fonts that have no proper Unicode map (common in Word/ReportLab PDF exports).
_BULLET = re.compile(r"^[-•▪●◦‣∙○■□\u2013\u2014*\x7f\uf0b7]\s+")
# Zero-width space/joiners, BOM and soft hyphen: invisible, but they split words for search.
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_SPACES = re.compile(r"\s+")
# A word broken across lines by PDF line wrapping ("deploy-\nment"). Lowercase on both sides
# only, so "Kubernetes-\nNative" or "2020-\n2022" keep their hyphen.
_HYPHENATED_WRAP = re.compile(r"([a-z])-\n([a-z])")
_BLANK_LINES = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Return `text` cleaned for chunking, embedding and hashing.

    - NFKC folds compatibility characters: ligatures ("ﬁ" → "fi"), non-breaking and other
      Unicode spaces → " ".
    - Every line is stripped and its inner whitespace collapsed (indentation is dropped;
      it carries no meaning for retrieval).
    - Leading bullet characters become "- ", the one bullet form the chunker understands.
    - Words hyphenated across a line break are joined.
    - At most one blank line separates paragraphs (blank lines mark paragraph boundaries).

    Idempotent: normalize_text(normalize_text(x)) == normalize_text(x).
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE.sub("", text)

    lines = []
    for line in text.split("\n"):
        line = line.strip()
        line = _BULLET.sub("- ", line)
        line = _CONTROL.sub("", line)
        lines.append(_SPACES.sub(" ", line).strip())
    text = "\n".join(lines)

    text = _HYPHENATED_WRAP.sub(r"\1\2", text)
    return _BLANK_LINES.sub("\n\n", text).strip()


def content_hash(text: str) -> str:
    """SHA-256 hex digest (64 chars) of the normalized text, used for re-upload dedup.

    Hashing the extracted text rather than the file bytes means re-exporting the same résumé
    (new timestamps/metadata, same words) counts as the same document.
    """
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()
