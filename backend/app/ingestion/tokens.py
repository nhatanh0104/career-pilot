import math

CHARS_PER_TOKEN = 4


def count_tokens(text: str) -> int:
    """Approximate token count: ~4 characters per token for English text.

    Deliberately not Voyage's real tokenizer: that needs a model download (network in CI,
    which breaks determinism), and the chunk limits (200-500 target, 600 max) are about
    retrieval quality, so a ±15% error doesn't matter. Swap the body here if that changes;
    callers only depend on this function.
    """
    return math.ceil(len(text) / CHARS_PER_TOKEN)
