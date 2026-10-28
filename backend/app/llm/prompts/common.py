import re


def escape_data(text: str, tag: str) -> str:
    """Stop data from closing (or reopening) its own tag and smuggling in instructions."""
    return re.sub(rf"<(/?{re.escape(tag)})", r"&lt;\1", text, flags=re.IGNORECASE)
