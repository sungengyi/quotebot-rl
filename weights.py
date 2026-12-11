"""Per-emoji reward weights, loaded from emoji_weights.json (see crawl_reactions.py)."""
import json
import os

DEFAULT = float(os.getenv("DEFAULT_EMOJI_WEIGHT", "0.5"))   # emoji missing from the file
PATH = os.getenv("EMOJI_WEIGHTS", "emoji_weights.json")


def _load():
    if os.path.exists(PATH):
        with open(PATH, encoding="utf-8") as f:
            return {k: float(v) for k, v in json.load(f).items()}
    return {"👍": 1.0, "👎": -1.0}


WEIGHTS = _load()


def emoji_key(e):
    """Same keys as crawl_reactions.py: custom emoji by name, unicode by character."""
    if isinstance(e, str):
        return e.replace("️", "")
    if getattr(e, "id", None):
        return e.name
    return (e.name or "").replace("️", "")


def weight(e):
    return WEIGHTS.get(emoji_key(e), DEFAULT)
