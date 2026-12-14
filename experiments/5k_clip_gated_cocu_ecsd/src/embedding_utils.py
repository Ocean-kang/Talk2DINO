"""Text collection and coverage checks for CLIP caption embeddings.

Keep the original caption string unchanged: it is both the CLIP input and the
lookup key used by the existing ECSD selector. The important invariant is that
*every* caption that can be selected (including the raw-only baseline pool) is
encoded before selection starts.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence


def _text_from_item(item, *, source: str) -> str:
    if isinstance(item, str):
        text = item
    elif isinstance(item, Mapping):
        text = item.get("text")
        if text is None:
            text = item.get("caption")
    else:
        raise TypeError(
            "{} item must be a string or mapping, got {}".format(
                source, type(item).__name__
            )
        )
    if not isinstance(text, str):
        raise ValueError("{} item has no string text/caption field: {!r}".format(source, item))
    if not text.strip():
        return ""
    # Deliberately do not strip/collapse whitespace. Existing ECSD code indexes
    # embeddings with candidate["text"], so preserve the exact source string.
    return text


def collect_embedding_texts(raw_captions, *candidate_groups: Iterable) -> list[str]:
    """Collect exact strings from raw captions and every selectable candidate pool.

    `raw_pool` is intentionally included separately from the augmented `pool`:
    the raw-only ECSD baseline is selected from raw_pool, and some of those
    captions may not be present in pool.
    """
    texts = set()
    for item in raw_captions or []:
        text = _text_from_item(item, source="raw caption")
        if text:
            texts.add(text)
    for group_index, group in enumerate(candidate_groups):
        for item in group or []:
            text = _text_from_item(item, source="candidate group {}".format(group_index))
            if text:
                texts.add(text)
    return sorted(texts)


def missing_embedding_texts(required_texts: Sequence[str], embeddings: Mapping) -> list[str]:
    """Return required exact text keys absent from an embedding mapping."""
    return [text for text in required_texts if text not in embeddings]


def validate_embedding_coverage(required_texts: Sequence[str], embeddings: Mapping, *, context: str) -> None:
    """Fail early with useful examples instead of a late, opaque KeyError."""
    missing = missing_embedding_texts(required_texts, embeddings)
    if missing:
        examples = "\n".join("  - {!r}".format(text) for text in missing[:10])
        raise RuntimeError(
            "CLIP text embedding coverage failure during {}: {} of {} required "
            "texts are missing. The candidate collector and encoder/cache keys "
            "must use the same exact strings. First missing texts:\n{}".format(
                context, len(missing), len(required_texts), examples
            )
        )
