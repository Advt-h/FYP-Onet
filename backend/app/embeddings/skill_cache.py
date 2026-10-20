"""Skill -> embedding lookup, deduplicated in memory and persisted to disk.

The cost this removes is a cold cache on every restart. The vocabulary is
static and the model is deterministic, so the same few thousand vectors were
recomputed from scratch after each reload. They are now written to
backend/data/artifacts/skill_embeddings/, which backend/.gitignore already
excludes, and loaded on first use. After one warm run, a full catalog scoring
pass makes zero model calls.

Encoding stays ONE SKILL PER CALL, deliberately. Batching the misses into a
single encode() was tried and reverted -- measured on lwolfrum2/careerbert-g,
a vector encoded in a batch differs from the same vector encoded alone by up
to 2.5e-6 per component (about 20 float32 ULP; ordinary GEMM kernel variation,
not a bug). Two problems with that:

  * Propagated through cosine distance that is roughly sqrt(768) * 2e-6 ~ 5e-5
    per distance, above the 1e-5 precision readiness scores are reported at.
  * Worse, it is not reproducible. Which skills share a batch depends on which
    ones were already cached, which depends on request history -- so the same
    resume scored against the same role could differ run to run. This codebase
    refuses to start without a pinned hash seed for exactly this reason;
    reintroducing nondeterminism one layer down to save call overhead is a bad
    trade.

Re-check with scripts/investigations/verify_embedding_batching.py before
revisiting this.

The on-disk file is keyed by model name and silently ignored if it was written
by a different model, a different embedding dimension, or a corrupted write --
a stale vector is far worse than a recomputed one, since nothing downstream
would ever notice.
"""

import atexit
import logging
import os
import tempfile
from pathlib import Path

import numpy as np

from app.embeddings.careerbert_loader import MODEL_NAME, get_model

logger = logging.getLogger("app.embeddings.skill_cache")

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "artifacts" / "skill_embeddings"
CACHE_FILE = CACHE_DIR / f"{MODEL_NAME.replace('/', '__')}.npz"

_skill_embedding_cache: dict[str, np.ndarray] = {}
_loaded_from_disk = False
_unsaved_entries = 0


def _normalize(skill_name: str) -> str:
    return skill_name.strip().lower()


def _load_cache_from_disk() -> None:
    global _loaded_from_disk
    if _loaded_from_disk:
        return
    _loaded_from_disk = True  # set first: a failed load must not retry per call

    if not CACHE_FILE.exists():
        return

    try:
        with np.load(CACHE_FILE, allow_pickle=False) as stored:
            if str(stored["model_name"]) != MODEL_NAME:
                logger.info("skill_cache: ignoring cache written by a different model")
                return
            names = [str(name) for name in stored["names"]]
            vectors = stored["vectors"]
            if len(names) != len(vectors):
                logger.info("skill_cache: ignoring malformed cache (names/vectors length mismatch)")
                return
            for name, vector in zip(names, vectors):
                _skill_embedding_cache.setdefault(name, vector)
        logger.info("skill_cache: loaded %d embeddings from disk", len(_skill_embedding_cache))
    except Exception as exc:  # corrupt file, partial write, numpy version change
        logger.info("skill_cache: ignoring unreadable cache file (%s)", exc)


def persist_cache() -> None:
    """Write the in-memory cache to disk. Safe to call repeatedly; a no-op when
    nothing new has been encoded since the last write."""
    global _unsaved_entries
    if not _unsaved_entries or not _skill_embedding_cache:
        return

    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        names = sorted(_skill_embedding_cache)
        vectors = np.array([_skill_embedding_cache[name] for name in names])

        # Written to a temp file in the same directory and moved into place, so
        # a crash mid-write leaves the previous cache intact rather than a
        # truncated file the next run has to detect and discard.
        # Suffix ends in .npz on purpose: np.savez appends ".npz" to any path
        # that doesn't already end with it, which would leave the real file
        # somewhere other than where os.replace is looking.
        handle, temp_path = tempfile.mkstemp(dir=CACHE_DIR, suffix=".tmp.npz")
        os.close(handle)
        np.savez(temp_path, model_name=np.array(MODEL_NAME), names=np.array(names), vectors=vectors)
        os.replace(temp_path, CACHE_FILE)

        _unsaved_entries = 0
        logger.info("skill_cache: persisted %d embeddings", len(names))
    except Exception as exc:
        logger.info("skill_cache: could not persist cache (%s)", exc)


atexit.register(persist_cache)


def get_skill_embeddings(skill_names: list[str]) -> list[np.ndarray]:
    """Embeddings for `skill_names`, in the order given.

    Duplicates, and names differing only by case or whitespace, collapse to a
    single entry, so a repeated skill is never encoded twice. Each genuine miss
    is encoded on its own -- see the module docstring for why this is not
    batched. A miss is a one-time cost per skill for the life of the on-disk
    cache, not a per-request one.
    """
    global _unsaved_entries

    _load_cache_from_disk()

    normalized = [_normalize(name) for name in skill_names]
    # dict.fromkeys: de-duplicated and insertion-ordered, so the sequence of
    # encode() calls is reproducible rather than set-iteration dependent.
    missing = [name for name in dict.fromkeys(normalized) if name not in _skill_embedding_cache]

    for name in missing:
        _skill_embedding_cache[name] = get_model().encode(name)
    _unsaved_entries += len(missing)

    return [_skill_embedding_cache[name] for name in normalized]


def get_skill_embedding(skill_name: str) -> np.ndarray:
    """Single-skill lookup, kept as the name most call sites already use."""
    return get_skill_embeddings([skill_name])[0]


def get_profile_vector(skill_names: list[str]) -> np.ndarray:
    if not skill_names:
        return np.array([])

    return np.mean(get_skill_embeddings(skill_names), axis=0)
