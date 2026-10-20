"""Verify the embedding cache, and re-test the batching question.

Two jobs.

First, assert the invariants the cache actually relies on: encoding the same
skill twice gives the same vector, and the on-disk cache round-trips exactly.
These must pass.

Second, re-measure whether batched encoding matches single encoding on this
model. Batching was tried and reverted -- on lwolfrum2/careerbert-g it differs
by ~2.5e-6 per component, which is both large enough to reach a displayed
readiness digit and, more importantly, dependent on which skills happen to
share a batch, and therefore on cache state. That is reported here as INFO
rather than FAIL: it records the measurement behind the decision, and would
show it changing if the model or sentence-transformers version ever did.

    cd backend
    set PYTHONHASHSEED=0
    python scripts\\investigations\\verify_embedding_batching.py

A FAIL means the cache itself is unsound -- delete
data/artifacts/skill_embeddings/ and report it. Nonzero exit on failure, so
this is safe to wire into CI.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.embeddings import skill_cache  # noqa: E402
from app.embeddings.careerbert_loader import get_model  # noqa: E402

# A deliberately mixed sample: short and long names, punctuation, casing, and
# the vendor-qualified O*NET style that dominates the real vocabulary.
SAMPLE = [
    "python",
    "django",
    "c#",
    "amazon web services",
    "Structured Query Language",
    "Microsoft Excel",
    "kubernetes",
    "retrieval augmented generation",
    "Adobe Systems Adobe Photoshop",
    "git",
]

# Repeated single encodes must be bit-identical, not merely close -- the whole
# point of encoding one at a time is that the result never depends on context.
EXACT = 0.0


def check_single_encode_is_reproducible() -> bool:
    model = get_model()

    first = np.array([model.encode(name) for name in SAMPLE])
    second = np.array([model.encode(name) for name in reversed(SAMPLE)])[::-1]

    delta = float(np.max(np.abs(first - second)))
    ok = delta == EXACT

    print("1. single encoding is reproducible (and order-independent)")
    print(f"   max |delta| = {delta:.3e}")
    print(f"   -> {'PASS' if ok else 'FAIL'}\n")
    return ok


def check_disk_round_trip() -> bool:
    before = {name: skill_cache.get_skill_embedding(name).copy() for name in SAMPLE}
    skill_cache.persist_cache()

    skill_cache._skill_embedding_cache.clear()
    skill_cache._loaded_from_disk = False

    after = {name: skill_cache.get_skill_embedding(name) for name in SAMPLE}
    deltas = {name: float(np.max(np.abs(before[name] - after[name]))) for name in SAMPLE}
    worst = max(deltas, key=deltas.get)
    ok = deltas[worst] == EXACT

    print("2. disk round-trip")
    print(f"   cache file  = {skill_cache.CACHE_FILE}")
    print(f"   entries     = {len(skill_cache._skill_embedding_cache)}")
    print(f"   max |delta| = {deltas[worst]:.3e}  (worst: {worst!r})")
    print(f"   -> {'PASS' if ok else 'FAIL'}\n")
    return ok


def report_batching_delta() -> None:
    """INFO only -- the record of why encoding is not batched."""
    model = get_model()

    single = np.array([model.encode(name) for name in SAMPLE])
    batched = np.array(model.encode(SAMPLE))
    vs_single = np.max(np.abs(single - batched), axis=1)
    worst = int(np.argmax(vs_single))

    target = SAMPLE[0]
    alone = np.array(model.encode([target])[0])
    in_batch = np.array(model.encode(SAMPLE)[0])
    in_bigger = np.array(model.encode([target] + SAMPLE[1:] * 5)[0])
    composition = max(
        float(np.max(np.abs(alone - in_batch))),
        float(np.max(np.abs(alone - in_bigger))),
    )

    print("3. batching (INFO -- not used; this records why)")
    print(f"   batch vs single        max |delta| = {vs_single[worst]:.3e}  (worst: {SAMPLE[worst]!r})")
    print(f"   varies with batch mates max |delta| = {composition:.3e}  (skill: {target!r})")
    if composition == EXACT:
        print("   -> batching is exact on this model; it could be reconsidered for speed")
    else:
        print("   -> a vector depends on what shares its batch, so batching would make")
        print("      scores depend on cache state. Staying with one encode per skill.\n")


def main() -> int:
    print(f"model: {skill_cache.MODEL_NAME}")
    print(f"sample: {len(SAMPLE)} skills\n")

    results = [check_single_encode_is_reproducible(), check_disk_round_trip()]
    report_batching_delta()

    print("RESULT:", "PASS -- embedding cache is sound" if all(results) else "FAIL -- see above")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
