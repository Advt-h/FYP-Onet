import os
from functools import lru_cache

# The only entity label this module reads out of en_cv_info_extr's output --
# the model also tags ADDRESS/EDUCATION/EXPERIENCE/etc. (see its meta.json),
# but this project only asks it for certifications; every other label is
# ignored here.
CERTIFICATION_LABEL = "CERTIFICATION"


def certification_model_enabled() -> bool:
    """CERTIFICATION_MODEL=off skips this model entirely (certifications come
    back empty). A memory escape hatch for small hosts: it is a transformer
    model holding several hundred MB, and certifications don't feed the
    skill-gap score. On by default."""
    return os.environ.get("CERTIFICATION_MODEL", "on").strip().lower() not in ("off", "false", "0", "no")


@lru_cache
def _get_model():
    # Imported here, not at module level, so that with the model switched off
    # the package (and the transformer stack it pulls in) is never loaded.
    import en_cv_info_extr

    return en_cv_info_extr.load()


def extract_certifications(text: str) -> list[str]:
    """Runs en_cv_info_extr (spaCy transformer NER, HF: ychafiqui/en_cv_info_extr)
    over `text` and returns the CERTIFICATION-labeled spans as a flat,
    deduplicated list[str].

    This is the one deliberately non-deterministic component in the
    pipeline -- everything upstream of OTT scoring stays dictionary/rule
    based; certifications don't feed OTT and are lower-stakes. The model's
    own per-entity eval (its meta.json) puts CERTIFICATION specifically at
    P=0.556/R=0.50/F1=0.526 -- well below its headline ~F1 82 average across
    all 14 entity types -- so treat this as noisy until validated against
    real fixtures, not as an 82-F1-grade signal.

    The model has no ORG/DATE entity types, so it cannot separate issuer or
    date out of a certification span -- only the certification text itself
    is available, hence the plain list[str] return type rather than a
    structured cert object.
    """
    if not text.strip() or not certification_model_enabled():
        return []

    nlp = _get_model()
    doc = nlp(text)

    seen: set[str] = set()
    certifications: list[str] = []
    for ent in doc.ents:
        if ent.label_ != CERTIFICATION_LABEL:
            continue

        cleaned = " ".join(ent.text.split())
        if not cleaned:
            continue

        key = cleaned.lower()
        if key in seen:
            continue

        seen.add(key)
        certifications.append(cleaned)

    return certifications
