"""CERTIFICATION_MODEL=off skips the certification model (memory escape hatch
for small hosts such as Streamlit Community Cloud)."""

from app.services import certification_extractor


def test_switched_off_returns_no_certifications_without_loading_the_model(monkeypatch):
    def fail_if_loaded():
        raise AssertionError("the certification model was loaded while switched off")

    monkeypatch.setenv("CERTIFICATION_MODEL", "off")
    monkeypatch.setattr(certification_extractor, "_get_model", fail_if_loaded)

    assert certification_extractor.extract_certifications("AWS Certified Solutions Architect") == []


def test_on_by_default(monkeypatch):
    monkeypatch.delenv("CERTIFICATION_MODEL", raising=False)
    assert certification_extractor.certification_model_enabled() is True
