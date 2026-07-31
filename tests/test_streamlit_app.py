import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py"
SPEC = importlib.util.spec_from_file_location("streamlit_app", MODULE_PATH)
streamlit_app = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(streamlit_app)


def test_normalize_cache_debug_value_converts_mixed_types_to_text():
    assert streamlit_app._normalize_cache_debug_value("abc") == "abc"
    assert streamlit_app._normalize_cache_debug_value(None) == "None"
    assert streamlit_app._normalize_cache_debug_value(7) == "7"
    assert streamlit_app._normalize_cache_debug_value(True) == "True"
