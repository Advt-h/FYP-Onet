"""Startup preloading and the one-time SkillNER load.

PRELOAD_MODELS loads every model during startup so the first request after a
restart (on Hugging Face, after the Space wakes) doesn't wait for it. The
SkillNER load itself is locked: it changes the process-wide working
directory, and two threads loading at once could leave the process in the
wrong directory (audit #21).
"""

import os
import threading
import time

from fastapi.testclient import TestClient

from app.services import skillner_matcher


def test_preload_runs_at_startup_only_when_enabled(monkeypatch):
    import app.main as main

    calls = []
    monkeypatch.setattr(main, "run_migrations", lambda: None)
    monkeypatch.setattr(main, "preload_models", lambda: calls.append("preload"))

    monkeypatch.setattr(main.settings, "PRELOAD_MODELS", False)
    with TestClient(main.app):
        pass
    assert calls == []

    monkeypatch.setattr(main.settings, "PRELOAD_MODELS", True)
    with TestClient(main.app):
        pass
    assert calls == ["preload"]


def test_skillner_loads_once_and_restores_the_working_directory_under_concurrency(monkeypatch, tmp_path):
    loads = []

    def slow_load():
        # The real load's shape: change directory, take a while, change back.
        with skillner_matcher._temporary_cwd(tmp_path):
            loads.append(threading.get_ident())
            time.sleep(0.05)
        return ("extractor", "db")

    monkeypatch.setattr(skillner_matcher, "_load_skill_extractor", slow_load)
    monkeypatch.setattr(skillner_matcher, "_skill_extractor", None)

    original_cwd = os.getcwd()
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(skillner_matcher._get_skill_extractor()))
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(loads) == 1, "the extractor was loaded more than once"
    assert results == [("extractor", "db")] * 8
    assert os.getcwd() == original_cwd
