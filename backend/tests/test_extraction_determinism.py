"""Skill extraction must not depend on the interpreter's hash seed.

It used to: SkillNER broke score ties in set()-iteration order, and string
hashing is randomised per process, so the same resume could yield "jenkins" in
one process and "jenkins 2" in the next. The server refused to start unless
PYTHONHASHSEED=0. These tests pin the replacement -- an explicit tie-break --
so the requirement can't quietly become necessary again.

The first group is pure and fast (no spaCy, no vocabulary). The last test
spawns fresh interpreters under different hash seeds, which is the only way
to test this for real; it is marked ``skillner`` because each process loads
spaCy and the SkillNER database. Skip with: pytest -m "not skillner"
"""

import json
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.services import skillner_determinism
from app.services.skillner_determinism import deterministic_get_corpus, make_deterministic

BACKEND_DIR = Path(__file__).resolve().parents[1]

# Two candidates that tie on the same text span, as "Jenkins" does in practice.
FAKE_DB = {
    "KSJENKINS2": {"skill_len": 2, "skill_name": "Jenkins 2"},
    "KSJENKINS": {"skill_len": 1, "skill_name": "Jenkins"},
    "KSDOCKER": {"skill_len": 1, "skill_name": "Docker"},
}
FAKE_MATCHES = [
    {"skill_id": "KSJENKINS2_oneToken", "doc_node_id": [3]},
    {"skill_id": "KSJENKINS_fullUni", "doc_node_id": [3]},
    {"skill_id": "KSDOCKER_fullUni", "doc_node_id": [1]},
]
FAKE_TOKENS = ["tools", "docker", "and", "jenkins"]


def _utils():
    return SimpleNamespace(skills_db=FAKE_DB)


def test_rows_are_ordered_shortest_skill_first():
    _, look_up = deterministic_get_corpus(_utils(), FAKE_TOKENS, FAKE_MATCHES)

    # argmax() keeps the first of tied scores, so row order IS the tie-break:
    # the one-token "Jenkins" must come before the two-token "Jenkins 2".
    assert list(look_up.values()) == ["KSDOCKER_fullUni", "KSJENKINS_fullUni", "KSJENKINS2_oneToken"]


def test_row_order_does_not_depend_on_input_order():
    expected = deterministic_get_corpus(_utils(), FAKE_TOKENS, FAKE_MATCHES)

    rng = random.Random(0)
    for _ in range(20):
        shuffled = FAKE_MATCHES[:]
        rng.shuffle(shuffled)
        corpus, look_up = deterministic_get_corpus(_utils(), FAKE_TOKENS, shuffled)
        assert look_up == expected[1]
        assert (corpus == expected[0]).all()


def test_corpus_rows_mark_the_tokens_each_skill_matched():
    corpus, look_up = deterministic_get_corpus(_utils(), FAKE_TOKENS, FAKE_MATCHES)
    rows = {look_up[i]: corpus[i].tolist() for i in look_up}

    assert rows["KSDOCKER_fullUni"] == [0, 1, 0, 0]
    assert rows["KSJENKINS_fullUni"] == [0, 0, 0, 1]
    assert rows["KSJENKINS2_oneToken"] == [0, 0, 0, 1]


def test_patch_is_applied_to_the_instance():
    extractor = SimpleNamespace(utils=_utils())
    make_deterministic(extractor)

    _, look_up = extractor.utils.get_corpus(FAKE_TOKENS, FAKE_MATCHES)
    assert look_up[1] == "KSJENKINS_fullUni"


def test_patch_refuses_an_unverified_skillner_version(monkeypatch):
    # The replacement is a copy of 1.0.3's get_corpus(). On any other version
    # it must fail loudly rather than silently swap in stale library code.
    monkeypatch.setattr(skillner_determinism, "version", lambda _name: "1.0.4")

    with pytest.raises(RuntimeError, match="1.0.4"):
        make_deterministic(SimpleNamespace(utils=_utils()))


# ---------------------------------------------------------------------------
# The real thing: fresh processes, different hash seeds
# ---------------------------------------------------------------------------

# Both texts flipped between processes before the fix (measured over 8 seeds:
# 4 distinct outputs each).
TEXTS = [
    "Tools: Git, Docker, Kubernetes, Jenkins, Microsoft Visual Studio, VS Code, Postman",
    "Project manager with strong communication, stakeholder management, risk assessment "
    "and budgeting skills. Experience with Agile, Scrum, Jira, Confluence, Microsoft Excel.",
]

CHILD = (
    "import json, sys\n"
    "from app.services.skill_extractor import extract_skills_with_skillner\n"
    "texts = json.loads(sys.argv[1])\n"
    "print('RESULT:' + json.dumps([extract_skills_with_skillner(t) for t in texts]))\n"
)


def _extract_under_seed(seed: int) -> list:
    completed = subprocess.run(
        [sys.executable, "-c", CHILD, json.dumps(TEXTS)],
        cwd=BACKEND_DIR,
        env={**os.environ, "PYTHONHASHSEED": str(seed)},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=900,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    line = next(l for l in reversed(completed.stdout.splitlines()) if l.startswith("RESULT:"))
    return json.loads(line[len("RESULT:"):])


@pytest.mark.skillner
def test_extraction_is_identical_under_different_hash_seeds():
    results = {seed: _extract_under_seed(seed) for seed in (1, 2, 3)}

    # Identical including order: list order becomes OTT cost-matrix row order.
    assert results[1] == results[2] == results[3]

    tools_skills = {entry["skill"] for entry in results[1][0]}
    assert "jenkins" in tools_skills
    assert "jenkins 2" not in tools_skills
