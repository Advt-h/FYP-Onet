"""Every pipeline route requires a logged-in user.

/agent/run-pipeline used to be the exception (audit #01): anyone who could
reach the host could run the whole pipeline -- spaCy, CareerBERT, Sinkhorn,
LinkedIn scraping -- and spend the server's Groq quota without an account.

Importing the agent router pulls in the pipeline module (spaCy etc.), so this
lives in its own file rather than in the fast conftest client.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

PIPELINE_ROUTES = ["/agent/run-pipeline", "/agent/run-pipeline-cached", "/agent/run-pipeline-react"]
TINY_PDF = ("resume.pdf", b"%PDF-1.4\n%%EOF\n", "application/pdf")


@pytest.fixture()
def agent_client(db_session):
    from app.api.agent import router as agent_router
    from app.db.database import get_db

    app = FastAPI()
    app.include_router(agent_router)
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize("path", PIPELINE_ROUTES)
def test_pipeline_route_rejects_a_request_without_a_token(agent_client, path):
    response = agent_client.post(path, files={"file": TINY_PDF}, data={"target_role": "Software Developers"})
    assert response.status_code == 401


@pytest.mark.parametrize("path", PIPELINE_ROUTES)
def test_pipeline_route_rejects_a_forged_token(agent_client, path):
    response = agent_client.post(
        path,
        files={"file": TINY_PDF},
        data={"target_role": "Software Developers"},
        headers={"Authorization": "Bearer not-a-real-token"},
    )
    assert response.status_code == 401
