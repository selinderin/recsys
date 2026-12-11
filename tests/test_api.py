import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["docs"] == "/docs"


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["users"] == 6040
    assert body["movies"] == 3706
    assert "HSTU" in body["models"]


def test_models_list(client):
    names = client.get("/models").json()["models"]
    for name in ["Popular", "Trending", "GenrePopular", "WatchedNext", "ContentBased", "ItemKNN", "UserKNN",
                 "PureSVD", "Hybrid", "HSTU"]:
        assert name in names


def test_movie_lookup(client):
    body = client.get("/movies/1").json()
    assert body["title"] == "Toy Story (1995)"
    assert "Animation" in body["genres"]


def test_unknown_movie(client):
    assert client.get("/movies/999999").status_code == 404


@pytest.mark.parametrize("model", ["Popular", "Trending", "GenrePopular", "WatchedNext", "ContentBased", "ItemKNN",
                                   "UserKNN", "PureSVD", "Hybrid", "HSTU"])
def test_recommend_every_model(client, model):
    r = client.get("/recommend/1", params={"model": model, "k": 10})
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) == 10
    assert len({i["movie_id"] for i in items}) == 10


def test_recommend_excludes_seen(client):
    seen = {1193, 661, 914, 3408, 2355, 1197, 1287, 2804, 594, 919}
    items = client.get("/recommend/1", params={"model": "HSTU", "k": 50}).json()["items"]
    assert not seen & {i["movie_id"] for i in items}


def test_recommend_scores_sorted(client):
    items = client.get("/recommend/10", params={"model": "HSTU", "k": 20}).json()["items"]
    scores = [i["score"] for i in items]
    assert scores == sorted(scores, reverse=True)


def test_recommend_unknown_user(client):
    assert client.get("/recommend/999999").status_code == 404


def test_recommend_unknown_model(client):
    assert client.get("/recommend/1", params={"model": "Nope"}).status_code == 404


def test_recommend_bad_k(client):
    assert client.get("/recommend/1", params={"k": 0}).status_code == 422


def test_history_recommendation(client):
    r = client.post("/recommend/history", json={"movie_ids": [1, 2355, 3114], "model": "HSTU", "k": 5})
    assert r.status_code == 200
    ids = {i["movie_id"] for i in r.json()["items"]}
    assert len(ids) == 5
    assert not ids & {1, 2355, 3114}


def test_history_empty_rejected(client):
    assert client.post("/recommend/history", json={"movie_ids": []}).status_code == 422


def test_history_unknown_movie(client):
    assert client.post("/recommend/history", json={"movie_ids": [999999]}).status_code == 404


def test_cold_start(client):
    items = client.post("/recommend/cold-start", json={"genres": ["Horror"], "k": 5}).json()["items"]
    assert len(items) == 5
    assert all("Horror" in i["genres"] for i in items)


def test_cold_start_bad_genre(client):
    assert client.post("/recommend/cold-start", json={"genres": ["Cooking"]}).status_code == 422


def test_similar(client):
    items = client.get("/similar/1", params={"k": 5}).json()["items"]
    assert len(items) == 5
    assert 1 not in {i["movie_id"] for i in items}


def test_watched_next(client):
    items = client.get("/watched-next/260", params={"k": 5}).json()["items"]
    assert len(items) == 5


def test_popular_and_genre(client):
    top = client.get("/popular", params={"k": 3}).json()["items"]
    assert top[0]["title"] == "American Beauty (1999)"
    comedy = client.get("/popular", params={"genre": "Comedy", "k": 5}).json()["items"]
    assert all("Comedy" in i["genres"] for i in comedy)


def test_trending(client):
    assert len(client.get("/popular", params={"trending": True, "k": 5}).json()["items"]) == 5


def test_feedback_and_monitoring(client):
    client.get("/recommend/5", params={"model": "Hybrid"})
    assert client.post("/feedback", json={"user_id": 5, "movie_id": 1, "model": "Hybrid", "event": "click"}).status_code == 200
    report = client.get("/monitoring").json()
    assert report["requests"] > 0
    assert report["models"]["Hybrid"]["clicks"] >= 1
    assert 0 < report["models"]["Hybrid"]["ctr"] <= 1
    assert report["latency_ms"]["p95"] >= report["latency_ms"]["p50"]


def test_feedback_bad_event(client):
    r = client.post("/feedback", json={"user_id": 5, "movie_id": 1, "model": "HSTU", "event": "like"})
    assert r.status_code == 422
