import pytest
from fastapi.testclient import TestClient

from app import db
from app.build import build
from app.generate import companies_and_reviews, training_sentences
from app.recommend import find_skills, rank
from app.review_model import split_sentences


@pytest.fixture(scope="session")
def path(tmp_path_factory):
    p = tmp_path_factory.mktemp("db") / "test.db"
    build(p)
    return p


@pytest.fixture
def client(path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", path)
    from app.main import app
    return TestClient(app)


def company(name, skills, score):
    aspects = ["pay", "growth", "balance", "culture"]
    return {"id": 1, "name": name, "role": "AI Engineer", "location": "Tokyo", "skills": skills,
            "scores": dict.fromkeys(aspects, score), "mentions": dict.fromkeys(aspects, 9)}


def test_skills_match_whole_words_only():
    assert find_skills("JavaScript, MySQL and c++") == {"C++"}
    assert find_skills("Python, Next.js. Also SQL") == {"Python", "Next.js", "SQL"}


def test_weights_change_the_ranking():
    a, b = company("Skilled", ["Python"], 0.2), company("Pleasant", ["Ruby"], 0.9)
    assert rank([a, b], "Python", {"skills": 5, "pay": 1})[0]["name"] == "Skilled"
    assert rank([a, b], "Python", {"skills": 1, "pay": 5})[0]["name"] == "Pleasant"


def test_company_reviews_never_reuse_training_sentences():
    seen = {row[0] for row in training_sentences()}
    _, reviews = companies_and_reviews()
    assert not seen & {s for r in reviews for s in split_sentences(r["text"])}


def test_score_view_smooths_small_samples(path):
    conn = db.connect(path)
    for r in conn.execute("SELECT * FROM company_scores"):
        positive = conn.execute("SELECT SUM(sentiment) FROM sentences WHERE company_id=? AND aspect=?",
                                (r["company_id"], r["aspect"])).fetchone()[0]
        assert r["score"] == pytest.approx((positive + 2) / (r["mentions"] + 4))
    conn.close()


def test_recommend_filters_sorts_and_quotes_real_reviews(client, path):
    body = client.post("/recommend", json={"resume": "Python SQL", "location": "Tokyo", "limit": 20}).json()
    results = body["results"]
    assert body["skills_found"] == ["Python", "SQL"]
    assert results and all(r["location"] == "Tokyo" for r in results)
    assert [r["match"] for r in results] == sorted((r["match"] for r in results), reverse=True)
    conn = db.connect(path)
    for r in results:
        assert sum(r["contributions"].values()) == pytest.approx(r["match"])
        for part in (r["reason"], r["concern"]):
            for q in part["quotes"] if part else []:
                assert conn.execute("SELECT 1 FROM reviews WHERE company_id=? AND instr(text, ?)",
                                    (r["id"], q)).fetchone()
    conn.close()


def test_bad_input_is_rejected(client):
    zero = dict.fromkeys(["skills", "pay", "growth", "balance", "culture"], 0)
    assert client.post("/recommend", json={"resume": "", "weights": zero}).status_code == 422
    assert client.post("/recommend", json={"resume": "", "weights": {"pay": 9}}).status_code == 422


def test_stats_match_the_generated_data(client):
    companies, reviews = companies_and_reviews()
    stats = client.get("/stats").json()
    assert (stats["companies"], stats["reviews"]) == (len(companies), len(reviews))


def test_a_country_includes_all_its_cities(client):
    results = client.post("/recommend", json={"resume": "", "location": "Germany", "limit": 20}).json()["results"]
    assert {r["location"] for r in results} <= {"Berlin", "Munich", "Hamburg", "Frankfurt"}
    assert len({r["location"] for r in results}) > 1


def test_every_city_has_companies(client):
    for cities in client.get("/locations").json().values():
        for city in cities:
            assert client.post("/recommend", json={"resume": "", "location": city}).json()["results"]