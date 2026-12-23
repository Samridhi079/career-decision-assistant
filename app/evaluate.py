"""Measure the review model and the recommender against baselines.
Run: python -m app.evaluate"""
import csv
import random
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, KFold

from . import db
from .build import build, train
from .generate import companies_and_reviews, fill, students, training_sentences
from .phrases import ASPECTS, N_TRAIN, PHRASES
from .recommend import FACTORS, find_skills, load_companies, rank
from .review_model import KeywordModel, ReviewModel, combined, tfidf, word_vectors

CHALLENGE = Path(__file__).parent.parent / "data" / "challenge_set.csv"


def f1(truth, predicted):
    return tuple(f1_score([t[i] for t in truth], [p[i] for p in predicted], average="macro")
                 for i in (0, 1))


def cross_validate(features, splitter, grouped=False):
    rows = training_sentences()
    texts, aspects, sentiments, groups = map(np.array, zip(*rows))
    truth, predicted = [], []
    for tr, te in splitter.split(texts, aspects, groups if grouped else None):
        m = ReviewModel(features).fit(texts[tr], aspects[tr], sentiments[tr])
        predicted += m.predict(texts[te])
        truth += list(zip(aspects[te], sentiments[te].astype(int)))
    return f1(truth, predicted)


def challenge(model):
    rows = list(csv.DictReader(CHALLENGE.open()))
    return f1([(r["aspect"], int(r["sentiment"])) for r in rows], model.predict([r["text"] for r in rows]))


def demo_reviews(model):
    """The phrases company reviews are made of: not in training, but they share many words."""
    rng = random.Random(0)
    rows = [(fill(t, rng), label) for label, ts in PHRASES.items() for t in ts[N_TRAIN:]]
    return f1([label for _, label in rows], model.predict([t for t, _ in rows]))


def ndcg(order, gain, k=5):
    dcg = sum(gain[c] / np.log2(i + 2) for i, c in enumerate(order[:k]))
    best = sum(g / np.log2(i + 2) for i, g in enumerate(sorted(gain.values(), reverse=True)[:k]))
    return dcg / best


def recommender_scores():
    """Relevance = 1 for the 5 companies that are truly best for a student, using the
    hidden quality values. NDCG@5 then rewards finding them and ranking them high."""
    truth, reviews = companies_and_reviews()
    stars = {c["id"]: np.mean([r["stars"] for r in reviews if r["company_id"] == c["id"]]) for c in truth}
    scores = {m: [] for m in ["Random", "Average stars", "Skill match + stars", "This app, keyword rules",
                              "This app, TF-IDF", "This app, word vectors", "This app, both"]}
    rng = random.Random(3)
    with tempfile.TemporaryDirectory() as tmp:
        loaded = {}
        for name, model in [("keyword rules", KeywordModel()), ("TF-IDF", train(tfidf)),
                            ("word vectors", train(word_vectors)), ("both", train(combined))]:
            path = Path(tmp) / f"{name}.db"
            build(path, model)
            conn = db.connect(path)
            loaded[name] = load_companies(conn)
            conn.close()
    for s in students():
        w, mine = s["weights"], find_skills(s["resume"])
        skill = {c["id"]: len(mine & set(c["skills"])) / len(c["skills"]) for c in truth}
        utility = {c["id"]: w["skills"] * skill[c["id"]] + sum(w[a] * c["quality"][a] for a in ASPECTS)
                   for c in truth}
        top = set(sorted(utility, key=utility.get, reverse=True)[:5])
        gain = {c: float(c in top) for c in utility}
        ids = list(utility)
        share = w["skills"] / sum(w[f] for f in FACTORS)
        blend = {c: share * skill[c] + (1 - share) * (stars[c] - 1) / 4 for c in ids}
        orders = {
            "Random": rng.sample(ids, len(ids)),
            "Average stars": sorted(ids, key=stars.get, reverse=True),
            "Skill match + stars": sorted(ids, key=blend.get, reverse=True),
            **{f"This app, {n}": [r["id"] for r in rank(c, s["resume"], w)] for n, c in loaded.items()},
        }
        for m, o in orders.items():
            scores[m].append(ndcg(o, gain))
    return {m: float(np.mean(v)) for m, v in scores.items()}


if __name__ == "__main__":
    print("REVIEW MODEL (macro F1)                      aspect  sentiment")
    for name, result in [
        ("Random split (leaky, do not quote)",
         cross_validate(word_vectors, KFold(5, shuffle=True, random_state=0))),
        ("Unseen phrases: TF-IDF", cross_validate(tfidf, GroupKFold(5), grouped=True)),
        ("Unseen phrases: word vectors", cross_validate(word_vectors, GroupKFold(5), grouped=True)),
        ("Unseen phrases: both", cross_validate(combined, GroupKFold(5), grouped=True)),
        ("Demo review phrases: keyword rules", demo_reviews(KeywordModel())),
        ("Demo review phrases: TF-IDF", demo_reviews(train(tfidf))),
        ("Demo review phrases: word vectors", demo_reviews(train(word_vectors))),
        ("Demo review phrases: both", demo_reviews(train(combined))),
        ("Challenge set: keyword rules", challenge(KeywordModel())),
        ("Challenge set: TF-IDF", challenge(train(tfidf))),
        ("Challenge set: word vectors", challenge(train(word_vectors))),
        ("Challenge set: both", challenge(train(combined))),
    ]:
        print(f"{name:<45}{result[0]:.2f}    {result[1]:.2f}")
    print("\nRECOMMENDER                                  NDCG@5")
    for name, score in recommender_scores().items():
        print(f"{name:<45}{score:.2f}")
