"""Train the review model, label every review and write the database.
Run: python -m app.build"""
from . import db
from .generate import companies_and_reviews, training_sentences
from .review_model import ReviewModel, split_sentences, tfidf


def train(features=tfidf):
    texts, aspects, sentiments, _ = zip(*training_sentences())
    return ReviewModel(features).fit(texts, aspects, sentiments)


def build(path=None, model=None):
    path = path or db.DB_PATH
    model = model or train()
    companies, reviews = companies_and_reviews()
    path.unlink(missing_ok=True)
    conn = db.connect(path)
    conn.executescript(db.SCHEMA)
    for c in companies:
        conn.execute("INSERT INTO companies VALUES (?,?,?,?)",
                     (c["id"], c["name"], c["role"], c["location"]))
        conn.executemany("INSERT INTO company_skills VALUES (?,?)", [(c["id"], s) for s in c["skills"]])
    for rid, r in enumerate(reviews, 1):
        conn.execute("INSERT INTO reviews VALUES (?,?,?,?)", (rid, r["company_id"], r["stars"], r["text"]))
        sentences = split_sentences(r["text"])
        conn.executemany(
            "INSERT INTO sentences (review_id, company_id, text, aspect, sentiment, confidence)"
            " VALUES (?,?,?,?,?,?)",
            [(rid, r["company_id"], s, a, p, float(conf)) for s, (a, p), conf
             in zip(sentences, model.predict(sentences), model.confidence(sentences))])
    conn.commit()
    conn.close()
    return len(companies), len(reviews)


if __name__ == "__main__":
    print("Built database: %d companies, %d reviews" % build())
