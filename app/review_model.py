"""Label each review sentence with an aspect and a sentiment."""
import re
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


@lru_cache
def _nlp():
    import spacy  # only needed for the word-vector experiment, not to run the app
    return spacy.load("en_core_web_md",
                      exclude=["tagger", "parser", "ner", "lemmatizer", "attribute_ruler"])


def sentence_vectors(texts):
    """Average the pretrained vectors of the words in each sentence. Similar words have
    similar vectors, so the model can handle words missing from its training data."""
    rows = []
    for text in texts:
        vectors = [t.vector / t.vector_norm for t in _nlp().make_doc(str(text))
                   if t.vector_norm and not t.is_punct]
        rows.append(np.mean(vectors, axis=0) if vectors else np.zeros(300))
    return np.array(rows)


def word_vectors():
    return FunctionTransformer(sentence_vectors)


def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)


def combined():
    return make_union(tfidf(), word_vectors())


class ReviewModel:
    def __init__(self, features=tfidf):
        self.features = features

    def _classifier(self):
        return make_pipeline(self.features(), LogisticRegression(alpha=0.01, max_iter=2000))

    def fit(self, texts, aspects, sentiments):
        self.aspect = self._classifier().fit(texts, aspects)
        self.sentiment = self._classifier().fit(texts, sentiments)
        return self

    def predict(self, texts):
        return list(zip(self.aspect.predict(texts), (int(s) for s in self.sentiment.predict(texts))))

    def confidence(self, texts):
        """Chance that both labels are right, according to the model itself."""
        return self.aspect.predict_proba(texts).max(axis=1) * self.sentiment.predict_proba(texts).max(axis=1)


class KeywordModel:
    """Baseline: count hand-picked words. The ML model has to beat this."""
    ASPECT = {
        "pay": "salary salaries pay paid bonus compensation benefits money raise allowance income".split(),
        "growth": "learn learned training mentoring promotion career skills projects technology".split(),
        "balance": "hours overtime holidays remote balance workload weekends deadlines stress".split(),
        "culture": "colleagues culture management manager atmosphere people respect politics".split(),
    }
    NEGATIVE = set("no not never nothing nobody low poor bad worse worst terrible tiny rare long "
                   "difficult stuck outdated hostile tense rigid ignores unhappy".split())

    def predict(self, texts):
        out = []
        for t in texts:
            words = re.findall(r"[a-z]+", t.lower())
            aspect = max(self.ASPECT, key=lambda a: sum(w in self.ASPECT[a] for w in words))
            out.append((aspect, int(not self.NEGATIVE & set(words))))
        return out

    def confidence(self, texts):
        return [1.0] * len(texts)   # rules give no probabilities
