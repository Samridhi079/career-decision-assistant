"""SQLite storage. Company scores are computed in SQL, by the company_scores view."""
import os
import sqlite3
from pathlib import Path

DB_PATH = Path(os.environ.get("CAREER_DB", Path(__file__).parent.parent / "data" / "career.db"))

SCHEMA = """
CREATE TABLE companies (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, role TEXT NOT NULL, location TEXT NOT NULL
);
CREATE TABLE company_skills (
  company_id INTEGER NOT NULL REFERENCES companies(id), skill TEXT NOT NULL,
  PRIMARY KEY (company_id, skill)
);
CREATE TABLE reviews (
  id INTEGER PRIMARY KEY, company_id INTEGER NOT NULL REFERENCES companies(id),
  stars INTEGER NOT NULL CHECK (stars BETWEEN 1 AND 5), text TEXT NOT NULL
);
CREATE TABLE sentences (
  id INTEGER PRIMARY KEY, review_id INTEGER NOT NULL REFERENCES reviews(id),
  company_id INTEGER NOT NULL REFERENCES companies(id), text TEXT NOT NULL,
  aspect TEXT NOT NULL, sentiment INTEGER NOT NULL CHECK (sentiment IN (0, 1)),
  confidence REAL NOT NULL
);
CREATE INDEX idx_sentences ON sentences (company_id, aspect, sentiment);

-- Smoothed share of positive mentions. Adding 2 positive and 2 negative "virtual" mentions
-- stops a company with one glowing sentence from scoring a perfect 1.0.
CREATE VIEW company_scores AS
SELECT company_id, aspect, COUNT(*) AS mentions, (SUM(sentiment) + 2.0) / (COUNT(*) + 4.0) AS score
FROM sentences GROUP BY company_id, aspect;
"""


def connect(path=None):
    conn = sqlite3.connect(path or DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn
