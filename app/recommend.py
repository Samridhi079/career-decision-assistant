"""Rank companies: weighted average of skill match and review scores."""
import re

from .generate import LOCATIONS, SKILLS
from .phrases import ASPECTS

FACTORS = ["skills", *ASPECTS]
NEUTRAL = 0.5       # score used when nobody mentions an aspect
FEW_MENTIONS = 5


def find_skills(resume):
    """Whole-word match, so "JavaScript" does not count as "Java"."""
    return {s for s in SKILLS
            if re.search(r"(?<![\w+#])" + re.escape(s) + r"(?![\w+#])", resume, re.IGNORECASE)}


def load_companies(conn):
    companies = {r["id"]: {**dict(r), "skills": [], "scores": dict.fromkeys(ASPECTS, NEUTRAL),
                           "mentions": dict.fromkeys(ASPECTS, 0)}
                 for r in conn.execute("SELECT * FROM companies")}
    for r in conn.execute("SELECT * FROM company_skills ORDER BY skill"):
        companies[r["company_id"]]["skills"].append(r["skill"])
    for r in conn.execute("SELECT * FROM company_scores"):
        companies[r["company_id"]]["scores"][r["aspect"]] = r["score"]
        companies[r["company_id"]]["mentions"][r["aspect"]] = r["mentions"]
    return list(companies.values())


def rank(companies, resume, weights, location=None):
    total = sum(weights.get(f, 0) for f in FACTORS)
    if total <= 0:
        raise ValueError("At least one priority must be above zero.")
    mine = find_skills(resume)
    places = LOCATIONS.get(location, [location])   # a country means all of its cities
    results = []
    for c in companies:
        if location and c["location"] not in places:
            continue
        matched = [s for s in c["skills"] if s in mine]
        scores = {"skills": len(matched) / len(c["skills"]), **c["scores"]}
        parts = {f: weights.get(f, 0) * scores[f] / total for f in FACTORS}
        results.append({
            "id": c["id"], "name": c["name"], "role": c["role"], "location": c["location"],
            "match": sum(parts.values()), "scores": scores, "contributions": parts,
            "mentions": c["mentions"], "matched_skills": matched,
            "missing_skills": [s for s in c["skills"] if s not in mine],
        })
    return sorted(results, key=lambda r: (-r["match"], r["name"]))


def explain(conn, result, weights):
    """Attach the main reason, the main concern and real quotes for each."""
    cared = [a for a in ASPECTS if weights.get(a, 0) > 0]
    result["reason"] = result["concern"] = None

    def quotes(aspect, sentiment):
        return [r["text"] for r in conn.execute(
            "SELECT text FROM sentences WHERE company_id=? AND aspect=? AND sentiment=? "
            "GROUP BY text ORDER BY MAX(confidence) DESC, text LIMIT 2",
            (result["id"], aspect, sentiment))]

    good = [a for a in cared if result["scores"][a] > NEUTRAL]
    bad = [a for a in cared if result["scores"][a] < NEUTRAL]
    if good:
        a = max(good, key=lambda a: result["contributions"][a])
        result["reason"] = {"aspect": a, "quotes": quotes(a, 1)}
    if bad:
        a = max(bad, key=lambda a: weights[a] * (NEUTRAL - result["scores"][a]))
        result["concern"] = {"aspect": a, "quotes": quotes(a, 0)}
    result["low_evidence"] = [a for a in cared if result["mentions"][a] < FEW_MENTIONS]
    return result
