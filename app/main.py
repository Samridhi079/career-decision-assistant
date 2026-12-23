"""Web API and page. Run: uvicorn app.main:app --reload"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import db
from .generate import LOCATIONS
from .recommend import explain, find_skills, load_companies, rank

app = FastAPI(title="Career decision assistant")
Weight = Field(default=3, ge=0, le=5)


class Weights(BaseModel):
    skills: int = Weight
    pay: int = Weight
    growth: int = Weight
    balance: int = Weight
    culture: int = Weight


class Request(BaseModel):
    resume: str = Field(max_length=20_000)
    weights: Weights = Weights()
    location: str | None = None
    limit: int = Field(default=5, ge=1, le=20)


@app.get("/")
def page():
    return FileResponse(Path(__file__).parent.parent / "static" / "index.html")


@app.get("/locations")
def locations():
    return LOCATIONS

@app.get("/stats")
def stats():
    conn = db.connect()
    try:
        return {name: conn.execute(query).fetchone()[0] for name, query in {
            "companies": "SELECT COUNT(*) FROM companies",
            "locations": "SELECT COUNT(DISTINCT location) FROM companies",
            "reviews": "SELECT COUNT(*) FROM reviews",
            "sentences": "SELECT COUNT(*) FROM sentences",
        }.items()}
    finally:
        conn.close()


@app.post("/recommend")
def recommend(req: Request):
    weights = req.weights.model_dump()
    conn = db.connect()
    try:
        ranked = rank(load_companies(conn), req.resume, weights, req.location)[:req.limit]
        return {"skills_found": sorted(find_skills(req.resume)),
                "results": [explain(conn, r, weights) for r in ranked]}
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        conn.close()
