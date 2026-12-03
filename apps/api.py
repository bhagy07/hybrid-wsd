"""REST endpoint:  uvicorn apps.api:app --port 8000

    curl -s localhost:8000/disambiguate -H 'content-type: application/json' \
         -d '{"sentence": "काल ने उसका अंत कर दिया।", "model": "hybrid"}'

Set HYBRID_WSD_NO_TRANSFORMER=1 to serve the statistical model only (no torch download).
"""
import os
import sys
from pathlib import Path
from typing import Dict, List, Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hybrid_wsd import HybridWSD
from hybrid_wsd.integrations import expand_query, mt_sense_hints, route_intent

app = FastAPI(title="Hybrid WSD", version="1.0", description="Hybrid WSD for low-resource Indian languages")
_system: Optional[HybridWSD] = None


def system() -> HybridWSD:
    global _system
    if _system is None:
        _system = HybridWSD.build(os.environ.get("HYBRID_WSD_LANG", "hi"),
                                  use_transformer=os.environ.get("HYBRID_WSD_NO_TRANSFORMER") != "1",
                                  model_name=os.environ.get("HYBRID_WSD_MODEL") or None)
    return _system


class Req(BaseModel):
    sentence: str = Field(..., examples=["काल ने उसका अंत कर दिया।"])
    word: Optional[str] = None
    model: Literal["statistical", "transformer", "hybrid"] = "hybrid"
    w_stat: Optional[float] = Field(None, ge=0, le=1)


class Resp(BaseModel):
    word: str
    surface: str
    sense: str
    english: str
    confidence: float
    model: str
    scores: Dict[str, float]
    raw: Dict[str, Dict[str, float]]
    latency_ms: Dict[str, float]


@app.on_event("startup")
def _warm():
    system()


@app.get("/health")
def health():
    s = system()
    return {"status": "ok", "language": s.inv.language, "words": list(s.inv), "models": list(s.models),
            "weights": {"w_stat": s.w_stat, "w_tr": s.w_tr}, "temperature": s.temperature}


@app.get("/senses")
def senses():
    s = system()
    return {w: {l: {"english": x.english, "gloss": x.gloss} for l, x in e.senses.items()} for w, e in s.inv.words.items()}


def _predict(r: Req):
    s = system()
    if r.model == "transformer" and s.tr is None:
        raise HTTPException(400, "transformer not loaded")
    try:
        return s.disambiguate(r.sentence, r.word, r.model, w_stat=r.w_stat)
    except KeyError as e:
        raise HTTPException(422, str(e).strip("'\""))


@app.post("/disambiguate", response_model=Resp)
def disambiguate(r: Req):
    p = _predict(r)
    return Resp(word=p.word, surface=p.surface, sense=p.sense, english=p.english, confidence=p.confidence,
                model=p.model, scores=p.combined, raw=p.raw, latency_ms=p.latency_ms)


@app.post("/translate-hints")
def translate_hints(r: Req):
    return mt_sense_hints(system(), r.sentence, r.model)


@app.post("/intent")
def intent(r: Req):
    return route_intent(system(), r.sentence, model=r.model)


@app.post("/search-expand")
def search_expand(r: Req):
    return expand_query(system(), r.sentence, r.model)
