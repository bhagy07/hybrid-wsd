"""Integration pathways: how a WSD decision plugs into downstream systems.

These are deliberately lightweight, dependency-free illustrations:

* ``mt_sense_hints``   - machine translation: produce sense-tagged glossary
                         constraints (``काल -> death``) for an MT engine that
                         supports terminology/glossary injection, or a gloss-annotated source.
* ``route_intent``     - chatbot: map the predicted sense to an intent.
* ``expand_query``     - search: sense-specific query expansion with synonyms,
                         so "सोने का भाव" retrieves gold-price pages, not sleep tips.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .hybrid import HybridWSD

# word:sense -> chatbot intent (example mapping; a real bot would own this table)
DEFAULT_INTENTS: Dict[str, str] = {
    "सोना:gold": "commodity_price", "सोना:sleep": "health_sleep",
    "फल:fruit": "grocery_order", "फल:result": "exam_results",
    "आम:mango": "grocery_order", "आम:common": "smalltalk",
    "काल:time": "history_info", "काल:death": "condolence_support",
    "उत्तर:answer": "qa_help", "उत्तर:north": "navigation",
    "हार:defeat": "sports_scores", "हार:necklace": "jewellery_shopping",
    "पत्र:letter": "postal_services", "पत्र:leaf": "gardening",
    "तीर:arrow": "archery_info", "तीर:shore": "travel_places",
}


def mt_sense_hints(system: HybridWSD, sentence: str, model: str = "hybrid") -> dict:
    """Return glossary constraints + an annotated source string for MT."""
    preds = system.disambiguate_all(sentence, model)
    annotated = sentence
    for p in sorted(preds, key=lambda p: p.span[0], reverse=True):
        s, e = p.span
        annotated = annotated[:e] + f" [{p.english.split('/')[0].strip()}]" + annotated[e:]
    return {
        "source": sentence,
        "glossary": {p.surface: p.english.split("/")[0].strip() for p in preds},
        "annotated_source": annotated,
        "senses": [(p.word, p.sense, round(p.confidence, 3)) for p in preds],
    }


def route_intent(system: HybridWSD, utterance: str, intents: Optional[Dict[str, str]] = None,
                 model: str = "hybrid", min_confidence: float = 0.55) -> dict:
    intents = intents or DEFAULT_INTENTS
    preds = system.disambiguate_all(utterance, model)
    if not preds:
        return {"intent": "fallback", "reason": "no ambiguous word"}
    p = max(preds, key=lambda x: x.confidence)
    if p.confidence < min_confidence:
        return {"intent": "clarify", "question": f"Did you mean '{p.word}' as " +
                " or ".join(s.english for s in system.inv[p.word].senses.values()) + "?",
                "confidence": p.confidence}
    return {"intent": intents.get(f"{p.word}:{p.sense}", "fallback"), "word": p.word, "sense": p.sense,
            "confidence": round(p.confidence, 3)}


def expand_query(system: HybridWSD, query: str, model: str = "hybrid", max_terms: int = 4) -> dict:
    preds = system.disambiguate_all(query, model)
    terms: List[str] = []
    negative: List[str] = []
    for p in preds:
        senses = system.inv[p.word].senses
        terms += senses[p.sense].synonyms[:max_terms]
        for label, s in senses.items():
            if label != p.sense:
                negative += [x for x in s.synonyms[:2] if x != p.word]
    return {"query": query, "expanded": query + (" " + " OR ".join(dict.fromkeys(terms)) if terms else ""),
            "boost_terms": list(dict.fromkeys(terms)), "downrank_terms": list(dict.fromkeys(negative)),
            "senses": [(p.word, p.sense) for p in preds]}
