"""Layer 4 - Hybrid ensemble with weighted normalisation.

    score_combined(sense) = w_stat * norm(score_stat) + w_tr * norm(score_tr)

Normalisation matters: raw TF-IDF cosines live around 0.0-0.4 while mBERT
cosines are squeezed into ~0.85-0.99, so blending raw scores is meaningless.

``norm="softmax"`` (default) turns each model's scores into a probability
distribution ``softmax(score / T_model)``. The temperature ``T_model`` is
*calibrated without any labelled test data*: we run leave-one-out over the
sense-inventory examples and set T to the model's median top-1/top-2 score
margin, so a "typical" decision from either model carries similar confidence.
A model that is unusually sure (large margin) then contributes more.

``norm="minmax"`` is provided for comparison; note that with two senses it
reduces every model to a hard 0/1 vote, so the higher weight always wins.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .inventory import SenseInventory, find_target, normalize

NORMS = ("softmax", "minmax", "sum")


def normalise(scores: Dict[str, float], method: str = "softmax", temperature: float = 1.0) -> Dict[str, float]:
    labels = list(scores)
    v = np.array([scores[l] for l in labels], dtype=float)
    if method == "softmax":
        z = (v - v.max()) / max(temperature, 1e-9)
        p = np.exp(z)
        p /= p.sum()
    elif method == "minmax":
        rng = v.max() - v.min()
        p = (v - v.min()) / rng if rng > 0 else np.full_like(v, 1.0 / len(v))
    elif method == "sum":
        v = np.clip(v, 0, None)
        p = v / v.sum() if v.sum() > 0 else np.full_like(v, 1.0 / len(v))
    else:
        raise ValueError(method)
    return dict(zip(labels, p.tolist()))


@dataclass
class Prediction:
    word: str
    surface: str
    sentence: str
    sense: str
    english: str
    model: str
    combined: Dict[str, float]
    raw: Dict[str, Dict[str, float]] = field(default_factory=dict)
    normalised: Dict[str, Dict[str, float]] = field(default_factory=dict)
    latency_ms: Dict[str, float] = field(default_factory=dict)
    span: Optional[tuple] = None

    @property
    def confidence(self) -> float:
        return self.combined[self.sense]

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["confidence"] = self.confidence
        return d


class HybridWSD:
    """Orchestrates the statistical and transformer models.

    ``transformer`` may be ``None`` (CPU-only / offline mode): the hybrid then
    degrades gracefully to the statistical model.
    """

    def __init__(self, inventory: SenseInventory, statistical, transformer=None,
                 w_stat: float = 0.4, w_tr: float = 0.6, norm: str = "softmax", calibrate: bool = True):
        self.inv = inventory
        self.stat = statistical
        self.tr = transformer
        self.set_weights(w_stat, w_tr)
        self.norm = norm
        self.temperature = {"statistical": 1.0, "transformer": 1.0}
        self.loo_accuracy: Dict[str, float] = {}
        if calibrate:
            self.calibrate()

    # ------------------------------------------------------------------ factory
    @classmethod
    def build(cls, lang: str = "hi", use_transformer: bool = True, model_name: Optional[str] = None,
              pooling: str = "both", **kw) -> "HybridWSD":
        from .statistical import StatisticalWSD

        inv = SenseInventory.load(lang)
        stat = StatisticalWSD(inv)
        tr = None
        if use_transformer:
            from .transformer import DEFAULT_MODEL, TransformerWSD

            tr = TransformerWSD(inv, model_name=model_name or DEFAULT_MODEL, pooling=pooling)
        return cls(inv, stat, tr, **kw)

    def set_weights(self, w_stat: float, w_tr: Optional[float] = None):
        w_tr = 1.0 - w_stat if w_tr is None else w_tr
        total = w_stat + w_tr
        if total <= 0:
            raise ValueError("weights must not both be zero")
        self.w_stat, self.w_tr = w_stat / total, w_tr / total

    @property
    def models(self) -> Dict[str, object]:
        return {m.name: m for m in (self.stat, self.tr) if m is not None}

    # ------------------------------------------------------------------ calibration
    def calibrate(self):
        """Leave-one-out over inventory examples -> per-model temperature + LOO accuracy."""
        for name, model in self.models.items():
            margins, correct, n = [], 0, 0
            for lemma, entry in self.inv.words.items():
                for label, sense in entry.senses.items():
                    for i, ex in enumerate(sense.examples):
                        s = model.score(ex, lemma, exclude=(label, i))
                        v = sorted(s.values(), reverse=True)
                        margins.append(v[0] - v[1] if len(v) > 1 else v[0])
                        correct += max(s, key=s.get) == label
                        n += 1
            self.temperature[name] = float(np.median(margins)) or 1.0
            self.loo_accuracy[name] = correct / max(n, 1)
        return self.temperature

    # ------------------------------------------------------------------ inference
    def disambiguate(self, sentence: str, word: Optional[str] = None, model: str = "hybrid",
                     w_stat: Optional[float] = None) -> Prediction:
        """model: ``statistical`` | ``transformer`` | ``hybrid``.

        ``w_stat`` overrides the stored weight for this call only (``w_tr = 1 - w_stat``).
        """
        ws = self.w_stat if w_stat is None else float(w_stat)
        wt = self.w_tr if w_stat is None else 1.0 - ws
        sentence = normalize(sentence)
        hit = find_target(sentence, self.inv, word)
        if hit is None:
            raise KeyError(f"None of the inventory words {list(self.inv)} found in: {sentence!r}"
                           if word is None else f"'{word}' not found in sentence: {sentence!r}")
        lemma, surface = hit[0], hit[1]
        if model == "transformer" and self.tr is None:
            raise RuntimeError("Transformer model not loaded")
        wanted = list(self.models) if model == "hybrid" else [model]

        raw, normed, lat = {}, {}, {}
        for name in wanted:
            t0 = time.perf_counter()
            raw[name] = self.models[name].score(sentence, lemma)
            lat[name] = (time.perf_counter() - t0) * 1000
            normed[name] = normalise(raw[name], self.norm, self.temperature.get(name, 1.0))

        if model == "hybrid" and len(normed) == 2:
            combined = {l: ws * normed["statistical"][l] + wt * normed["transformer"][l]
                        for l in normed["statistical"]}
            lat["hybrid"] = sum(lat.values())
        else:
            combined = normed[wanted[0]]
        best = max(combined, key=combined.get)
        return Prediction(word=lemma, surface=surface, sentence=sentence, sense=best,
                          english=self.inv[lemma].senses[best].english, model=model, combined=combined,
                          raw=raw, normalised=normed, latency_ms=lat, span=(hit[2], hit[3]))

    def predict(self, sentence: str, word: Optional[str] = None, model: str = "hybrid") -> str:
        return self.disambiguate(sentence, word, model).sense

    def disambiguate_all(self, sentence: str, model: str = "hybrid") -> List[Prediction]:
        """Disambiguate every inventory word occurring in the sentence."""
        from .inventory import tokenize

        seen, out = set(), []
        for tok, _, _ in tokenize(normalize(sentence)):
            lemma = self.inv.lemma_of(tok)
            if lemma and lemma not in seen:
                seen.add(lemma)
                out.append(self.disambiguate(sentence, lemma, model))
        return out
