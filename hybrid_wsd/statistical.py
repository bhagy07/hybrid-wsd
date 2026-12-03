"""Layer 2 - Statistical WSD: simplified Lesk with TF-IDF character n-grams.

Each sense gets a *signature* = gloss + synonyms + example sentences. The context
sentence and signatures are embedded with a TF-IDF vectoriser over character
n-grams (2-4, word-boundary aware), which is robust to Indic morphology
(e.g. ``फलों``/``फल``, ``सोने``/``सोना``) and to inconsistent Unicode tokenisation.

The ambiguous word itself is masked out of both sides so the similarity measures
*context* overlap only (otherwise every sense matches on the target's n-grams).

No training, no GPU, ~1 ms per sentence.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .inventory import SenseInventory, find_target, normalize

Exclude = Optional[Tuple[str, int]]  # (sense_label, example_index) for leave-one-out


class StatisticalWSD:
    name = "statistical"

    def __init__(self, inventory: SenseInventory, ngram_range=(2, 4), aggregation: str = "max",
                 mask_target: bool = True, sublinear_tf: bool = True):
        """
        aggregation:
          ``signature`` - cosine with the concatenated sense signature (classic Lesk)
          ``max``       - max cosine over individual gloss/example sentences (default:
                          best leave-one-out accuracy on the inventory, 0.69 vs 0.65)
          ``mean``      - mean of signature and max scores
        """
        if aggregation not in {"signature", "max", "mean"}:
            raise ValueError(aggregation)
        self.inv = inventory
        self.aggregation = aggregation
        self.mask_target = mask_target
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range,
                                          sublinear_tf=sublinear_tf, min_df=1)
        self._fit()

    # ------------------------------------------------------------------ fitting
    def _mask(self, text: str, lemma: str) -> str:
        if not self.mask_target:
            return text
        forms = sorted(set(self.inv[lemma].forms + [lemma]), key=len, reverse=True)
        pattern = r"(?<![\wऀ-෿])(" + "|".join(map(re.escape, forms)) + r")(?![\wऀ-෿])"
        return re.sub(pattern, " ", text)

    def _sense_texts(self, lemma: str, label: str) -> List[str]:
        s = self.inv[lemma].senses[label]
        texts = [s.gloss] if s.gloss else []
        if s.synonyms:
            texts.append(" ".join(s.synonyms))
        return [self._mask(t, lemma) for t in texts]

    def _fit(self):
        corpus = []  # every sense text of every word, with that word masked
        for lemma, entry in self.inv.words.items():
            for label, sense in entry.senses.items():
                corpus += self._sense_texts(lemma, label) + [self._mask(x, lemma) for x in sense.examples]
        self.vectorizer.fit(corpus)
        self._sig: Dict[str, Dict[str, np.ndarray]] = {}
        self._ex: Dict[str, Dict[str, np.ndarray]] = {}
        for lemma, entry in self.inv.words.items():
            self._sig[lemma], self._ex[lemma] = {}, {}
            for label, sense in entry.senses.items():
                fixed = self._sense_texts(lemma, label)
                examples = [self._mask(x, lemma) for x in sense.examples]
                self._sig[lemma][label] = self.vectorizer.transform([" ".join(fixed + examples)])
                self._ex[lemma][label] = self.vectorizer.transform(fixed + examples)

    # ------------------------------------------------------------------ scoring
    def score(self, sentence: str, word: Optional[str] = None, exclude: Exclude = None) -> Dict[str, float]:
        """Raw cosine similarity per sense (higher = more likely)."""
        sentence = normalize(sentence)
        hit = find_target(sentence, self.inv, word)
        lemma = hit[0] if hit else normalize(word or "")
        if lemma not in self.inv:
            raise KeyError(f"No inventory word found in sentence: {sentence!r}")
        ctx = self.vectorizer.transform([self._mask(sentence, lemma)])
        entry = self.inv[lemma]
        out = {}
        for label, sense in entry.senses.items():
            sig, ex = self._sig[lemma][label], self._ex[lemma][label]
            if exclude and exclude[0] == label:  # leave-one-out: drop one example
                n_fixed = ex.shape[0] - len(sense.examples)
                keep = [i for i in range(ex.shape[0]) if i != n_fixed + exclude[1]]
                ex = ex[keep]
                texts = self._sense_texts(lemma, label) + [
                    self._mask(x, lemma) for i, x in enumerate(sense.examples) if i != exclude[1]]
                sig = self.vectorizer.transform([" ".join(texts)])
            s_sig = float(cosine_similarity(ctx, sig)[0, 0])
            s_max = float(cosine_similarity(ctx, ex).max())
            out[label] = {"signature": s_sig, "max": s_max, "mean": (s_sig + s_max) / 2}[self.aggregation]
        return out

    def predict(self, sentence: str, word: Optional[str] = None) -> str:
        scores = self.score(sentence, word)
        return max(scores, key=scores.get)

    def explain(self, sentence: str, word: Optional[str] = None, top_k: int = 8) -> Dict[str, List[str]]:
        """Top shared character n-grams between context and each sense signature."""
        hit = find_target(sentence, self.inv, word)
        lemma = hit[0] if hit else normalize(word)
        ctx = self.vectorizer.transform([self._mask(normalize(sentence), lemma)])
        vocab = np.array(self.vectorizer.get_feature_names_out())
        out = {}
        for label, sig in self._sig[lemma].items():
            contrib = ctx.multiply(sig).toarray()[0]
            idx = [i for i in contrib.argsort()[::-1][:top_k] if contrib[i] > 0]
            out[label] = [vocab[i].strip() for i in idx]
        return out
