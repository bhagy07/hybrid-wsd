"""Layer 3 - Transformer WSD with multilingual BERT contextual embeddings.

Each sense is represented by the centroid of the contextual embeddings of its
example sentences (+ gloss for sentence pooling). A new sentence is embedded the
same way and scored by cosine similarity to each sense centroid.

pooling:
  ``mean``   - mean-pooled last hidden state over the whole sentence (as in the proposal)
  ``target`` - mean of the sub-word vectors of the ambiguous word only (classic
               contextual-embedding WSD; usually sharper because the vector is
               *the word in context* rather than the sentence topic)
  ``both``   - average of the two cosine scores

Swap ``model_name`` for ``google/muril-base-cased`` or ``ai4bharat/indic-bert``.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

from .inventory import SenseInventory, find_target, normalize

DEFAULT_MODEL = "bert-base-multilingual-cased"
CACHE_DIR = Path(os.environ.get("HYBRID_WSD_CACHE", Path(__file__).resolve().parent.parent / ".cache"))


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class TransformerWSD:
    name = "transformer"

    def __init__(self, inventory: SenseInventory, model_name: str = DEFAULT_MODEL, pooling: str = "both",
                 layers: Sequence[int] = (-4, -3, -2, -1), device: Optional[str] = None,
                 use_disk_cache: bool = True):
        if pooling not in {"mean", "target", "both"}:
            raise ValueError(pooling)
        self.inv = inventory
        self.model_name = model_name
        self.pooling = pooling
        self.layers = tuple(layers)
        self.device = device or _device()
        # transformers 4.57 emits a spurious "incorrect regex pattern (Mistral)" warning for
        # BERT-family tokenizers; it does not apply here, so silence logging while loading.
        verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        finally:
            hf_logging.set_verbosity(verbosity)
        if not self.tokenizer.is_fast:
            raise RuntimeError("A fast tokenizer is required for target-word offsets.")
        self.model = AutoModel.from_pretrained(model_name, output_hidden_states=True).to(self.device).eval()
        self._mem: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._disk = CACHE_DIR / f"emb_{model_name.replace('/', '__')}_{'_'.join(map(str, self.layers))}.npz"
        if use_disk_cache and self._disk.exists():
            z = np.load(self._disk, allow_pickle=False)
            for k, m, t in zip(z["keys"], z["mean"], z["target"]):
                self._mem[str(k)] = (m, t)
        self.use_disk_cache = use_disk_cache
        self._fit()

    # ------------------------------------------------------------------ embedding
    @staticmethod
    def _key(sentence: str, span: Optional[Tuple[int, int]]) -> str:
        return hashlib.sha1(f"{sentence}|{span}".encode()).hexdigest()

    @torch.no_grad()
    def embed(self, sentences: List[str], spans: List[Optional[Tuple[int, int]]], batch_size: int = 16
              ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (sentence_mean_vectors, target_word_vectors), L2-normalised."""
        keys = [self._key(s, sp) for s, sp in zip(sentences, spans)]
        todo = [i for i, k in enumerate(keys) if k not in self._mem]
        for b in range(0, len(todo), batch_size):
            idx = todo[b:b + batch_size]
            enc = self.tokenizer([sentences[i] for i in idx], return_tensors="pt", padding=True,
                                 truncation=True, max_length=128, return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping")
            out = self.model(**{k: v.to(self.device) for k, v in enc.items()})
            last = out.last_hidden_state
            multi = torch.stack([out.hidden_states[l] for l in self.layers]).mean(0)
            mask = enc["attention_mask"].to(self.device).unsqueeze(-1).float()
            special = enc["input_ids"].to(self.device).unsqueeze(-1)
            content = mask * (special != self.tokenizer.cls_token_id) * (special != self.tokenizer.sep_token_id)
            sent_vec = (last * content).sum(1) / content.sum(1).clamp(min=1)
            for row, i in enumerate(idx):
                span = spans[i]
                tv = None
                if span is not None:
                    sel = [t for t, (a, b_) in enumerate(offsets[row].tolist())
                           if b_ > a and a < span[1] and b_ > span[0]]
                    if sel:
                        tv = multi[row, sel].mean(0)
                if tv is None:  # target not found -> fall back to sentence vector
                    tv = sent_vec[row]
                m = torch.nn.functional.normalize(sent_vec[row], dim=0).cpu().numpy()
                t = torch.nn.functional.normalize(tv, dim=0).cpu().numpy()
                self._mem[keys[i]] = (m, t)
        mean = np.stack([self._mem[k][0] for k in keys])
        target = np.stack([self._mem[k][1] for k in keys])
        return mean, target

    def save_cache(self):
        if not self.use_disk_cache or not self._mem:
            return
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        keys = list(self._mem)
        np.savez(self._disk, keys=np.array(keys), mean=np.stack([self._mem[k][0] for k in keys]),
                 target=np.stack([self._mem[k][1] for k in keys]))

    # ------------------------------------------------------------------ fitting
    def _fit(self):
        """Embed all inventory examples once; store per-example vectors for LOO."""
        self._ex_mean: Dict[str, Dict[str, np.ndarray]] = {}
        self._ex_target: Dict[str, Dict[str, np.ndarray]] = {}
        self._gloss_mean: Dict[str, Dict[str, np.ndarray]] = {}
        for lemma, entry in self.inv.words.items():
            self._ex_mean[lemma], self._ex_target[lemma], self._gloss_mean[lemma] = {}, {}, {}
            for label, sense in entry.senses.items():
                spans = []
                for x in sense.examples:
                    hit = find_target(x, self.inv, lemma)
                    spans.append((hit[2], hit[3]) if hit else None)
                m, t = self.embed(sense.examples, spans)
                self._ex_mean[lemma][label], self._ex_target[lemma][label] = m, t
                if sense.gloss:
                    self._gloss_mean[lemma][label] = self.embed([sense.gloss], [None])[0]
        self.save_cache()

    @staticmethod
    def _centroid(vectors: np.ndarray) -> np.ndarray:
        c = vectors.mean(0)
        return c / (np.linalg.norm(c) + 1e-12)

    # ------------------------------------------------------------------ scoring
    def score(self, sentence: str, word: Optional[str] = None, exclude=None) -> Dict[str, float]:
        """Cosine similarity of the context to each sense centroid."""
        sentence = normalize(sentence)
        hit = find_target(sentence, self.inv, word)
        lemma = hit[0] if hit else normalize(word or "")
        if lemma not in self.inv:
            raise KeyError(f"No inventory word found in sentence: {sentence!r}")
        m, t = self.embed([sentence], [(hit[2], hit[3]) if hit else None])
        m, t = m[0], t[0]
        out = {}
        for label in self.inv[lemma].senses:
            em, et = self._ex_mean[lemma][label], self._ex_target[lemma][label]
            if exclude and exclude[0] == label:
                keep = [i for i in range(len(em)) if i != exclude[1]]
                em, et = em[keep], et[keep]
            g = self._gloss_mean[lemma].get(label)
            s_mean = float(self._centroid(np.vstack([em, g]) if g is not None else em) @ m)
            s_target = float(self._centroid(et) @ t)
            out[label] = {"mean": s_mean, "target": s_target, "both": (s_mean + s_target) / 2}[self.pooling]
        return out

    def predict(self, sentence: str, word: Optional[str] = None) -> str:
        scores = self.score(sentence, word)
        return max(scores, key=scores.get)
