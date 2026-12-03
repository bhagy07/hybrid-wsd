"""Layer 1 - Sense inventory.

JSON layout (``data/<lang>/sense_inventory.json``)::

    {"language": "hi", "words": {
        "<word>": {"forms": [...surface forms...],
                   "senses": {"<label>": {"english": str, "gloss": str,
                                           "synonyms": [...], "examples": [...]}}}}}

Adding a language = adding ``data/<lang>/sense_inventory.json`` (same schema).
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Devanagari / Bengali / Tamil / Telugu / Kannada ... blocks are all inside U+0900-U+0DFF.
# Combining marks (matras, virama, nukta) are category M*, so \w alone splits words.
_TOKEN_RE = re.compile(r"[\wऀ-෿]+", re.UNICODE)


def normalize(text: str) -> str:
    """Unicode NFC + whitespace collapse (nukta/matra sequences vary between keyboards)."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def tokenize(text: str) -> List[Tuple[str, int, int]]:
    """Return (token, start, end) triples over the normalised text."""
    return [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


@dataclass
class Sense:
    label: str
    english: str
    gloss: str
    synonyms: List[str] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)


@dataclass
class WordEntry:
    lemma: str
    forms: List[str]
    senses: Dict[str, Sense]

    @property
    def labels(self) -> List[str]:
        return list(self.senses)


class SenseInventory:
    def __init__(self, words: Dict[str, WordEntry], language: str = "hi", language_name: str = ""):
        self.words = words
        self.language = language
        self.language_name = language_name or language
        self._form_index = {normalize(f): w for w, e in words.items() for f in e.forms + [w]}

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_dict(cls, d: dict) -> "SenseInventory":
        words = {}
        for lemma, w in d["words"].items():
            lemma = normalize(lemma)
            senses = {
                label: Sense(
                    label=label,
                    english=s.get("english", label),
                    gloss=normalize(s.get("gloss", "")),
                    synonyms=[normalize(x) for x in s.get("synonyms", [])],
                    examples=[normalize(x) for x in s["examples"]],
                )
                for label, s in w["senses"].items()
            }
            forms = [normalize(f) for f in w.get("forms", [lemma])]
            words[lemma] = WordEntry(lemma, forms, senses)
        return cls(words, d.get("language", "hi"), d.get("language_name", ""))

    @classmethod
    def load(cls, lang_or_path: str = "hi") -> "SenseInventory":
        p = Path(lang_or_path)
        if not p.exists():
            p = DATA_DIR / lang_or_path
        if p.is_dir():
            p = p / "sense_inventory.json"
        with open(p, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    # ------------------------------------------------------------------ access
    def __contains__(self, word: str) -> bool:
        return normalize(word) in self.words

    def __getitem__(self, word: str) -> WordEntry:
        return self.words[normalize(word)]

    def __iter__(self):
        return iter(self.words)

    def __len__(self) -> int:
        return len(self.words)

    def lemma_of(self, form: str) -> Optional[str]:
        return self._form_index.get(normalize(form))

    def all_documents(self) -> List[str]:
        docs = []
        for e in self.words.values():
            for s in e.senses.values():
                docs.append(s.gloss)
                docs.extend(s.examples)
        return [d for d in docs if d]


def find_target(sentence: str, inventory: SenseInventory, word: Optional[str] = None
                ) -> Optional[Tuple[str, str, int, int]]:
    """Locate the ambiguous word in ``sentence``.

    Returns ``(lemma, surface_form, char_start, char_end)`` w.r.t. ``normalize(sentence)``,
    or ``None``. If ``word`` is given only that lemma's forms are searched; otherwise the
    first inventory word found in the sentence is returned.
    """
    sentence = normalize(sentence)
    wanted = normalize(word) if word else None
    for tok, s, e in tokenize(sentence):
        lemma = inventory.lemma_of(tok)
        if lemma and (wanted is None or lemma == wanted):
            return lemma, tok, s, e
    if wanted and wanted in inventory:  # fall back to substring match (e.g. glued suffixes)
        for f in sorted(inventory[wanted].forms + [wanted], key=len, reverse=True):
            i = sentence.find(f)
            if i >= 0:
                return wanted, f, i, i + len(f)
    return None


def load_labelled(path) -> List[dict]:
    """Load a ``[{"word", "sense", "sentence"}, ...]`` evaluation file."""
    with open(path, encoding="utf-8") as fh:
        rows = json.load(fh)
    for r in rows:
        r["word"] = normalize(r["word"])
        r["sentence"] = normalize(r["sentence"])
    return rows
