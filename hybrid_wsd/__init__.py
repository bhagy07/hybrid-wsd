"""Hybrid Word Sense Disambiguation for low-resource Indian languages.

Layers
------
1. ``inventory``   - sense inventory (word -> sense -> gloss/examples)
2. ``statistical`` - simplified Lesk with TF-IDF character n-grams
3. ``transformer`` - mBERT (or MuRIL / IndicBERT) contextual embeddings
4. ``hybrid``      - calibrated, weight-blended ensemble of 2 and 3
5. ``gui``         - ipywidgets real-time interface (plus apps/ for Streamlit & FastAPI)
"""
from .inventory import SenseInventory, find_target
from .statistical import StatisticalWSD
from .hybrid import HybridWSD, Prediction

__all__ = ["SenseInventory", "find_target", "StatisticalWSD", "HybridWSD", "Prediction", "TransformerWSD"]


def __getattr__(name):  # lazy import so torch is only loaded when needed
    if name == "TransformerWSD":
        from .transformer import TransformerWSD

        return TransformerWSD
    raise AttributeError(name)
