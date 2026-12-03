"""Layer 5 - Interactive interface (ipywidgets) for Jupyter / Colab.

    from hybrid_wsd import HybridWSD
    from hybrid_wsd.gui import launch
    system = HybridWSD.build("hi")
    launch(system)
"""
from __future__ import annotations

import html

import ipywidgets as W
import matplotlib.pyplot as plt
from IPython.display import HTML, display

from .hybrid import HybridWSD

COLORS = {"statistical": "#4C78A8", "transformer": "#F58518", "hybrid": "#54A24B"}


def _highlight(sentence: str, span) -> str:
    s, e = span
    return (html.escape(sentence[:s]) + f"<mark style='background:#ffe08a;padding:0 2px'>{html.escape(sentence[s:e])}</mark>"
            + html.escape(sentence[e:]))


def _plot(pred, system: HybridWSD):
    labels = list(pred.combined)
    series = dict(pred.normalised)
    if pred.model == "hybrid" and len(series) == 2:
        series["hybrid"] = pred.combined
    fig, ax = plt.subplots(figsize=(7, 0.6 + 0.9 * len(labels)))
    h = 0.8 / len(series)
    for i, (name, sc) in enumerate(series.items()):
        ys = [j + i * h for j in range(len(labels))]
        bars = ax.barh(ys, [sc[l] for l in labels], h, label=name, color=COLORS.get(name))
        for b, l in zip(bars, labels):
            ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"{sc[l]:.2f}", va="center", fontsize=8)
    ax.set_yticks([j + h * (len(series) - 1) / 2 for j in range(len(labels))],
                  [f"{l}\n({system.inv[pred.word].senses[l].english})" for l in labels])
    ax.set_xlim(0, 1.12)
    ax.set_xlabel(f"normalised score ({system.norm})")
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.show()


def launch(system: HybridWSD, examples: dict = None):
    words = list(system.inv)
    default_examples = examples or {w: system.inv[w].senses[next(iter(system.inv[w].senses))].examples[0]
                                    for w in words}
    word_dd = W.Dropdown(options=[(f"{w}  ({' / '.join(s.english.split('/')[0].strip() for s in system.inv[w].senses.values())})", w)
                                  for w in words], description="Word:", layout=W.Layout(width="420px"))
    text = W.Textarea(value="काल ने उसका अंत कर दिया।", description="Sentence:",
                      layout=W.Layout(width="640px", height="70px"))
    model_opts = ["statistical", "transformer", "hybrid"] if system.tr is not None else ["statistical"]
    toggle = W.ToggleButtons(options=model_opts, value=model_opts[-1], description="Model:")
    slider = W.FloatSlider(value=system.w_stat, min=0, max=1, step=0.05, description="w_stat:",
                           readout_format=".2f", continuous_update=False, layout=W.Layout(width="420px"))
    w_label = W.HTML()
    auto = W.Checkbox(value=True, description="Auto-detect word", indent=False)
    btn = W.Button(description="Disambiguate", button_style="primary", icon="search")
    ex_btn = W.Button(description="Load example", icon="file-text")
    out = W.Output()

    def _sync_label(*_):
        w_label.value = f"<b>w_stat</b> = {slider.value:.2f} &nbsp; <b>w_tr</b> = {1 - slider.value:.2f}"
        slider.disabled = toggle.value != "hybrid"

    def _run(*_):
        system.set_weights(slider.value)
        with out:
            out.clear_output(wait=True)
            try:
                p = system.disambiguate(text.value, None if auto.value else word_dd.value, toggle.value)
            except Exception as e:  # show errors in the UI rather than a traceback
                display(HTML(f"<p style='color:#c0392b'><b>Error:</b> {html.escape(str(e))}</p>"))
                return
            if auto.value and p.word != word_dd.value:
                word_dd.value = p.word
            lat = " · ".join(f"{k}: {v:.1f} ms" for k, v in p.latency_ms.items())
            display(HTML(
                f"<div style='font-size:15px;line-height:1.6'>{_highlight(p.sentence, p.span)}<br>"
                f"<b>Predicted sense:</b> <span style='font-size:18px;color:{COLORS.get(p.model, '#333')}'>"
                f"{html.escape(p.sense)}</span> — {html.escape(p.english)} "
                f"(confidence {p.confidence:.2f}, model <i>{p.model}</i>)<br>"
                f"<span style='color:#666;font-size:12px'>gloss: {html.escape(system.inv[p.word].senses[p.sense].gloss)}"
                f"<br>latency: {lat}</span></div>"))
            raw = "<br>".join(f"<code>{m}</code> raw: " + ", ".join(f"{k}={v:.4f}" for k, v in sc.items())
                              for m, sc in p.raw.items())
            display(HTML(f"<div style='font-size:12px;color:#555'>{raw}</div>"))
            _plot(p, system)

    def _example(*_):
        e = system.inv[word_dd.value]
        import random

        sense = random.choice(list(e.senses.values()))
        text.value = random.choice(sense.examples)
        _run()

    btn.on_click(_run)
    ex_btn.on_click(_example)
    toggle.observe(lambda c: (_sync_label(), _run()), names="value")
    slider.observe(lambda c: (_sync_label(), _run()), names="value")
    _sync_label()
    ui = W.VBox([
        W.HTML(f"<h3 style='margin:0'>Hybrid WSD — {system.inv.language_name}</h3>"
               f"<span style='color:#666'>Statistical (TF-IDF char n-gram Lesk) + Transformer "
               f"({getattr(system.tr, 'model_name', 'not loaded')})</span>"),
        W.HBox([word_dd, auto]), text, toggle, W.HBox([slider, w_label]), W.HBox([btn, ex_btn]), out])
    display(ui)
    _run()
    return ui
