"""Fast tests (statistical layer only; transformer tests run if HYBRID_WSD_TEST_TRANSFORMER=1)."""
import os

import pytest

from hybrid_wsd import HybridWSD, SenseInventory, StatisticalWSD, find_target
from hybrid_wsd.hybrid import normalise
from hybrid_wsd.integrations import expand_query, mt_sense_hints, route_intent


@pytest.fixture(scope="module")
def inv():
    return SenseInventory.load("hi")


@pytest.fixture(scope="module")
def stat_system(inv):
    return HybridWSD(inv, StatisticalWSD(inv), None)


def test_inventory_shape(inv):
    assert len(inv) >= 3
    for w, e in inv.words.items():
        assert len(e.senses) >= 2
        for s in e.senses.values():
            assert 3 <= len(s.examples) <= 10


def test_find_target_inflected_form(inv):
    hit = find_target("फलों का रस अच्छा है", inv)
    assert hit[0] == "फल" and hit[1] == "फलों"
    assert find_target("कोई शब्द नहीं", inv) is None


def test_find_target_does_not_match_substrings(inv):
    # "आमतौर" contains "आम" but is a different word
    assert find_target("आमतौर पर", inv) is None


def test_normalise():
    p = normalise({"a": 0.9, "b": 0.8}, "softmax", 0.1)
    assert abs(sum(p.values()) - 1) < 1e-9 and p["a"] > p["b"]
    assert normalise({"a": 0.9, "b": 0.8}, "minmax") == {"a": 1.0, "b": 0.0}


def test_statistical_clear_cases(stat_system):
    assert stat_system.predict("बाज़ार से ताज़े फल और सब्ज़ी खरीदो", model="statistical") == "fruit"
    assert stat_system.predict("परीक्षा का फल घोषित हुआ", model="statistical") == "result"


def test_leave_one_out_calibration(stat_system):
    assert stat_system.temperature["statistical"] > 0
    assert 0.5 <= stat_system.loo_accuracy["statistical"] <= 1.0


def test_unknown_word_raises(stat_system):
    with pytest.raises(KeyError):
        stat_system.disambiguate("यह वाक्य साधारण है")


def test_integrations(stat_system):
    m = mt_sense_hints(stat_system, "परीक्षा का फल कल आएगा", model="statistical")
    assert "फल" in m["glossary"]
    r = route_intent(stat_system, "परीक्षा का फल कल आएगा", model="statistical", min_confidence=0)
    assert r["intent"] in {"exam_results", "grocery_order"}
    q = expand_query(stat_system, "सोने का भाव", model="statistical")
    assert q["boost_terms"]


@pytest.mark.skipif(os.environ.get("HYBRID_WSD_TEST_TRANSFORMER") != "1", reason="slow; needs mBERT")
def test_hybrid_end_to_end():
    s = HybridWSD.build("hi")
    p = s.disambiguate("काल ने उसका अंत कर दिया।")
    assert p.word == "काल" and set(p.combined) == {"time", "death"}
    assert abs(sum(p.combined.values()) - 1) < 1e-6
