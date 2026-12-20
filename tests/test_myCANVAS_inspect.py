"""Regression tests for CANVAS.inspect() and CANVAS.read().

Both bugs these cover shipped once and were caught in review, not by testing:
the first version of inspect() was bounded but INCOMPLETE (the one-off keys were
truncated away entirely), and read()'s not-found message was built as the default
argument of dict.get(), so its difflib scan ran on every successful read too.
A size assertion alone does not catch either, so these check completeness and
latency as well.
"""
import time

import pytest

from src.myCANVAS import myCANVAS


def canvas(d):
    """An instance with only .canvas set -- __init__ wants a working directory."""
    obj = myCANVAS.__new__(myCANVAS)
    obj.canvas = dict(d)
    return obj


def big():
    keys = {f"Standing_Duty_Cycle_{i}_Summary": i for i in range(900)}
    keys.update({f"{i:010x}_OER_catalyst_study_atoms": i for i in range(300)})
    keys.update({f"Unique_Report_Number_{i}": i for i in range(400)})
    return canvas(keys)


def test_output_is_bounded():
    assert len(big().inspect()) <= 6000


def test_both_sections_survive_the_budget():
    """The pattern list must not crowd out the one-off keys: their exact
    spelling cannot be guessed, while `Standing_Duty_Cycle_<n>` can."""
    out = big().inspect()
    assert "repeating patterns" in out
    assert "one-off keys" in out


def test_newest_is_insertion_order_not_lexicographic():
    """Hex ids carry no ordering, so max() reported an arbitrary member."""
    # 8+ hex chars, as the real candidate ids are: shorter ones are not
    # recognised as an id and each becomes its own one-off key.
    c = canvas({"ffffffffff_OER_catalyst_study_atoms": 1,
                "aaaaaaaaaa_OER_catalyst_study_atoms": 2,
                "1111111111_OER_catalyst_study_atoms": 3})
    line = [l for l in c.inspect().splitlines() if "newest:" in l][0]
    assert "1111111111_OER_catalyst_study_atoms" in line


def test_contains_is_a_substring_not_a_regex():
    c = canvas({"Round_3_Ru": 1, "Round_4_Rh": 2})
    assert "0 of 2" in c.inspect(contains=".*")
    assert "Round_3_Ru" in c.inspect(contains="round_3")   # case-insensitive


@pytest.mark.parametrize("keys", [
    {}, {"only": 1}, {"aa": 1, "bb": 2},
    {"1\u2082": 1, "2\u2082": 2},   # isdigit() True but int() raises
    {1: 1, 2: 2}, {None: 1}, {"a\nb": 1},
])
def test_hostile_keys_do_not_raise(keys):
    assert isinstance(canvas(keys).inspect(), str)


def test_successful_read_does_not_pay_the_fuzzy_scan():
    c = big()
    key = "Standing_Duty_Cycle_899_Summary"
    start = time.perf_counter()
    for _ in range(20):
        c.read(key)
    per_call_ms = (time.perf_counter() - start) * 1000 / 20
    assert per_call_ms < 5, f"{per_call_ms:.1f} ms/call: difflib is running on hits"


def test_missing_key_suggests_instead_of_dumping_every_key():
    c = big()
    msg = c.read("Standing_Duty_Cycle_899_Summaryz")
    assert "Standing_Duty_Cycle_899_Summary" in msg      # suggested
    assert len(msg) < 2000                               # not the whole key list


def test_read_returns_stored_value_unchanged():
    assert canvas({"k": {"a": 1}}).read("k") == {"a": 1}
