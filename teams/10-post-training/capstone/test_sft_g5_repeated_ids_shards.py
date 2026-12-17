"""#2055 on the shard route: `sft_g5.py --train-shards / --eval-shards` trains a repeated id as its first id, as the record-file route does.

The same stand-in as test_sft_g5_shards.py and the same helpers as test_sft_g5_repeated_ids.py: Team 5's `head.first_ids`, read from a
duplicate_rows.tsv, is attached to the model, and a spy on `bench.collate` collects every id that reaches the loss, as an input or as a
target. With the rule no repeated id reaches it and the ids that replace them do; without the rule (the control) the repeated ids do reach
it, so the test can fail. Both routes read the same documents, so they report the same counts. Mechanics only: the stand-in head is dense.

    python -m pytest capstone/test_sft_g5_repeated_ids_shards.py -q
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
try:
    import test_sft_g5_native as nat
    from test_sft_g5_native import native_standin  # noqa: F401  (fixture)
    from test_sft_g5_repeated_ids import _attach, _eval_records, _rule_for, _spy
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
    from test_sft_g5_shards import _run_shards, shard_standin  # noqa: F401  (fixture)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)


def test_no_repeated_id_reaches_the_loss_on_either_route_and_without_the_rule_they_do(shard_standin, monkeypatch, tmp_path):
    d, codec = shard_standin
    listed, repeated, replacing = _rule_for(nat.records(codec, 8, "train") + _eval_records(codec, 3))
    assert repeated and replacing
    seen = _spy(monkeypatch)

    _run_shards(d, "control_shards", "full", steps=3)
    nat._run(d, "control_files", "full", steps=3)
    assert repeated <= seen and not replacing & seen          # without the rule the repeated ids are trained
    seen.clear()

    _attach(monkeypatch, tmp_path, listed)
    shards = _run_shards(d, "ruled_shards", "full", steps=3)
    files = nat._run(d, "ruled_files", "full", steps=3)
    assert not repeated & seen                                # with it none reaches the loss, as an input or as a target
    assert replacing <= seen                                  # and the ids that replace them do
    assert shards["route"] == "native-shards" and files["route"] == "native"
    for rep in (shards, files):
        assert rep["repeated_ids"]["rows_changed"] > 0 and rep["repeated_ids"]["repeated_ids_in_table"] == len(listed)
    assert shards["repeated_ids"] == files["repeated_ids"]    # the same documents, so the same count on both routes
