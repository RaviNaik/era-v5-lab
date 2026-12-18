"""#2055 follow-up to #2297: `preference_record.to_first_ids` writes the ids of a pair as Team 5's `week2.repeated_ids.to_first_ids` does.

Team 5's function (#2285) is the one the trainer, the loader and `evaluate()` use, so a record mapped here must hold exactly the ids it would give
each list. The check runs on random byte tables built so that many rows repeat an earlier one: `first_ids(rows, lengths)` gives the `[V]` array
(as `read_first_ids` does from duplicate_rows.tsv), and every id list of every pair that survives must equal Team 5's mapping of the original list,
as a list and as a numpy array. The test skips when `week2/repeated_ids.py` is not in the checkout (it arrives with #2285).
"""
import copy
import os
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
# appended, not inserted first: Team 5's harness has its own train.py, which must never shadow another team's (see #2174, #2232)
sys.path.append(str(os.environ.get("TEAM5_HARNESS") or HERE.parents[3] / "05-architecture" / "harness"))
import preference_record as pr  # noqa: E402

try:
    from week2 import repeated_ids as t5  # noqa: E402
except ImportError as exc:
    pytest.skip(f"Team 5's week2/repeated_ids.py is not in this checkout (#2285): {exc}", allow_module_level=True)

PROV = {"source": "helpsteer3", "revision": "r0", "config": "default", "split": "train", "language": "en", "transformation": "adapter-v1"}
V, WIDTH = 400, 3


def random_table(seed: int):
    """A byte table over a 3-letter alphabet with rows of 1 to 3 bytes: of the 400 rows many repeat an earlier row. Returns (first, stop id)."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, WIDTH + 1, size=V)
    rows = rng.integers(0, 3, size=(V, WIDTH)).astype(np.uint8)
    rows[-5:, 0], lengths[-5:] = 200 + np.arange(5), 1                  # five rows with bytes outside the alphabet: no other row equals them
    first = t5.first_ids(rows, lengths)
    assert first is not None and (first != np.arange(V)).sum() > 100, "the table must repeat many rows"
    alone = np.flatnonzero(np.bincount(first, minlength=V) == 1)    # a row no other row repeats: a stop id that never becomes another id
    assert len(alone) >= 5
    return first, int(rng.choice(alone))


def random_pair(rng, stop, i):
    def ids(n):
        return [int(x) for x in rng.choice([j for j in range(V) if j != stop], size=n)]
    chosen, rejected = ids(int(rng.integers(1, 5))), ids(int(rng.integers(1, 5)))
    return pr.build_pair(f"p{i}", ids(int(rng.integers(1, 6))), chosen + [stop] + ids(int(rng.integers(0, 3))),
                         rejected + [stop] + ids(int(rng.integers(0, 3))), stop_id=stop, provenance=PROV)


def team5_lists(record, first):
    return {key: t5.to_first_ids(record[key], first) for key in ("prompt", "chosen_actions", "chosen_suffix", "rejected_actions", "rejected_suffix")}


@pytest.mark.parametrize("seed", range(5))
def test_every_id_list_equals_team5s_mapping_on_a_random_table(seed):
    first, stop = random_table(seed)
    rng = np.random.default_rng(1000 + seed)
    checked = changed = 0
    for i in range(300):
        try:
            record = random_pair(rng, stop, i)
        except pr.PreferenceRecordError:
            continue                                            # the same actions on both sides: not a pair
        before = copy.deepcopy(record)
        try:
            got = pr.to_first_ids(record, first)
        except pr.PairsCollapse:
            continue                                            # the two actions are the same once mapped: left out, not mapped
        assert record == before
        for key, want in team5_lists(record, first).items():
            assert got[key] == want, (seed, i, key)
            assert got[key] == t5.to_first_ids(np.asarray(record[key], dtype=np.int64), first).tolist(), (seed, i, key)     # an array in gives the same ids
            changed += got[key] != record[key]
        checked += 1
    assert checked > 150 and changed > 100, (checked, changed)     # most pairs survive and many ids were actually mapped


def test_a_table_without_a_repeated_row_is_the_identity_in_both():
    rows = np.arange(40, dtype=np.uint8).reshape(40, 1)
    first = t5.first_ids(rows, np.ones(40, dtype=np.int64))
    assert first is None and t5.to_first_ids([1, 2, 3], first) == [1, 2, 3]
    stop = 39
    record = pr.build_pair("p0", [1, 2], [3, stop], [4, stop], stop_id=stop, provenance=PROV)
    assert pr.to_first_ids(record, first) == record


def test_the_mapped_pairs_of_many_agree_with_team5_too():
    first, stop = random_table(7)
    rng = np.random.default_rng(77)
    records = []
    for i in range(200):
        try:
            records.append(random_pair(rng, stop, i))
        except pr.PreferenceRecordError:
            pass
    kept, left_out = pr.to_first_ids_many(records, first)
    assert len(kept) + len(left_out) == len(records) and kept
    by_id = {r["pair_id"]: r for r in records}
    for got in kept:
        for key, want in team5_lists(by_id[got["pair_id"]], first).items():
            assert got[key] == want
