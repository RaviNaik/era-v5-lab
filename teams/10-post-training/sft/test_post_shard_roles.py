"""post_shard.py for the RL-prompt and DPO roles (G10; docs/post_training_shard_spec_v1.md, section 3). Needs pyarrow."""
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "adapters"))
import post_shard as ps  # noqa: E402
import preference_record as pr  # noqa: E402

START, END, EOS, FIM = 5, 6, 9, 7          # chat markers, EOS, and one special id that no document may hold
PINS = dict(tokenizer_sha256="ab" * 32, vocab_size=100, eos_id=EOS, allowed_special_ids=[START, END, EOS], special_ids=[START, END, FIM, EOS, 8],
            dictionary_sha256="cd" * 32, encoder_sha256="ef" * 32)
PROV = {"source": "toy/prefs", "revision": "1" * 40, "config": "default", "split": "train", "language": "en", "transformation": "t"}


def pair(i, n_prompt=4, n_c=3, n_r=5, tail=True, seed=0):
    rng = random.Random(seed + i)
    prompt = [START] + [rng.randint(20, 90) for _ in range(n_prompt)] + [END, START]
    chosen = [rng.randint(20, 50) for _ in range(n_c)] + [END] + ([EOS] if tail else [])
    rejected = [rng.randint(51, 90) for _ in range(n_r)] + [END] + ([EOS] if tail else [])
    return pr.build_pair(f"toy/{i}", prompt, chosen, rejected, stop_id=END, provenance=PROV)


def write(tmp_path, docs, role="dpo_pairs", name="t-000000", **over):
    return ps.write_shard(tmp_path, name, docs, role=role, **{**PINS, **over})


def pairs_to_docs(records):
    return [d for r in records for d in ps.pair_docs(r)]


# ---------------------------------------------------------------- DPO pairs

def test_pairs_round_trip_with_the_scored_tokens_the_pair_record_names(tmp_path):
    recs = [pair(0), pair(1, n_c=6, n_r=2), pair(2, tail=False)]
    docs = pairs_to_docs(recs)
    m = write(tmp_path, docs)
    assert m["role"] == "dpo_pairs" and m["documents"] == 6 and m["pairs"] == 3 and m["left_out"] == [] and m["records_in"] == 6
    got = list(ps.read_pairs(tmp_path, expect_tokenizer_sha256="ab" * 32, expect_dictionary_sha256="cd" * 32, expect_vocab_size=100))
    assert [g["pair_id"] for g in got] == ["toy/0", "toy/1", "toy/2"]
    for g, rec in zip(got, recs):
        assert g["prompt_len"] == len(rec["prompt"]) and g["chosen"]["role"] == "dpo_chosen" and g["rejected"]["role"] == "dpo_rejected"
        for which in ("chosen", "rejected"):
            ids, mask = pr.branch_ids_and_mask(rec, which)
            row = g[which]
            assert row["id"] == f"{rec['pair_id']}#{which}" and row["pair_id"] == rec["pair_id"]
            assert row["input_ids"] == ids + ([] if ids[-1] == EOS else [EOS])            # the pair record's tail, with the one terminal EOS
            assert row["loss_mask"] == mask + ([] if ids[-1] == EOS else [0])
            scored = [i for i, b in zip(row["input_ids"], row["loss_mask"]) if b]
            assert scored == pr.scored_ids(rec, which) and scored[-1] == END              # the actions through the stop id, nothing else
    assert ps.check_shard(tmp_path, "t-000000", docs)["documents"] == 6


def test_a_pair_is_written_whole_or_left_out_whole_and_the_counts_reconcile(tmp_path):
    recs = [pair(i) for i in range(4)]
    docs = pairs_to_docs(recs)
    docs[2]["input_ids"][3] = 500                                  # pair 1, chosen side: an id outside the vocabulary
    docs[5]["loss_mask"] = [0] * len(docs[5]["loss_mask"])         # pair 2, rejected side: no target
    m = write(tmp_path, docs)
    assert m["documents"] == 4 and m["pairs"] == 2 and m["records_in"] == 8
    assert [(x["id"], x["index"], x["reason"]) for x in m["left_out"]] == [
        ("toy/1#chosen", 2, "id_out_of_range"), ("toy/1#rejected", 3, "pair_partner_left_out"),
        ("toy/2#chosen", 4, "pair_partner_left_out"), ("toy/2#rejected", 5, "zero_targets")]
    assert m["documents"] + len(m["left_out"]) == m["records_in"]
    assert [g["pair_id"] for g in ps.read_pairs(tmp_path)] == ["toy/0", "toy/3"]
    assert ps.check_shard(tmp_path, "t-000000", docs)["left_out"] == 4


def test_rows_that_are_not_a_chosen_then_rejected_pair_with_one_pair_id_are_unpaired(tmp_path):
    docs = pairs_to_docs([pair(0), pair(1), pair(2), pair(3)])
    docs[1], docs[2] = docs[2], docs[1]                            # rows 0..3 are now c0, c1, r0, r1: no row is followed by its partner
    docs[7]["pair_id"] = "other"                                   # pair 3: its two rows carry different pair ids
    m = write(tmp_path, docs)
    assert {x["index"]: x["reason"] for x in m["left_out"]} == {0: "unpaired", 1: "unpaired", 2: "unpaired", 3: "unpaired", 6: "unpaired", 7: "unpaired"}
    assert m["pairs"] == 1 and [g["pair_id"] for g in ps.read_pairs(tmp_path)] == ["toy/2"]
    reversed_pair = pairs_to_docs([pair(5), pair(6)])
    reversed_pair[2], reversed_pair[3] = reversed_pair[3], reversed_pair[2]        # pair 6 written rejected first, then chosen: not a pair
    m3 = write(tmp_path / "r", reversed_pair)
    assert {x["index"]: x["reason"] for x in m3["left_out"]} == {2: "unpaired", 3: "unpaired"} and [g["pair_id"] for g in ps.read_pairs(tmp_path / "r")] == ["toy/5"]
    no_role = pairs_to_docs([pair(0), pair(1)])
    del no_role[0]["role"]                                         # a row that names no role is never part of a pair
    m2 = write(tmp_path / "b", no_role)
    assert {x["index"]: x["reason"] for x in m2["left_out"]} == {0: "unpaired", 1: "unpaired"} and m2["pairs"] == 1
    with pytest.raises(ps.ShardError, match="no document to write"):
        write(tmp_path / "c", [no_role[0]])                        # a lone row: nothing left to write


def test_pair_level_refusals_each_leave_both_rows_out_with_the_same_reason(tmp_path):
    base = pairs_to_docs([pair(0), pair(1), pair(2), pair(3), pair(4)])
    base[3]["input_ids"][1] += 1                                   # pair 1: the rejected side has another prompt
    base[4]["pair_id"] = base[5]["pair_id"] = "toy/0"              # pair 2 reuses pair 0's pair id
    twin = ps.pair_docs(pair(3))
    base[6] = copy.deepcopy(twin[0])                               # pair 3: identical completions on both sides
    base[7] = copy.deepcopy(twin[0])
    base[7]["id"] = "toy/3#rejected"
    base[7]["role"] = "dpo_rejected"
    base[9]["id"] = base[8]["id"]                                  # pair 4: one id on both rows
    m = write(tmp_path, base)
    assert {x["index"]: x["reason"] for x in m["left_out"]} == {2: "prompt_differs", 3: "prompt_differs", 4: "duplicate_pair_id", 5: "duplicate_pair_id",
                                                                6: "identical_branches", 7: "identical_branches", 8: "duplicate_id", 9: "duplicate_id"}
    assert m["pairs"] == 1 and [g["pair_id"] for g in ps.read_pairs(tmp_path)] == ["toy/0"]


def test_a_pair_never_splits_across_shards_and_a_pair_that_does_not_fit_moves_whole(tmp_path):
    docs = pairs_to_docs([pair(i) for i in range(5)])
    sizes = [len(d["input_ids"]) for d in docs]
    one_pair = sizes[0] + sizes[1]
    m = write(tmp_path, docs, max_tokens=one_pair + 2)             # room for one pair and a few tokens, not for a second
    assert m["pairs"] == 1 and [x["reason"] for x in m["left_out"]] == ["does_not_fit"] * 8
    assert {x["index"] for x in m["left_out"]} == set(range(2, 10))
    with pytest.raises(ps.ShardError, match="no document to write"):
        write(tmp_path / "b", docs, max_tokens=one_pair - 1)       # not even the smallest pair fits a shard: all of them are left out, none written


def test_a_caller_that_cuts_shards_at_does_not_fit_gets_whole_pairs_in_every_shard(tmp_path):
    docs = pairs_to_docs([pair(i, n_c=2 + i, n_r=3 + i) for i in range(7)])
    limit = 60
    rest, n, seen = docs, 0, []
    while rest:
        try:
            m = write(tmp_path, rest, name=f"t-{n:06d}", max_tokens=limit)
        except ps.ShardError:
            break
        seen += [g["pair_id"] for g in ps.read_pairs(tmp_path, [f"t-{n:06d}"])]
        assert m["documents"] % 2 == 0 and m["token_count"] <= limit
        left = [x["index"] for x in m["left_out"] if x["reason"] == "does_not_fit"]
        assert len(left) % 2 == 0 and all(a + 1 == b for a, b in zip(left[::2], left[1::2]))        # what moves on moves as pairs
        rest = [rest[i] for i in left]
        n += 1
    assert seen == [f"toy/{i}" for i in range(7)] and n > 1


def test_pairs_with_no_target_on_a_side_or_prompt_only_documents_are_not_pairs(tmp_path):
    docs = pairs_to_docs([pair(0), pair(1)])
    quiet = [ps.prompt_doc("toy/9#chosen", docs[0]["input_ids"][:6]), ps.prompt_doc("toy/9#rejected", docs[1]["input_ids"][:6])]
    for d, side in zip(quiet, ("chosen", "rejected")):
        d["role"], d["pair_id"] = f"dpo_{side}", "toy/9"
    m = write(tmp_path, docs + quiet)
    assert {x["index"]: x["reason"] for x in m["left_out"]} == {4: "zero_targets", 5: "zero_targets"} and m["pairs"] == 2        # each side is judged on its own first


def test_the_preference_record_module_is_loaded_once_so_pair_docs_does_not_reload_a_file_per_record():
    assert ps._preference_record() is ps._preference_record()
    first = ps._preference_record()
    with pytest.raises(first.PreferenceRecordError):
        first.validate({})                                          # the error class a caller catches is the one `pair_docs` raises
    with pytest.raises(ps.ShardError):
        ps.pair_docs({})


def test_pair_docs_refuses_a_record_that_is_not_valid_and_hashes_the_record(tmp_path):
    rec = pair(0)
    a, b = ps.pair_docs(rec)
    assert a["content_sha256"] == b["content_sha256"] and len(a["content_sha256"]) == 64 and a["set"] == "toy/prefs"
    changed = copy.deepcopy(rec)
    changed["chosen_actions"][0] += 1
    assert ps.pair_docs(changed)[0]["content_sha256"] != a["content_sha256"]
    for bad in ({**rec, "schema": "x"}, {k: v for k, v in rec.items() if k != "prompt"}, {**rec, "chosen_mask": [1]}, "text"):
        with pytest.raises(ps.ShardError, match="not a preference-pair-v1 record"):
            ps.pair_docs(bad)


def test_a_dpo_shard_whose_roles_or_pair_ids_were_changed_after_writing_is_refused_by_the_readers(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    docs = pairs_to_docs([pair(0), pair(1)])
    write(tmp_path, docs)
    path = tmp_path / "t-000000.docs.parquet"
    good = pq.read_table(path).to_pydict()

    def rewrite(**changes):
        cols = {**good, **changes}
        pq.write_table(pa.table(cols), path)
        manifest = json.loads((tmp_path / "t-000000.json").read_text())
        manifest["docs_sha256"] = ps.sha256_file(path)
        (tmp_path / "t-000000.json").write_text(json.dumps(manifest))
    rewrite(role=["dpo_rejected", "dpo_chosen", "dpo_chosen", "dpo_rejected"])
    with pytest.raises(ps.ShardError, match="not a dpo_chosen / dpo_rejected pair"):
        list(ps.read_pairs(tmp_path))
    rewrite(pair_id=["toy/0", "toy/0", "toy/0", "toy/0"])
    with pytest.raises(ps.ShardError, match="used by two pairs"):
        list(ps.read_pairs(tmp_path))
    rewrite(pair_id=["toy/0", "other", "toy/1", "toy/1"])
    with pytest.raises(ps.ShardError, match="not a dpo_chosen / dpo_rejected pair"):
        list(ps.read_pairs(tmp_path))
    rewrite()
    assert len(list(ps.read_pairs(tmp_path))) == 2
    rewrite(pair_id=["x", "x", "toy/1", "toy/1"])                   # a consistent change that the source rows do not have: the parity check sees it
    with pytest.raises(ps.ShardError, match="pair ids in .docs.parquet"):
        ps.check_shard(tmp_path, "t-000000", docs)
    rewrite(role=["dpo_chosen", "dpo_rejected", "dpo_chosen", "dpo_chosen"])
    with pytest.raises(ps.ShardError, match="document roles in .docs.parquet"):
        ps.check_shard(tmp_path, "t-000000", docs)


def retag(folder, shard_id="t-000000", *, mask_bits=None, parquet=None):
    """Change a written shard behind the writer's back and keep every hash in step, so only the readers' structure checks can see it."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    manifest_path = Path(folder) / f"{shard_id}.json"
    manifest = json.loads(manifest_path.read_text())
    if mask_bits is not None:
        mask_path = Path(folder) / f"{shard_id}.mask"
        raw = bytearray(mask_path.read_bytes())
        body = ps.pack_bits(mask_bits)
        raw[ps.HEADER_BYTES:] = body
        mask_path.write_bytes(bytes(raw))
        manifest["mask_sha256"] = ps.sha256_file(mask_path)
    if parquet is not None:
        path = Path(folder) / f"{shard_id}.docs.parquet"
        cols = pq.read_table(path).to_pydict()
        cols.update(parquet)
        pq.write_table(pa.table(cols), path)
        manifest["docs_sha256"] = ps.sha256_file(path)
    manifest_path.write_text(json.dumps(manifest))


def all_bits(folder, shard_id="t-000000"):
    shard = ps.open_shard(folder, shard_id)
    return [int(b) for i in range(len(shard)) for b in shard.doc(i)[1]], [len(shard.doc(i)[1]) for i in range(len(shard))]


def test_the_pair_reader_refuses_a_side_that_lost_all_its_targets_behind_the_writers_back(tmp_path):
    write(tmp_path, pairs_to_docs([pair(0), pair(1)]))
    bits, lengths = all_bits(tmp_path)
    start = lengths[0]                                             # document 1, the rejected side of pair 0
    bits[start:start + lengths[1]] = [0] * lengths[1]
    retag(tmp_path, mask_bits=bits, parquet={"n_trained": [sum(bits[:lengths[0]]), 0, sum(bits[sum(lengths[:2]):sum(lengths[:3])]), sum(bits[sum(lengths[:3]):])]})
    with pytest.raises(ps.ShardError, match="has a side with no target"):
        list(ps.read_pairs(tmp_path))


def test_the_prompt_reader_refuses_a_prompt_that_gained_a_target_even_when_the_counts_were_changed_to_match(tmp_path):
    write(tmp_path, [ps.prompt_doc("a", [START, 30, 31, END]), ps.prompt_doc("b", [START, 32, END])], role="rl_prompts")
    bits, lengths = all_bits(tmp_path)
    bits[2] = 1                                                    # a target inside the first prompt
    retag(tmp_path, mask_bits=bits, parquet={"n_trained": [1, 0]})
    with pytest.raises(ps.ShardError, match="not an untrained RL prompt"):
        list(ps.read_prompts(tmp_path))


# ---------------------------------------------------------------- RL prompts

def test_rl_prompts_round_trip_as_serving_prefixes_with_no_target(tmp_path):
    prompts = [ps.prompt_doc(f"rl/{i}", [START, 30 + i, 31 + i, END, START, 40 + i], set_id="rl-toy", content_sha256=f"{i:064x}") for i in range(4)]
    m = write(tmp_path, prompts, role="rl_prompts")
    assert m["role"] == "rl_prompts" and m["documents"] == 4 and m["trained_tokens"] == 0 and "pairs" not in m
    got = list(ps.read_prompts(tmp_path, expect_dictionary_sha256="cd" * 32))
    assert [g["id"] for g in got] == [f"rl/{i}" for i in range(4)] and all(g["set"] == "rl-toy" for g in got)
    assert [g["prompt_ids"] for g in got] == [d["input_ids"] for d in prompts]            # the terminal EOS the writer added is not part of the prompt
    shard = ps.open_shard(tmp_path, "t-000000")
    for i, d in enumerate(prompts):
        ids, bits = shard.doc(i)
        assert ids.tolist() == d["input_ids"] + [EOS] and not bits.any() and (shard.labels(i) == ps.IGNORE).all()
    assert {r["role"] for r in ps.read_rows(tmp_path)} == {"rl_prompt"}
    assert ps.check_shard(tmp_path, "t-000000", prompts)["trained_tokens"] == 0


def test_the_name_of_2101_for_this_role_still_works_and_gives_the_spec_name(tmp_path):
    m = write(tmp_path, [ps.prompt_doc("a", [START, 30, END])], role="rl_prompt")
    assert m["role"] == "rl_prompts" and [g["id"] for g in ps.read_prompts(tmp_path)] == ["a"]


def test_a_prompt_with_a_target_or_a_forbidden_id_is_left_out_and_listed(tmp_path):
    good = ps.prompt_doc("rl/0", [START, 30, END])
    with_target = {**ps.prompt_doc("rl/1", [START, 30, 31, END]), "loss_mask": [0, 0, 1, 0]}
    special = ps.prompt_doc("rl/2", [START, FIM, END])
    big = ps.prompt_doc("rl/3", [START, 300, END])
    twin = ps.prompt_doc("rl/0", [START, 31, END])
    m = write(tmp_path, [good, with_target, special, big, twin], role="rl_prompts")
    assert [(x["index"], x["reason"]) for x in m["left_out"]] == [(1, "prompt_has_targets"), (2, "disallowed_special_id"), (3, "id_out_of_range"), (4, "duplicate_id")]
    assert m["documents"] == 1 and m["records_in"] == 5


def test_the_readers_refuse_a_shard_of_another_role(tmp_path):
    write(tmp_path / "p", pairs_to_docs([pair(0)]))
    write(tmp_path / "r", [ps.prompt_doc("a", [START, 30, END])], role="rl_prompts")
    sft = {"id": "s/0", "input_ids": [START, 30, END, START, 31, END, EOS], "loss_mask": [0, 0, 0, 0, 1, 1, 0]}
    write(tmp_path / "s", [sft], role="sft")
    with pytest.raises(ps.ShardError, match="not dpo_pairs"):
        list(ps.read_pairs(tmp_path / "r"))
    with pytest.raises(ps.ShardError, match="not dpo_pairs"):
        list(ps.read_pairs(tmp_path / "s"))
    with pytest.raises(ps.ShardError, match="not rl_prompts"):
        list(ps.read_prompts(tmp_path / "p"))
    with pytest.raises(ps.ShardError, match="not rl_prompts"):
        list(ps.read_prompts(tmp_path / "s"))


# ---------------------------------------------------------------- what stays as it was

def test_sft_shards_are_unchanged_by_a_role_field_on_their_documents(tmp_path):
    d = {"id": "s/0", "set": "toy", "input_ids": [START, 30, END, START, 31, END, EOS], "loss_mask": [0, 0, 0, 0, 1, 1, 0], "role": "dpo_chosen", "pair_id": None}
    m = write(tmp_path, [d], role="sft")
    assert m["role"] == "sft" and "pairs" not in m
    assert {r["role"] for r in ps.read_rows(tmp_path)} == {"sft"}


def test_the_single_side_roles_of_2101_keep_working(tmp_path):
    prompt = ps.prompt_doc("p", [START, 30, END])
    d = {"id": "s/0", "input_ids": [START, 30, END, START, 31, END, EOS], "loss_mask": [0, 0, 0, 0, 1, 1, 0]}
    m = write(tmp_path, [d, prompt], role="dpo_chosen")
    assert m["role"] == "dpo_chosen" and [x["reason"] for x in m["left_out"]] == ["zero_targets"]
    assert {r["role"] for r in ps.read_rows(tmp_path)} == {"dpo_chosen"}
    with pytest.raises(ps.ShardError, match="role"):
        write(tmp_path / "x", [d], role="chosen")


def test_a_pair_shard_reads_back_through_read_rows_in_order_with_roles_and_pair_ids(tmp_path):
    docs = pairs_to_docs([pair(0), pair(1)])
    write(tmp_path, docs)
    rows = list(ps.read_rows(tmp_path))
    assert [(r["role"], r["pair_id"]) for r in rows] == [("dpo_chosen", "toy/0"), ("dpo_rejected", "toy/0"), ("dpo_chosen", "toy/1"), ("dpo_rejected", "toy/1")]
    assert [r["id"] for r in ps.read_rows(tmp_path, roles=["dpo_rejected"])] == ["toy/0#rejected", "toy/1#rejected"]
    assert [r["n_trained"] for r in rows] == [int(np.sum(d["loss_mask"][1:])) for d in docs]
