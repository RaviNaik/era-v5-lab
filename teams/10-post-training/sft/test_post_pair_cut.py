"""`sft/post_pair_cut.py`: preference-pair-v1 records in, a checked folder of DPO pair shards and a release manifest out. Needs pyarrow only."""
from __future__ import annotations

import copy
import gzip
import json
import random
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "adapters"))
import post_pair_cut as pcut  # noqa: E402
import post_shard as ps  # noqa: E402
import post_shard_cut as cut  # noqa: E402
import preference_record as pr  # noqa: E402

VOCAB = 100
NINE = ("<|im_start|>", "<|im_end|>", "<|think|>", "<|/think|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>", "<|endoftext|>")
IDS = dict(zip(NINE, (5, 6, 10, 11, 12, 13, 14, 15, 9)))
START, END, EOS = IDS["<|im_start|>"], IDS["<|im_end|>"], IDS["<|endoftext|>"]
D, E, TOK = "cd" * 32, "ef" * 32, "ab" * 32
PROV = {"source": "toy/prefs", "revision": "1" * 40, "config": "default", "split": "train", "language": "en", "transformation": "t"}


def pair(i, n_prompt=4, n_c=3, n_r=5, stop=END):
    rng = random.Random(i)
    prompt = [START] + [rng.randint(20, 90) for _ in range(n_prompt)] + [END, START]
    return pr.build_pair(f"toy/{i}", prompt, [rng.randint(20, 50) for _ in range(n_c)] + [stop], [rng.randint(51, 90) for _ in range(n_r)] + [stop],
                         stop_id=stop, provenance=PROV)


def dictionary(folder, ids=IDS, drop=()):
    folder.mkdir(exist_ok=True)
    added = [{"id": i, "content": m, "special": True} for m, i in ids.items() if m not in drop]
    (folder / "tokenizer_p1536.json").write_text(json.dumps({"added_tokens": added}), encoding="utf-8")
    return folder


def write(path, rows, gz=False):
    text = "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as h:
            h.write(text)
    else:
        Path(path).write_text(text, encoding="utf-8")
    return path


def run(tmp_path, files, out="out", **over):
    kw = dict(tokenizer_sha256=TOK, dictionary_sha256=D, encoder_sha256=E, vocab_size=VOCAB, dictionary_dir=dictionary(tmp_path / "dic"))
    kw.update(over)
    return pcut.cut_pairs(files, tmp_path / out, **kw)


def test_pairs_become_pair_shards_that_read_back_whole_and_the_release_reconciles(tmp_path):
    recs = [pair(i, n_c=2 + i % 3, n_r=3 + i % 4) for i in range(9)]
    a = write(tmp_path / "a.jsonl", recs[:5])
    b = write(tmp_path / "b.jsonl.gz", recs[5:], gz=True)
    rel = run(tmp_path, [a, b], max_tokens=70)
    assert rel["role"] == "dpo_pairs" and rel["record_schema"] == "preference-pair-v1" and rel["records_in"] == 9 and rel["left_out"] == []
    assert rel["pairs"] == 9 and rel["documents"] == 18 and len(rel["shards"]) > 1                  # several shards, a pair never split
    assert sum(s["pairs"] for s in rel["shards"]) == 9 and rel["pairs"] + len(rel["left_out"]) == rel["records_in"]
    got = list(ps.read_pairs(tmp_path / "out", expect_dictionary_sha256=D, expect_encoder_sha256=E, expect_vocab_size=VOCAB, expect_tokenizer_sha256=TOK))
    assert [g["pair_id"] for g in got] == [r["pair_id"] for r in recs]                              # input order across shards
    for g, rec in zip(got, recs):
        for which in ("chosen", "rejected"):
            ids, mask = pr.branch_ids_and_mask(rec, which)
            assert g[which]["input_ids"] == ids + ([] if ids[-1] == EOS else [EOS]) and g[which]["loss_mask"] == mask + ([] if ids[-1] == EOS else [0])
    assert rel["trained_tokens"] == sum(len(r["chosen_actions"]) + len(r["rejected_actions"]) for r in recs)
    for s in rel["shards"]:
        assert s["manifest_sha256"] == ps.sha256_file(tmp_path / "out" / f"{s['shard_id']}.json")
    assert not (tmp_path / "out.tmp").exists() and sorted(p.name for p in (tmp_path / "out").iterdir() if p.suffix == ".tmp") == []     # the staging folder was renamed, not copied


def test_the_release_holds_ids_and_hashes_and_no_tokens(tmp_path):
    rel = run(tmp_path, [write(tmp_path / "a.jsonl", [pair(0), pair(1)])])
    text = (tmp_path / "out" / cut.RELEASE_FILE).read_text()
    assert json.loads(text) == rel and "input_ids" not in text and "prompt" not in text and "chosen_actions" not in text
    assert rel["pins"] == {"dictionary_sha256": D, "encoder_sha256": E, "tokenizer_sha256": TOK} and rel["stop_id"] == END and rel["eos_id"] == EOS
    assert rel["allowed_special_ids"] == sorted(IDS.values()) and [f["file"] for f in rel["inputs"]] == ["a.jsonl"]


def test_a_bad_record_a_wrong_stop_and_a_repeated_pair_id_are_left_out_with_their_reasons(tmp_path):
    good = pair(0)
    broken = pair(1)
    broken["chosen_mask"] = [1]
    other_stop = pair(2, stop=40)                                   # actions end at id 40, not at <|im_end|>
    again = copy.deepcopy(good)
    again["chosen_actions"][0] = 21 if good["chosen_actions"][0] != 21 else 22
    rel = run(tmp_path, [write(tmp_path / "a.jsonl", [good, broken, other_stop]), write(tmp_path / "b.jsonl", [again, pair(3)])])
    assert [(x["id"], x["reason"]) for x in rel["left_out"]] == [("toy/1", "invalid_record"), ("toy/2", "stop_id_not_im_end"), ("toy/0", "duplicate_pair_id")]
    assert rel["records_in"] == 5 and rel["pairs"] == 2 and rel["left_out_by_reason"] == {"duplicate_pair_id": 1, "invalid_record": 1, "stop_id_not_im_end": 1}
    assert [g["pair_id"] for g in ps.read_pairs(tmp_path / "out")] == ["toy/0", "toy/3"]


def test_pair_ids_are_unique_across_the_whole_release_not_only_inside_one_shard(tmp_path):
    recs = [pair(i) for i in range(4)]
    rel = run(tmp_path, [write(tmp_path / "a.jsonl", recs), write(tmp_path / "b.jsonl", [recs[0], recs[3]])], max_tokens=40)
    assert len(rel["shards"]) > 1 and [(x["id"], x["reason"]) for x in rel["left_out"]] == [("toy/0", "duplicate_pair_id"), ("toy/3", "duplicate_pair_id")]
    assert [g["pair_id"] for g in ps.read_pairs(tmp_path / "out")] == ["toy/0", "toy/1", "toy/2", "toy/3"]


def test_a_pair_the_writer_refuses_is_one_entry_with_the_reason_of_the_side_that_failed(tmp_path):
    bad = pair(1)
    bad["rejected_actions"][0] = 300                                # an id outside the vocabulary, on the rejected side only
    rel = run(tmp_path, [write(tmp_path / "a.jsonl", [pair(0), bad, pair(2)])])
    assert [(x["id"], x["reason"]) for x in rel["left_out"]] == [("toy/1", "id_out_of_range")] and rel["left_out"][0]["shard"] == "pairs-000000"
    assert rel["pairs"] == 2 and rel["records_in"] == 3


def test_an_end_of_text_id_inside_a_completion_leaves_the_pair_out_with_that_reason(tmp_path):
    inside = pair(1)
    inside["chosen_actions"].insert(0, EOS)                          # <|endoftext|> in the middle of a completion: a document has exactly one, at its end
    inside["chosen_mask"] = [1] * len(inside["chosen_actions"]) + [0] * len(inside["chosen_suffix"])
    rel = run(tmp_path, [write(tmp_path / "a.jsonl", [pair(0), inside])])
    assert [(x["id"], x["reason"]) for x in rel["left_out"]] == [("toy/1", "eos_inside")] and rel["pairs"] == 1


def test_a_buffer_in_which_every_pair_is_refused_is_listed_and_the_run_goes_on(tmp_path):
    bad = pair(0)
    bad["chosen_actions"][0] = 300
    one_pair = sum(len(d["input_ids"]) + 1 for d in ps.pair_docs(pair(1)))                           # the cut's own token estimate for one pair
    rel = run(tmp_path, [write(tmp_path / "a.jsonl", [bad, pair(1), pair(2)])], max_tokens=one_pair)  # each pair fills a buffer: the first buffer holds only the bad one
    assert [(x["id"], x["reason"]) for x in rel["left_out"]] == [("toy/0", "id_out_of_range")] and rel["pairs"] == 2 and rel["records_in"] == 3
    assert [g["pair_id"] for g in ps.read_pairs(tmp_path / "out")] == ["toy/1", "toy/2"]


def test_records_files_pins_and_arguments_are_checked_before_anything_is_written(tmp_path):
    a = write(tmp_path / "a.jsonl", [pair(0)])
    for over, match in (({"dictionary_sha256": "xyz"}, "dictionary_sha256"), ({"encoder_sha256": "A" * 64}, "encoder_sha256"), ({"tokenizer_sha256": "ab"}, "tokenizer_sha256"),
                        ({"vocab_size": 0}, "vocab-size"), ({"vocab_size": True}, "vocab-size"), ({"vocab_size": "100"}, "vocab-size"),
                        ({"max_tokens": 0}, "max-tokens"), ({"name": "a/b"}, "--name"), ({"name": ".x"}, "--name")):
        with pytest.raises(cut.CutError, match=match):
            run(tmp_path, [a], out="x", **over)
        assert not (tmp_path / "x").exists() and not (tmp_path / "x.tmp").exists()
    with pytest.raises(cut.CutError, match="no --pairs file"):
        run(tmp_path, [], out="x")
    with pytest.raises(cut.CutError, match="no such file"):
        run(tmp_path, [tmp_path / "missing.jsonl"], out="x")
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "keep.txt").write_text("keep")
    with pytest.raises(cut.CutError, match="already exists"):
        run(tmp_path, [a], out="full")
    assert (tmp_path / "full" / "keep.txt").read_text() == "keep"
    (tmp_path / "empty").mkdir()
    assert run(tmp_path, [a], out="empty")["pairs"] == 1            # an empty folder is allowed


def test_a_line_that_is_not_json_or_not_an_object_stops_the_run_and_leaves_no_release(tmp_path):
    for bad, match in (("{not json", "not JSON"), ("[1, 2]", "must be a JSON object")):
        with pytest.raises(cut.CutError, match=match):
            run(tmp_path, [write(tmp_path / "a.jsonl", [json.dumps(pair(0)), bad])], out="o")
        assert not (tmp_path / "o").exists() and not (tmp_path / "o.tmp").exists()
    with pytest.raises(cut.CutError, match="no pair could be written"):
        run(tmp_path, [write(tmp_path / "e.jsonl", [])], out="o")
    with pytest.raises(cut.CutError, match="no pair could be written: 1 were left out"):
        run(tmp_path, [write(tmp_path / "f.jsonl", [pair(0, stop=40)])], out="o")
    assert run(tmp_path, [write(tmp_path / "g.jsonl", [pair(0)])], out="o")["pairs"] == 1        # a rerun after a stopped run works


def test_marker_ids_must_be_nine_different_ids_inside_the_vocabulary_and_all_nine_must_exist(tmp_path):
    a = write(tmp_path / "a.jsonl", [pair(0)])
    with pytest.raises(cut.CutError, match="no id for"):
        run(tmp_path, [a], out="o", dictionary_dir=dictionary(tmp_path / "d1", drop=("<|think|>",)))
    with pytest.raises(cut.CutError, match="more than one"):
        run(tmp_path, [a], out="o", dictionary_dir=dictionary(tmp_path / "d2", {**IDS, "<|think|>": 5}))
    with pytest.raises(cut.CutError, match="outside the vocabulary"):
        run(tmp_path, [a], out="o", dictionary_dir=dictionary(tmp_path / "d3", {**IDS, "<|think|>": VOCAB}))
    with pytest.raises(cut.CutError, match="no such file"):
        run(tmp_path, [a], out="o", dictionary_dir=tmp_path / "nowhere")
    assert not (tmp_path / "o").exists()


def test_the_command_line_takes_the_tokenizer_digest_from_the_dictionary_folder(tmp_path, capsys):
    d = dictionary(tmp_path / "dic")
    a = write(tmp_path / "a.jsonl", [pair(0), pair(1)])
    base = ["--pairs", str(a), "--out", str(tmp_path / "o"), "--dictionary", str(d), "--dictionary-sha256", D, "--encoder-sha256", E, "--vocab-size", str(VOCAB)]
    assert pcut.main(base) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["pairs"] == 2 and summary["shards"] == 1 and summary["records_in"] == 2
    assert json.loads((tmp_path / "o" / "pairs-000000.json").read_text())["tokenizer_sha256"] == ps.sha256_file(d / "tokenizer_p1536.json")
    with pytest.raises(cut.CutError, match="no such file"):
        pcut.main([*base[:-8], "--dictionary", str(tmp_path / "nowhere"), "--dictionary-sha256", D, "--encoder-sha256", E, "--vocab-size", str(VOCAB)])
    with pytest.raises(SystemExit):
        pcut.main(["--pairs", str(a), "--out", str(tmp_path / "p")])        # the pins are required


def test_a_writer_that_loses_a_pair_fails_the_count_check(tmp_path, monkeypatch):
    real = ps.write_shard

    def lossy(out_dir, shard_id, docs, **kw):
        manifest = real(out_dir, shard_id, docs, **kw)
        manifest["pairs"] -= 1                                       # the writer says it wrote one pair fewer than the source rows hold
        return manifest
    monkeypatch.setattr(ps, "write_shard", lossy)
    with pytest.raises(cut.CutError, match="counts do not reconcile"):
        run(tmp_path, [write(tmp_path / "a.jsonl", [pair(0), pair(1)])])
    assert not (tmp_path / "out").exists()


def test_a_cut_folder_is_refused_by_the_sft_route_and_the_prompt_reader_but_not_by_read_rows(tmp_path):
    run(tmp_path, [write(tmp_path / "a.jsonl", [pair(0), pair(1)])])
    assert {r["role"] for r in ps.read_rows(tmp_path / "out")} == {"dpo_chosen", "dpo_rejected"}
    with pytest.raises(ps.ShardError, match="not rl_prompts"):
        list(ps.read_prompts(tmp_path / "out"))
