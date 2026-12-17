"""DPO pair shards (`post_shard.py`, role `dpo_pairs`) into `pref_optim.py` (#2166): the same batch, the same log-probabilities, the same loss and the same gradient
as from the `preference-pair-v1` records the shards were cut from.

`pair_batch` builds `pref_optim.collate_preference_batch`'s batch from `read_pairs` pairs, so the preference trainer can read shards without a change of its own. A
shard document is the record's branch plus the writer's terminal EOS (mask 0) when the branch does not end in it, so a branch can be one token longer; the tests
show that this changes no scored log-probability. Runs on #2166's tiny causal LM; mechanics only. Needs pyarrow.

    python -m pytest capstone/test_pair_shards_to_pref_optim.py -q
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
for p in (HERE, TEAM10 / "adapters", TEAM10 / "sft"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import post_shard as ps  # noqa: E402
import pref_optim as po  # noqa: E402
import preference_record as pr  # noqa: E402
from test_pref_optim import TinyCausalLM  # noqa: E402

START, END, EOS, FIM = 5, 6, 9, 7
VOCAB = 64
PINS = dict(tokenizer_sha256="ab" * 32, vocab_size=VOCAB, eos_id=EOS, allowed_special_ids=[START, END, EOS], special_ids=[START, END, FIM, EOS, 8],
            dictionary_sha256="cd" * 32, encoder_sha256="ef" * 32)
PROV = {"source": "toy/prefs", "revision": "1" * 40, "config": "default", "split": "train", "language": "en", "transformation": "t"}


def pair(i, n_prompt=4, n_c=3, n_r=5, tail=True):
    rng = random.Random(100 + i)
    prompt = [START] + [rng.randint(20, 60) for _ in range(n_prompt)] + [END, START]
    chosen = [rng.randint(10, 30) for _ in range(n_c)] + [END] + ([EOS] if tail else [])
    rejected = [rng.randint(31, 55) for _ in range(n_r)] + [END] + ([EOS] if tail else [])
    return pr.build_pair(f"toy/{i}", prompt, chosen, rejected, stop_id=END, provenance=PROV)


RECORDS = [pair(0), pair(1, n_c=6, n_r=2, tail=False), pair(2, n_prompt=7, tail=False), pair(3, n_c=1, n_r=4), pair(4, n_prompt=1, n_c=2, n_r=2, tail=False)]


@pytest.fixture
def pairs(tmp_path):
    docs = [d for r in RECORDS for d in ps.pair_docs(r)]
    ps.write_shard(tmp_path, "t-000000", docs, role="dpo_pairs", **PINS)
    return list(ps.read_pairs(tmp_path))


@pytest.fixture
def model():
    torch.manual_seed(0)
    return TinyCausalLM(vocab=VOCAB, max_len=64).eval()


def _scored(batch, row):
    return batch["input_ids"][row][batch["score_mask"][row]].tolist()


def test_the_batch_has_the_records_layout_and_the_same_scored_tokens(pairs):
    want = po.collate_preference_batch(RECORDS, pad_id=0)
    got = ps.pair_batch(pairs, pad_id=0)
    assert set(got) == set(want) and got["pad_id"] == want["pad_id"]
    assert got["input_ids"].dtype == want["input_ids"].dtype == torch.long
    assert got["score_mask"].dtype == got["attention_mask"].dtype == torch.bool
    assert got["input_ids"].shape[0] == want["input_ids"].shape[0] == 2 * len(RECORDS)
    for row in range(2 * len(RECORDS)):
        assert _scored(got, row) == _scored(want, row) and _scored(got, row)[-1] == END      # the actions through the stop id, nothing else
        n = int(want["attention_mask"][row].sum())                                            # the record's branch is a prefix of the shard's
        assert got["input_ids"][row, :n].tolist() == want["input_ids"][row, :n].tolist()
        assert got["score_mask"][row, :n].tolist() == want["score_mask"][row, :n].tolist()
        assert not got["score_mask"][row, n:].any()                                           # what follows (the writer's EOS, padding) is unscored
    assert got["chosen_len"].tolist() == want["chosen_len"].tolist() and got["rejected_len"].tolist() == want["rejected_len"].tolist()
    assert got["input_ids"].shape[1] == want["input_ids"].shape[1] + 1                        # the longest branch got the writer's EOS


def test_the_log_probabilities_the_loss_and_the_gradient_are_those_of_the_records(pairs, model):
    want_batch, got_batch = po.collate_preference_batch(RECORDS), ps.pair_batch(pairs)
    want, got = po.batched_branch_logprobs(model, want_batch), po.batched_branch_logprobs(model, got_batch)
    for w, g in zip(want, got):
        torch.testing.assert_close(g.float(), w.float(), rtol=1e-5, atol=1e-6)
    grads = []
    for batch in (want_batch, got_batch):
        model.zero_grad()
        c_sum, c_mean, _, r_sum, r_mean, _ = po.batched_branch_logprobs(model, batch)
        loss, _ = po.simpo_loss(c_mean, r_mean)
        loss.backward()
        grads.append((float(loss), model.lm_head.weight.grad.clone()))
    assert abs(grads[0][0] - grads[1][0]) < 1e-6
    assert grads[0][1].abs().sum() > 0                                                        # a gradient that is not zero
    torch.testing.assert_close(grads[1][1], grads[0][1], rtol=1e-4, atol=1e-6)


def test_a_wrong_mask_or_a_wrong_order_changes_the_result_so_the_parity_can_fail(pairs, model):
    want = po.batched_branch_logprobs(model, po.collate_preference_batch(RECORDS))
    shifted = ps.pair_batch(pairs)
    shifted["score_mask"] = torch.roll(shifted["score_mask"], 1, dims=1)                       # every scored position one to the right
    assert not torch.allclose(po.batched_branch_logprobs(model, shifted)[0], want[0])
    swapped = ps.pair_batch([{**p, "chosen": p["rejected"], "rejected": p["chosen"]} for p in pairs])
    assert not torch.allclose(po.batched_branch_logprobs(model, swapped)[0], want[0])


def test_the_pad_id_fills_only_the_padding_and_an_empty_or_context_free_pair_is_refused(pairs):
    batch = ps.pair_batch(pairs, pad_id=63)
    assert batch["pad_id"] == 63 and (batch["input_ids"][~batch["attention_mask"]] == 63).all()
    assert (batch["input_ids"][batch["attention_mask"]] != 63).all()                           # no real token is the pad id here
    with pytest.raises(ps.ShardError, match="at least one pair"):
        ps.pair_batch([])
    with pytest.raises(ps.ShardError, match="no context token"):
        ps.pair_batch([{**pairs[0], "prompt_len": 0}])
