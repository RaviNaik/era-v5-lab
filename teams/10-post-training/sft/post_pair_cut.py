#!/usr/bin/env python3
"""Cut `preference-pair-v1` records into DPO pair shards (G10; spec: docs/post_training_shard_spec_v1.md, sections 3 and 6).

    python post_pair_cut.py --pairs prefs_a.jsonl --pairs prefs_b.jsonl.gz --out shards/ --dictionary DIR \\
        --dictionary-sha256 HEX --encoder-sha256 HEX --vocab-size N [--max-tokens N] [--name pairs]

The records are what `adapters/preference_record.py` writes. Each is checked with its own `validate` and turned into two documents by
`post_shard.pair_docs` (chosen, then rejected; the mask is 1 only on the actions). The shards have the role `dpo_pairs`; a pair is never split
across shards and is left out whole or written whole (`post_shard.write_shard`).

What is checked, and against what. A `preference-pair-v1` record carries no codec provenance (no dictionary digest, no encoder digest, no marker
ids, no vocabulary size), so these come from the command line and the dictionary folder and are NOT compared with anything in the record:
`--dictionary-sha256` and `--encoder-sha256` are written to the shard manifests as given; `--vocab-size` (the number of valid ids of the
dictionary, not the padded head width) bounds every id; the nine chat markers (the eight of `sft/sft_mix_proposal.md` plus the end-of-text id)
are read by name from the dictionary's `tokenizer_p1536.json` and must be nine different ids inside the vocabulary. The `stop_id` of a pair
must be the `<|im_end|>` id, since the assistant turn ends there; any other stop id leaves the pair out (`stop_id_not_im_end`). An end-of-text id
inside a completion leaves the pair out (`eos_inside`). As in `post_shard_cut.py`, the nine markers are the only special ids this command knows,
so any other special id of the dictionary is not refused here; it only has to be inside the vocabulary. `--dictionary DIR` also gives
`tokenizer_sha256` (the sha256 of its `tokenizer_p1536.json`).

The pairs may come from several files; `pair_id` is unique across the whole release (a repeat is left out, `duplicate_pair_id`). A pair that fails
any check is listed in `release.manifest` with its reason, never dropped silently, and `records_in = pairs + left out` is checked before the
release is renamed into place. The cut is staged in `<out>.tmp` as in `post_shard_cut.py` (same rules for `<out>` and a stopped run), and the
rows of one shard are held in memory (at most `--max-tokens`, default 16,777,216). The manifest holds ids and hashes only, no text.

Only DPO pairs are cut here. The RL-prompt role has no record format yet (the pool is Team 6's, #2211), and `post_shard.prompt_doc` is its writer side.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import post_shard as ps  # noqa: E402
import post_shard_cut as pc  # noqa: E402

CutError = pc.CutError
STOP_NAME = "<|im_end|>"
PARTNER = "pair_partner_left_out"


def _markers(dictionary_dir, vocab_size: int) -> dict[str, int]:
    """The nine marker ids from the dictionary's tokenizer, which must be different and inside the vocabulary."""
    markers = pc._dictionary_marker_ids(dictionary_dir)
    ids = list(markers.values())
    if len(set(ids)) != len(ids):
        raise CutError("the dictionary's tokenizer gives one id to more than one of the nine markers")
    if not all(0 <= i < vocab_size for i in ids):
        raise CutError(f"a marker id of the dictionary's tokenizer is outside the vocabulary of {vocab_size}")
    return markers


def cut_pairs(pairs, out_dir, *, tokenizer_sha256: str, dictionary_sha256: str, encoder_sha256: str, vocab_size: int, dictionary_dir,
              name: str = "pairs", max_tokens: int = pc.DEFAULT_MAX_TOKENS) -> dict:
    """Write the shards and `release.manifest`; returns the release dict. `pairs` are paths (.jsonl or .jsonl.gz) of `preference-pair-v1` records."""
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise CutError("--max-tokens must be a positive integer")
    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size <= 0:
        raise CutError("--vocab-size must be a positive integer (the number of valid ids of the dictionary)")
    if not name or any(c in name for c in "/\\ ") or name.startswith("."):
        raise CutError(f"--name {name!r} is not a plain file name prefix")
    tokenizer_sha256, dictionary_sha256, encoder_sha256 = (pc._hex(tokenizer_sha256, "tokenizer_sha256"), pc._hex(dictionary_sha256, "dictionary_sha256"),
                                                          pc._hex(encoder_sha256, "encoder_sha256"))
    paths = [Path(p) for p in pairs]
    if not paths:
        raise CutError("no --pairs file given")
    for p in paths:
        if not p.is_file():
            raise CutError(f"{p}: no such file")
    out_dir = Path(out_dir)
    if out_dir.exists() or out_dir.is_symlink():
        if not out_dir.is_dir() or out_dir.is_symlink() or any(out_dir.iterdir()):
            raise CutError(f"{out_dir} already exists and is not an empty folder: nothing is overwritten")
    markers = _markers(dictionary_dir, vocab_size)
    eos, stop = markers[pc.EOS_NAME], markers[STOP_NAME]
    allowed = {markers[m] for m in (*pc.CHAT_MARKERS, pc.EOS_NAME)}
    record_format = ps._preference_record()
    pins = {"dictionary_sha256": dictionary_sha256, "encoder_sha256": encoder_sha256}

    stage = pc._staging_folder(out_dir, name)
    try:
        seen: set[str] = set()
        buffer: list[dict] = []
        tokens = 0
        shards: list[dict] = []
        left_out: list[dict] = []
        records_in = 0

        def flush() -> None:
            nonlocal buffer, tokens
            n = len(shards)
            shard_id = f"{name}-{n:06d}"
            try:
                manifest = ps.write_shard(stage, shard_id, buffer, role="dpo_pairs", tokenizer_sha256=tokenizer_sha256, vocab_size=vocab_size, eos_id=eos,
                                          allowed_special_ids=sorted(allowed), special_ids=sorted(allowed), dictionary_sha256=dictionary_sha256,
                                          encoder_sha256=encoder_sha256, record_schema=record_format.SCHEMA, max_tokens=max_tokens)
            except ps.ShardError as exc:
                if str(exc) != pc.NO_DOCUMENT:
                    raise CutError(f"{shard_id}: {exc}") from None
                # every pair of this buffer is refused: list each with the writer's own reason and go on (never dropped silently)
                _, refused, _ = ps._plan(buffer, "dpo_pairs", vocab_size, allowed, allowed | {eos}, eos, max_tokens)
                _list_pairs(buffer, refused, shard_id, left_out)
                buffer, tokens = [], 0
                return
            carry = _list_pairs(buffer, manifest["left_out"], shard_id, left_out)
            shards.append({"shard_id": shard_id, "manifest_sha256": ps.sha256_file(stage / f"{shard_id}.json"), "pairs": manifest["pairs"],
                           "documents": manifest["documents"], "token_count": manifest["token_count"], "trained_tokens": manifest["trained_tokens"]})
            buffer, tokens = carry, sum(len(d["input_ids"]) + 1 for d in carry)

        inputs = []
        for path in paths:
            inputs.append({"file": path.name, "sha256": ps.sha256_file(path)})
            for number, line in pc._lines(path):
                where = f"{path.name} line {number}"
                try:
                    rec = json.loads(line)
                except ValueError:
                    raise CutError(f"{where}: not JSON") from None
                if not isinstance(rec, dict):
                    raise CutError(f"{where}: a record must be a JSON object")
                records_in += 1
                pair_id = rec.get("pair_id") if isinstance(rec.get("pair_id"), str) and rec.get("pair_id") else None
                try:
                    record_format.validate(rec)
                except record_format.PreferenceRecordError as exc:
                    left_out.append({"id": pair_id, "reason": "invalid_record", "detail": str(exc)[:160]})
                    continue
                if rec["stop_id"] != stop:
                    left_out.append({"id": pair_id, "reason": "stop_id_not_im_end"})
                    continue
                if pair_id in seen:
                    left_out.append({"id": pair_id, "reason": "duplicate_pair_id"})
                    continue
                seen.add(pair_id)
                for doc in ps.pair_docs(rec):
                    buffer.append(doc)
                    tokens += len(doc["input_ids"]) + 1
                while tokens >= max_tokens:
                    flush()
        while buffer:
            flush()
        if not shards:
            raise CutError("no pair could be written: " + (f"{len(left_out)} were left out" if left_out else "the files held no records"))

        reasons: dict[str, int] = {}
        for entry in left_out:
            reasons[entry["reason"]] = reasons.get(entry["reason"], 0) + 1
        written = sum(s["pairs"] for s in shards)
        if written + len(left_out) != records_in:
            raise CutError(f"counts do not reconcile: {records_in} records in, {written} pairs written, {len(left_out)} left out")
        release = {"release_version": 1, "role": "dpo_pairs", "record_schema": record_format.SCHEMA, "pins": {**pins, "tokenizer_sha256": tokenizer_sha256},
                   "vocab_size": vocab_size, "eos_id": eos, "stop_id": stop, "allowed_special_ids": sorted(allowed), "max_tokens": max_tokens,
                   "inputs": inputs, "records_in": records_in, "pairs": written, "documents": 2 * written, "tokens": sum(s["token_count"] for s in shards),
                   "trained_tokens": sum(s["trained_tokens"] for s in shards), "left_out_by_reason": dict(sorted(reasons.items())),
                   "left_out": left_out, "shards": shards}
        tmp = stage / (pc.RELEASE_FILE + ".tmp")
        tmp.write_text(json.dumps(release, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, stage / pc.RELEASE_FILE)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    if out_dir.is_dir():
        out_dir.rmdir()                  # an empty folder that was asked for: the rename needs the name free
    os.replace(stage, out_dir)
    return release


def _list_pairs(buffer: list[dict], row_entries: list[dict], shard_id: str, left_out: list[dict]) -> list[dict]:
    """Turn the writer's per-row `left_out` entries into one entry per pair, and return the documents of the pairs that did not fit (for the next shard).
    The buffer holds the two documents of each pair next to each other, so row i belongs to pair i // 2. A pair's reason is the one of the side that
    failed on its own; the partner's `pair_partner_left_out` is only used when nothing else is named."""
    by_pair: dict[int, list[str]] = {}
    for entry in row_entries:
        by_pair.setdefault(entry["index"] // 2, []).append(entry["reason"])
    carry: list[dict] = []
    for p in sorted(by_pair):
        why = [r for r in by_pair[p] if r != PARTNER] or [PARTNER]
        if why[0] == "does_not_fit":
            carry += [buffer[2 * p], buffer[2 * p + 1]]
        else:
            left_out.append({"id": buffer[2 * p]["pair_id"], "reason": why[0], "shard": shard_id})
    return carry


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", action="append", required=True, metavar="FILE", help="a .jsonl or .jsonl.gz of preference-pair-v1 records (repeat for several)")
    ap.add_argument("--out", required=True, help="the shard folder: must not exist, or be empty (staged in <out>.tmp and renamed when complete)")
    ap.add_argument("--dictionary", required=True, help="the dictionary folder: its tokenizer_p1536.json gives the nine marker ids and tokenizer_sha256")
    ap.add_argument("--dictionary-sha256", required=True, help="the dictionary digest, written to the manifests (the records carry none)")
    ap.add_argument("--encoder-sha256", required=True, help="the encoder digest, written to the manifests (the records carry none)")
    ap.add_argument("--vocab-size", required=True, type=int, help="the number of valid ids of the dictionary (not the padded head width)")
    ap.add_argument("--max-tokens", type=int, default=pc.DEFAULT_MAX_TOKENS, help="tokens per shard (default %(default)s)")
    ap.add_argument("--name", default="pairs", help="shard name prefix (default %(default)s)")
    args = ap.parse_args(argv)
    tok = Path(args.dictionary) / "tokenizer_p1536.json"
    if not tok.is_file():
        raise CutError(f"{tok}: no such file")
    release = cut_pairs(args.pairs, args.out, tokenizer_sha256=ps.sha256_file(tok), dictionary_sha256=args.dictionary_sha256, encoder_sha256=args.encoder_sha256,
                        vocab_size=args.vocab_size, dictionary_dir=args.dictionary, name=args.name, max_tokens=args.max_tokens)
    print(json.dumps({k: release[k] for k in ("records_in", "pairs", "tokens", "trained_tokens", "left_out_by_reason")} | {"shards": len(release["shards"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
