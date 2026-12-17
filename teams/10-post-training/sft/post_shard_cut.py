#!/usr/bin/env python3
"""Cut `sft-record-v1` records into post-training shards (G10; spec: docs/post_training_shard_spec_v1.md, section 6).

    python post_shard_cut.py --records set_a.jsonl --records set_b.jsonl.gz --out shards/ \\
        --dictionary-sha256 HEX --encoder-sha256 HEX (--tokenizer-sha256 HEX | --dictionary DIR) [--max-tokens N] [--name post] [--workers N]

The records are what `sft/convert.py` writes on the native route. Every record is checked with `native_codec.validate_record` against the two
pins you give (the dictionary and the encoder digests); the records' own provenance is never trusted for them. A record from another
dictionary or encoder stops the run. A record that fails the check, or that `post_shard.write_shard` leaves out (a repeated id, a document
with no target, a special id that is not a chat marker, ...), is listed with its reason in `release.manifest`, never dropped silently. That holds
also when every document of a buffer is refused: they are listed and the run goes on.

The chat markers are the eight of `sft/sft_mix_proposal.md` plus the end-of-text id, by name, and their ids are read from the records' codec
provenance (every record must carry the same vocabulary size and markers; the nine ids must be different and inside the vocabulary). With
`--dictionary DIR` each id is also compared with the one in the dictionary's `tokenizer_p1536.json`, and a difference stops the run. `tokenizer_sha256` is Team 1's: the sha256 of the
`tokenizer_p1536.json` file inside the dictionary folder (`--dictionary DIR` computes it), or the hex digest given with `--tokenizer-sha256`.
It has no default: the records do not carry it.

The shards are named `<name>-000000`, `<name>-000001`, ... and hold at most `--max-tokens` tokens each (default 16,777,216; the rows of one
shard are held in memory). A document that does not fit goes to the next shard. Ids are unique across the whole release. Every shard is re-read against its source rows by `write_shard` before it counts.

`--workers N` (default 1) parses and checks the records in N worker processes while this process packs and writes the shards. The output is the same
as with 1, byte for byte, and so are the refusals: the batches of lines come back in file order and every order-dependent step (the first record's
vocabulary, repeated ids, the shard buffer) runs here, so the first bad record in file order is the one that stops the run. The packing and the
shard writing stay in one process. The workers are started with `spawn`, so a script that calls `cut_records(..., workers=N)` needs its
`if __name__ == "__main__":` guard.

The cut is staged in `<out>.tmp` and renamed to `<out>` only when every shard and `release.manifest` are written, so a run that stops leaves no
partial release at `<out>` (and the shard route of `sft_g5.py`, which finds shards with `list_shards` alone, never sees one). `<out>` must not
exist, or be an empty folder. A `<out>.tmp` left by an earlier stopped run is removed when it holds only this command's own files, else the
command stops and leaves it alone.

`release.manifest` (JSON, not named `*.json` so that `post_shard.list_shards` does not read it as a shard) holds the pins, each shard's manifest
sha256, the counts, the left-out documents by reason with their ids, and the sha256 of each input file. It holds ids and hashes only, no text.

Only the `sft` role is cut here: the RL-prompt and DPO records are other record formats, and the spec's section 3 says what they need.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import json
import multiprocessing
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import post_shard as ps  # noqa: E402

CHAT_MARKERS = ("<|im_start|>", "<|im_end|>", "<|think|>", "<|/think|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>")
EOS_NAME = "<|endoftext|>"
DEFAULT_MAX_TOKENS = 1 << 24
RELEASE_FILE = "release.manifest"
NO_DOCUMENT = "no document to write"          # post_shard.write_shard's refusal when every document of a buffer is left out
DOC_KEYS = ("id", "set", "effort", "content_sha256", "input_ids", "loss_mask")
HEX64 = set("0123456789abcdef")
BATCH_BYTES = 1 << 22                         # lines are read in batches of about this many bytes (or BATCH_LINES lines) and prepared one batch at a time
BATCH_LINES = 1024


class CutError(SystemExit):
    """A refusal that stops the run before or between shards (the message is the whole explanation)."""


def _hex(value, what: str) -> str:
    if not (isinstance(value, str) and len(value) == 64 and set(value) <= HEX64):
        raise CutError(f"{what} must be a lower-case hex sha256")
    return value


def _lines(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                yield number, line


def _codec_info(rec: dict, where: str) -> dict:
    codec = (rec.get("provenance") or {}).get("codec") if isinstance(rec.get("provenance"), dict) else None
    if not isinstance(codec, dict):
        raise CutError(f"{where}: the record has no codec provenance")
    markers, vocab = codec.get("markers"), codec.get("vocab_size")
    missing = [m for m in (*CHAT_MARKERS, EOS_NAME) if not isinstance(markers, dict) or not isinstance(markers.get(m), int) or isinstance(markers.get(m), bool)]
    if missing:
        raise CutError(f"{where}: the codec provenance has no id for {missing}")
    names = (*CHAT_MARKERS, EOS_NAME)
    ids = [markers[m] for m in names]
    if len(set(ids)) != len(ids):
        raise CutError(f"{where}: the codec provenance gives one id to more than one of the nine markers {ids}")
    if isinstance(vocab, int) and not isinstance(vocab, bool) and not all(0 <= i < vocab for i in ids):
        raise CutError(f"{where}: a marker id is outside the vocabulary of {vocab}")
    return {"vocab_size": vocab, "markers": dict(markers), "dictionary_sha256": codec.get("dictionary_sha256"), "encoder_sha256": codec.get("encoder_sha256")}


def _prepare(name: str, batch: list, pins: dict) -> list[tuple]:
    """The order-free part of reading records, for one batch of `(line number, line)` of the file `name`: parse, check the shape, the codec provenance, the
    pins and `validate_record`. Pure, so a worker process can run it; the order-dependent steps stay in `cut_records`. One tuple per line, in order:
    `("stop", message)` ends the batch (the run stops at it, in file order); `("rec", number, key, rid, detail, doc, n)` otherwise, where `key` is
    `(vocab_size, markers)` of the record's codec (None when it equals the previous record's of this batch), `detail` the `validate_record` message of an invalid record
    (else None), `doc` the row kept for the shard and `n` its tokens plus the EOS."""
    import native_codec as nc  # noqa: PLC0415  validate_record: the one rule for what a valid record is
    out: list[tuple] = []
    previous = None
    for number, line in batch:
        where = f"{name} line {number}"
        try:
            rec = json.loads(line)
        except ValueError:
            out.append(("stop", f"{where}: not JSON"))
            break
        if not isinstance(rec, dict):
            out.append(("stop", f"{where}: a record must be a JSON object"))
            break
        try:
            this = _codec_info(rec, where)
        except CutError as exc:
            out.append(("stop", str(exc.code)))
            break
        if (this["dictionary_sha256"], this["encoder_sha256"]) != (pins["dictionary_sha256"], pins["encoder_sha256"]):
            out.append(("stop", f"{where}: the record was made with another dictionary or encoder than the pins given"))
            break
        key = (this["vocab_size"], this["markers"])
        shown, previous = (None if key == previous else key), key
        rid = rec.get("id")
        try:
            nc.validate_record(rec, expect_codec=pins)
        except ValueError as exc:
            out.append(("rec", number, shown, rid if isinstance(rid, str) else None, str(exc)[:160], None, 0))
            continue
        out.append(("rec", number, shown, rid, None, {k: rec.get(k) for k in DOC_KEYS}, len(rec["input_ids"]) + 1))
    return out


def _batches(paths: list[Path], inputs: list[dict]):
    """`(file name, [(line number, line), ...])` in file order; appends each file's name and sha256 to `inputs` as it is reached. A read error is
    yielded in its place as `(None, exception)` after the lines that came before it, so that it is raised in file order like any other."""
    for path in paths:
        batch, size = [], 0
        try:
            inputs.append({"file": path.name, "sha256": ps.sha256_file(path)})
            for number, line in _lines(path):
                batch.append((number, line))
                size += len(line)
                if size >= BATCH_BYTES or len(batch) >= BATCH_LINES:
                    yield path.name, batch
                    batch, size = [], 0
        except Exception as exc:                    # noqa: BLE001  an unreadable file: raised in order, with the lines before it handled first
            if batch:
                yield path.name, batch
            yield None, exc
            return
        if batch:
            yield path.name, batch


def _prepared(batches, pins: dict, workers: int):
    """`(file name, _prepare of that batch)` for every batch, in the order of the batches, in this process or in `workers` worker processes (at most twice as
    many batches are in flight). A read error comes as `(None, exception)`."""
    if workers == 1:
        for name, batch in batches:
            yield (None, batch) if name is None else (name, _prepare(name, batch, pins))
        return
    pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
    pending: collections.deque = collections.deque()

    def take():
        name, what = pending.popleft()
        return name, (what.result() if isinstance(what, concurrent.futures.Future) else what)
    try:
        for name, batch in batches:
            pending.append((None, batch) if name is None else (name, pool.submit(_prepare, name, batch, pins)))
            while len(pending) >= 2 * workers:
                yield take()
        while pending:
            yield take()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _dictionary_marker_ids(dictionary_dir) -> dict[str, int]:
    """The nine marker ids as the dictionary's own `tokenizer_p1536.json` gives them (its added tokens), or a CutError."""
    tok = Path(dictionary_dir) / "tokenizer_p1536.json"
    if not tok.is_file():
        raise CutError(f"{tok}: no such file")
    try:
        added = json.loads(tok.read_text(encoding="utf-8")).get("added_tokens", [])
        have = {t["content"]: int(t["id"]) for t in added}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise CutError(f"{tok}: cannot read its added tokens") from None
    missing = [m for m in (*CHAT_MARKERS, EOS_NAME) if m not in have]
    if missing:
        raise CutError(f"{tok}: the dictionary's tokenizer has no id for {missing}, so the records' marker ids cannot be checked")
    return {m: have[m] for m in (*CHAT_MARKERS, EOS_NAME)}


def _staging_folder(out_dir: Path, name: str) -> Path:
    """`<out>.tmp`, empty and ready. An earlier stopped run's own files are cleared; anything else stops the command and is left alone."""
    stage = out_dir.with_name(out_dir.name + ".tmp")
    if stage.exists() or stage.is_symlink():
        ours = stage.is_dir() and not stage.is_symlink() and all(
            f.is_file() and not f.is_symlink() and (f.name.startswith(f"{name}-") or f.name in (RELEASE_FILE, RELEASE_FILE + ".tmp")) for f in stage.iterdir())
        if not ours:
            raise CutError(f"{stage} exists and holds more than a stopped cut of this command; move it away (nothing was deleted)")
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    return stage


def cut_records(records, out_dir, *, tokenizer_sha256: str, dictionary_sha256: str, encoder_sha256: str, name: str = "post",
                max_tokens: int = DEFAULT_MAX_TOKENS, role: str = "sft", dictionary_dir=None, workers: int = 1) -> dict:
    """Write the shards and `release.manifest`; returns the release dict. `records` are paths (.jsonl or .jsonl.gz).
    The cut is staged in `<out_dir>.tmp` and renamed to `out_dir` at the end. `dictionary_dir`, when given, is where the marker ids are checked.
    `workers` is the number of processes that parse and check the records; the shards, `release.manifest` and every refusal are the same for any number."""
    if role != "sft":
        raise CutError(f"role {role!r}: only the `sft` role is cut from sft-record-v1 records")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise CutError("--max-tokens must be a positive integer")
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise CutError("--workers must be a positive integer")
    if not name or any(c in name for c in "/\\ ") or name.startswith("."):
        raise CutError(f"--name {name!r} is not a plain file name prefix")
    tokenizer_sha256, dictionary_sha256, encoder_sha256 = (_hex(tokenizer_sha256, "tokenizer_sha256"), _hex(dictionary_sha256, "dictionary_sha256"),
                                                          _hex(encoder_sha256, "encoder_sha256"))
    paths = [Path(p) for p in records]
    if not paths:
        raise CutError("no --records file given")
    for p in paths:
        if not p.is_file():
            raise CutError(f"{p}: no such file")
    out_dir = Path(out_dir)
    if out_dir.exists() or out_dir.is_symlink():
        if not out_dir.is_dir() or out_dir.is_symlink() or any(out_dir.iterdir()):
            raise CutError(f"{out_dir} already exists and is not an empty folder: nothing is overwritten")
    expected_markers = _dictionary_marker_ids(dictionary_dir) if dictionary_dir is not None else None
    pins = {"dictionary_sha256": dictionary_sha256, "encoder_sha256": encoder_sha256}

    stage = _staging_folder(out_dir, name)
    try:
        info: dict | None = None
        seen: set[str] = set()
        buffer: list[dict] = []
        tokens = 0
        shards: list[dict] = []
        left_out: list[dict] = []
        records_in = 0

        def flush() -> None:
            nonlocal buffer, tokens
            n = len(shards)
            try:
                manifest = ps.write_shard(stage, f"{name}-{n:06d}", buffer, role=role, tokenizer_sha256=tokenizer_sha256, vocab_size=info["vocab_size"],
                                          eos_id=info["markers"][EOS_NAME], allowed_special_ids=[info["markers"][m] for m in (*CHAT_MARKERS, EOS_NAME)],
                                          special_ids=sorted(set(info["markers"].values())), dictionary_sha256=dictionary_sha256, encoder_sha256=encoder_sha256,
                                          max_tokens=max_tokens)
            except ps.ShardError as exc:
                if str(exc) != NO_DOCUMENT:
                    raise CutError(f"{name}-{n:06d}: {exc}") from None
                # every document of this buffer is refused: list each with the writer's own reason and go on (never dropped silently)
                eos = info["markers"][EOS_NAME]
                allowed = {info["markers"][m] for m in (*CHAT_MARKERS, EOS_NAME)}
                specials = set(info["markers"].values()) | allowed | {eos}
                for doc in buffer:
                    why = ps.check_document(doc, role, info["vocab_size"], allowed, specials, eos) or "too_long_for_a_shard"
                    left_out.append({"id": doc["id"], "reason": why, "shard": f"{name}-{n:06d}"})
                buffer, tokens = [], 0
                return
            carry = []
            for entry in manifest["left_out"]:
                if entry["reason"] == "does_not_fit":
                    carry.append(buffer[entry["index"]])
                else:
                    left_out.append({"id": entry["id"], "reason": entry["reason"], "shard": manifest["shard_id"]})
            shards.append({"shard_id": manifest["shard_id"], "manifest_sha256": ps.sha256_file(stage / f"{manifest['shard_id']}.json"),
                           "documents": manifest["documents"], "token_count": manifest["token_count"], "trained_tokens": manifest["trained_tokens"]})
            buffer, tokens = carry, sum(len(d["input_ids"]) + 1 for d in carry)

        inputs: list[dict] = []
        for file_name, items in _prepared(_batches(paths, inputs), pins, workers):        # not `name`: that is the shard prefix flush() uses
            if file_name is None:
                raise items
            for item in items:
                if item[0] == "stop":
                    raise CutError(item[1])
                _, number, key, rid, detail, doc, n = item
                where = f"{file_name} line {number}"
                records_in += 1
                if key is not None:
                    if info is None:
                        differ = sorted(m for m in (expected_markers or {}) if key[1].get(m) != expected_markers[m])
                        if differ:
                            raise CutError(f"{where}: the records' ids for {differ} differ from the dictionary's tokenizer_p1536.json")
                        info = {"vocab_size": key[0], "markers": dict(key[1])}
                    elif (key[0], key[1]) != (info["vocab_size"], info["markers"]):
                        raise CutError(f"{where}: the vocabulary size or the markers differ from the first record's")
                if detail is not None:
                    left_out.append({"id": rid, "reason": "invalid_record", "detail": detail})
                    continue
                if rid in seen:
                    left_out.append({"id": rid, "reason": "duplicate_id"})
                    continue
                seen.add(rid)
                buffer.append(doc)
                tokens += n
                while tokens >= max_tokens:
                    flush()
        while buffer:
            flush()
        if not shards:
            raise CutError("no record could be written: " + (f"{len(left_out)} were left out" if left_out else "the files held no records"))

        reasons: dict[str, int] = {}
        for entry in left_out:
            reasons[entry["reason"]] = reasons.get(entry["reason"], 0) + 1
        documents = sum(s["documents"] for s in shards)
        if documents + len(left_out) != records_in:
            raise CutError(f"counts do not reconcile: {records_in} records in, {documents} written, {len(left_out)} left out")
        release = {"release_version": 1, "role": role, "record_schema": "sft-record-v1",
                   "pins": {**pins, "tokenizer_sha256": tokenizer_sha256}, "vocab_size": info["vocab_size"], "eos_id": info["markers"][EOS_NAME],
                   "allowed_special_ids": sorted(info["markers"][m] for m in (*CHAT_MARKERS, EOS_NAME)), "max_tokens": max_tokens,
                   "inputs": inputs, "records_in": records_in, "documents": documents, "tokens": sum(s["token_count"] for s in shards),
                   "trained_tokens": sum(s["trained_tokens"] for s in shards), "left_out_by_reason": dict(sorted(reasons.items())),
                   "left_out": left_out, "shards": shards}
        tmp = stage / (RELEASE_FILE + ".tmp")
        tmp.write_text(json.dumps(release, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, stage / RELEASE_FILE)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    if out_dir.is_dir():
        out_dir.rmdir()                  # an empty folder that was asked for: the rename needs the name free
    os.replace(stage, out_dir)
    return release


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", action="append", required=True, metavar="FILE", help="a .jsonl or .jsonl.gz of sft-record-v1 records (repeat for several)")
    ap.add_argument("--out", required=True, help="the shard folder: must not exist, or be empty (staged in <out>.tmp and renamed when complete)")
    ap.add_argument("--dictionary-sha256", required=True, help="the dictionary digest the records must carry")
    ap.add_argument("--encoder-sha256", required=True, help="the encoder digest the records must carry")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--tokenizer-sha256", help="Team 1's tokenizer_sha256: the sha256 of tokenizer_p1536.json inside the dictionary")
    group.add_argument("--dictionary", help="the dictionary folder: the sha256 of its tokenizer_p1536.json is used")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="tokens per shard (default %(default)s)")
    ap.add_argument("--name", default="post", help="shard name prefix (default %(default)s)")
    ap.add_argument("--workers", type=int, default=1, help="processes that parse and check the records (default %(default)s); the output is the same for any number")
    args = ap.parse_args(argv)
    if args.dictionary:
        tok = Path(args.dictionary) / "tokenizer_p1536.json"
        if not tok.is_file():
            raise CutError(f"{tok}: no such file")
        args.tokenizer_sha256 = ps.sha256_file(tok)
    release = cut_records(args.records, args.out, tokenizer_sha256=args.tokenizer_sha256, dictionary_sha256=args.dictionary_sha256,
                          encoder_sha256=args.encoder_sha256, name=args.name, max_tokens=args.max_tokens, dictionary_dir=args.dictionary, workers=args.workers)
    print(json.dumps({k: release[k] for k in ("records_in", "documents", "tokens", "trained_tokens", "left_out_by_reason")} | {"shards": len(release["shards"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
