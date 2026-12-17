#!/usr/bin/env python3
"""Write and read post-training shards with a per-token loss mask (G10; spec: docs/post_training_shard_spec_v1.md).

A shard is Team 1's shard (`<id>.bin`, `<id>.idx.npy`, `<id>.docs.parquet`) plus `<id>.mask` and a manifest `<id>.json`.
This module is the writer, the reader and the parity check of the spec's sections 2, 4 and 6. It changes no other team's file.

    write_shard(out_dir, shard_id, docs, **pins)   one shard from documents (the rows of `sft-record-v1` records)
    open_shard(out_dir, shard_id)                  a checked reader: tokens, mask bits, boundaries, labels with -100
    check_shard(out_dir, shard_id, docs)           re-read the shard and compare every document with its source row

A document is a dict with `id`, `input_ids`, `loss_mask`, and optionally `set`, `effort`, `content_sha256`, `pair_id`. A shard has one role
(the manifest's `role`): `sft`, `rl_prompts` or `dpo_pairs` (the spec's section 3). Each document has a role of its own in `.docs.parquet`:
`sft`, `rl_prompt`, or `dpo_chosen` / `dpo_rejected` (a DPO document carries it in its `role` field). Every file is written to `<name>.tmp` and
renamed, and the manifest is renamed last: a shard without a manifest is not a shard (the spec's failure model).

    pair_docs(record)                              the two documents of a `preference-pair-v1` record (chosen, then rejected)
    prompt_doc(id, prompt_ids, ...)                one RL prompt document: the serving prefix, every mask bit 0
    read_pairs(out_dir)                            the pairs of `dpo_pairs` shards, checked: adjacent, same `pair_id`, same prompt
    read_prompts(out_dir)                          the serving prefixes of `rl_prompts` shards (the terminal EOS removed)

RL prompts and DPO pairs follow the same rules as SFT documents (one terminal EOS, the first token never trains, ids inside the vocabulary,
no chat marker the dictionary does not allow) and add their own: an RL prompt has no target; a DPO pair is two documents, `dpo_chosen` then
`dpo_rejected`, with one `pair_id`, the same prompt and different completions, each with at least one target. A pair is written whole or left out
whole (a half pair is not a pair), and it is never split across shards.

`.mask`: 1,024-byte header (256 little-endian int32: magic 20261026, version 1, token count, sha256 of the `.bin` payload in
slots 3 to 10, zeros), then ceil(tokens / 8) bytes. Token i is bit i % 8 (least significant first) of byte i // 8.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

BIN_MAGIC, BIN_VERSION = 20261025, 2          # Team 1's shard header (shard_format_v1.md)
MASK_MAGIC, MASK_VERSION = 20261026, 1
HEADER_BYTES = 1024
IGNORE = -100
ROLES = ("sft", "rl_prompt", "dpo_chosen", "dpo_rejected")           # the role of a document (`.docs.parquet`)
SHARD_ROLES = ("sft", "rl_prompts", "dpo_pairs")                       # the role of a shard (the manifest), spec section 3
MANIFEST_VERSION = 1


class ShardError(ValueError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---- the mask bits

def pack_bits(mask) -> bytes:
    """One bit per entry, token i at bit i % 8 (least significant first) of byte i // 8; bits past the end are zero."""
    return np.packbits(np.asarray(mask, dtype=np.uint8), bitorder="little").tobytes()


def unpack_bits(data: bytes, start: int, end: int) -> np.ndarray:
    """Bits [start, end) as uint8 0/1."""
    if not 0 <= start <= end <= len(data) * 8:
        raise ShardError(f"bits {start}..{end} are outside the {len(data) * 8} stored")
    first, last = start // 8, (end + 7) // 8
    bits = np.unpackbits(np.frombuffer(data[first:last], dtype=np.uint8), bitorder="little")
    return bits[start - first * 8:end - first * 8].copy()


def _header(magic: int, version: int, count: int, sha_hex: str | None) -> bytes:
    h = np.zeros(256, dtype="<i4")
    h[0], h[1], h[2] = magic, version, count
    if sha_hex:
        raw = bytes.fromhex(sha_hex)
        if len(raw) != 32:
            raise ShardError("a sha256 is 32 bytes")
        h[3:11] = np.frombuffer(raw, dtype="<i4")
    return h.tobytes()


def _header_sha(header: np.ndarray) -> str:
    return header[3:11].astype("<i4").tobytes().hex()


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


# ---- the writer

def check_document(doc: dict, role: str, vocab_size: int, allowed_special: set[int], special_ids: set[int], eos_id: int) -> str | None:
    """None when the document can be written, else the reason it is left out."""
    ids, mask = doc.get("input_ids"), doc.get("loss_mask")
    if not isinstance(ids, (list, tuple)) or not isinstance(mask, (list, tuple)) or len(ids) != len(mask) or len(ids) == 0:
        return "bad_record"
    if any(not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < vocab_size for x in ids):
        return "id_out_of_range"
    if any(m not in (0, 1) or isinstance(m, bool) for m in mask):
        return "bad_record"
    body = ids[:-1] if ids[-1] == eos_id else ids
    if any(x in special_ids and x not in allowed_special for x in body):
        return "disallowed_special_id"
    if any(x == eos_id for x in body):
        return "eos_inside"
    targets = sum(mask[1:])                         # the writer clears bit 0 (nothing precedes the first token), so a target at token 0 is not one
    if role == "sft" and targets == 0:
        return "zero_targets"                       # the SFT readers refuse such a record
    if role in ("dpo_chosen", "dpo_rejected") and targets == 0:
        return "zero_targets"
    if role == "rl_prompt" and sum(mask) != 0:
        return "prompt_has_targets"                 # nothing of a prompt is trained
    return None


def _doc_role(doc: dict, shard_role: str) -> str | None:
    """The role a document has in a shard of `shard_role`: fixed by the shard for `sft` and `rl_prompts` (and for the single-side `dpo_chosen` and
    `dpo_rejected` shards of #2101), named by the document itself in a `dpo_pairs` shard (None when it names none of the two)."""
    if shard_role == "sft":
        return "sft"
    if shard_role == "rl_prompts":
        return "rl_prompt"
    if shard_role == "dpo_pairs":
        r = doc.get("role")
        return r if r in ("dpo_chosen", "dpo_rejected") else None
    return shard_role


def _normalised(doc: dict, eos_id: int) -> tuple[list[int], list[int]]:
    """The ids and mask bits of a document as they are stored: one terminal EOS (appended with bit 0), bit 0 of the first token cleared."""
    ids, mask = list(doc["input_ids"]), list(doc["loss_mask"])
    if ids[-1] != eos_id:
        ids.append(eos_id)
        mask.append(0)
    mask[0] = 0
    return ids, mask


def _first_target(mask: list[int]) -> int:
    return next(t for t in range(1, len(mask)) if mask[t])


def _pair_units(docs: Sequence[dict]) -> list[tuple[int, ...]]:
    """Source row indices as units: `(i, i + 1)` when row i is a `dpo_chosen` document and row i + 1 the `dpo_rejected` one with the same non-empty `pair_id`,
    else `(i,)`, a row that belongs to no pair."""
    units: list[tuple[int, ...]] = []
    i = 0
    while i < len(docs):
        a, b = docs[i], docs[i + 1] if i + 1 < len(docs) else None
        if (isinstance(a, dict) and isinstance(b, dict) and a.get("role") == "dpo_chosen" and b.get("role") == "dpo_rejected"
                and isinstance(a.get("pair_id"), str) and a["pair_id"] and a["pair_id"] == b.get("pair_id")):
            units.append((i, i + 1))
            i += 2
        else:
            units.append((i,))
            i += 1
    return units


def _pair_reason(chosen: dict, rejected: dict, eos_id: int, seen_pairs: set[str]) -> str | None:
    """The reason a pair whose two sides are each fine cannot be written, else None."""
    if chosen["pair_id"] in seen_pairs:
        return "duplicate_pair_id"
    if chosen["id"] == rejected["id"]:
        return "duplicate_id"
    ids_c, mask_c = _normalised(chosen, eos_id)
    ids_r, mask_r = _normalised(rejected, eos_id)
    pc, pr = _first_target(mask_c), _first_target(mask_r)       # the prompt is what comes before the first target; both sides have one (zero_targets)
    if pc != pr or ids_c[:pc] != ids_r[:pr]:
        return "prompt_differs"
    if ids_c[pc:] == ids_r[pr:]:
        return "identical_branches"
    return None


def _plan(docs: Sequence[dict], shard_role: str, vocab_size: int, allowed: set[int], specials: set[int], eos_id: int, max_tokens: int):
    """Decide, row by row, what is written: `(kept, left_out, total_tokens)`. A unit is one row, or in a `dpo_pairs` shard a pair: both rows of a pair are kept or
    both are left out (the side that is wrong gets its own reason, the other `pair_partner_left_out`), and a pair that does not fit the shard moves to the next one whole."""
    seen: set[str] = set()
    seen_pairs: set[str] = set()
    kept: list[dict] = []
    left_out: list[dict] = []
    total = 0
    for unit in (_pair_units(docs) if shard_role == "dpo_pairs" else [(i,) for i in range(len(docs))]):
        reasons: dict[int, str | None] = {}
        for i in unit:
            doc = docs[i]
            doc_id, doc_role = doc.get("id"), _doc_role(doc, shard_role)
            if shard_role == "dpo_pairs" and len(unit) == 1:
                reasons[i] = "unpaired"
            elif doc_role is None:
                reasons[i] = "bad_role"
            elif not isinstance(doc_id, str) or not doc_id:
                reasons[i] = "bad_record"
            elif doc_id in seen:
                reasons[i] = "duplicate_id"
            else:
                reasons[i] = check_document(doc, doc_role, vocab_size, allowed, specials, eos_id)
        if len(unit) == 2:
            if any(reasons.values()):
                reasons = {i: reasons[i] or "pair_partner_left_out" for i in unit}
            else:
                reason = _pair_reason(docs[unit[0]], docs[unit[1]], eos_id, seen_pairs)
                reasons = {i: reason for i in unit}
        if all(r is None for r in reasons.values()):
            n = sum(len(docs[i]["input_ids"]) + (0 if docs[i]["input_ids"][-1] == eos_id else 1) for i in unit)
            if n > max_tokens:
                reasons = {i: "too_long_for_a_shard" for i in unit}
            elif total + n > max_tokens:
                reasons = {i: "does_not_fit" for i in unit}            # the caller starts the next shard with it
        if any(r is not None for r in reasons.values()):
            for i in unit:
                doc_id = docs[i].get("id")
                left_out.append({"id": doc_id if isinstance(doc_id, str) else None, "index": i, "reason": reasons[i]})
            continue
        for i in unit:
            doc = docs[i]
            seen.add(doc["id"])
            ids, mask = _normalised(doc, eos_id)
            kept.append({"doc": doc, "ids": ids, "mask": mask, "role": _doc_role(doc, shard_role)})
            total += len(ids)
        if len(unit) == 2:
            seen_pairs.add(docs[unit[0]]["pair_id"])
    return kept, left_out, total


def write_shard(out_dir, shard_id: str, docs: Sequence[dict], *, role: str, tokenizer_sha256: str, vocab_size: int, eos_id: int,
                allowed_special_ids: Sequence[int], special_ids: Sequence[int], dictionary_sha256: str | None = None,
                encoder_sha256: str | None = None, record_schema: str = "sft-record-v1", max_tokens: int = 1 << 26) -> dict:
    """Write one shard. `role` is the shard's role (`sft`, `rl_prompts` or `dpo_pairs`), or one of the single-side names of #2101 (`rl_prompt`, which gives
    `rl_prompts`; `dpo_chosen` and `dpo_rejected`, which keep their name). A `dpo_pairs` shard takes the documents of `pair_docs` (chosen then rejected, in pairs); an
    `rl_prompts` shard takes those of `prompt_doc`. Returns the manifest. Documents that cannot be written are listed with a reason (`left_out`), never dropped silently:
    `records_in == documents + len(left_out)` is checked before anything is renamed into place, and the finished shard is re-read and compared with the source rows (`check_shard`) before this returns; a shard that fails is removed. Each `left_out` entry carries the source row's `index`. `special_ids` is every special id of the dictionary; the ones not in `allowed_special_ids` may not occur in a document. A document gets one terminal EOS (the
    record's own when its last id is the EOS, else appended with mask 0); the first token of every document has mask bit 0."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    if role not in (*SHARD_ROLES, *ROLES):
        raise ShardError(f"role {role!r} is not one of {(*SHARD_ROLES, *ROLES)}")
    shard_role = "rl_prompts" if role == "rl_prompt" else role           # `rl_prompt` (the name of #2101) is the same shard role as `rl_prompts`
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed, specials = set(allowed_special_ids), set(special_ids) | set(allowed_special_ids) | {eos_id}
    kept, left_out, total = _plan(docs, shard_role, vocab_size, allowed, specials, eos_id, max_tokens)
    if len(kept) + len(left_out) != len(docs):
        raise ShardError("records in do not equal documents written plus left out")
    if not kept:
        raise ShardError("no document to write")
    tokens = np.fromiter((x for k in kept for x in k["ids"]), dtype="<u4", count=total)
    mask_all = np.fromiter((m for k in kept for m in k["mask"]), dtype=np.uint8, count=total)
    starts = np.zeros(len(kept) + 1, dtype=np.int64)
    np.cumsum([len(k["ids"]) for k in kept], out=starts[1:])
    payload = tokens.tobytes()
    bin_bytes = _header(BIN_MAGIC, BIN_VERSION, total, tokenizer_sha256) + payload
    bin_sha = sha256_bytes(payload)
    mask_bytes = _header(MASK_MAGIC, MASK_VERSION, total, bin_sha) + pack_bits(mask_all)
    idx_tmp = out_dir / f"{shard_id}.idx.npy.tmp"
    with open(idx_tmp, "wb") as handle:
        np.save(handle, starts)
    cols = {
        "doc_id": [k["doc"]["id"] for k in kept],
        "n_tokens": [len(k["ids"]) for k in kept],
        "record_id": [k["doc"]["id"] for k in kept],
        "set_id": [k["doc"].get("set") for k in kept],
        "content_sha256": [k["doc"].get("content_sha256") for k in kept],
        "effort": [k["doc"].get("effort") for k in kept],
        "n_trained": [int(sum(k["mask"])) for k in kept],
        "role": [k["role"] for k in kept],
        "pair_id": [k["doc"].get("pair_id") for k in kept],
    }
    docs_tmp = out_dir / f"{shard_id}.docs.parquet.tmp"
    pq.write_table(pa.table(cols), docs_tmp)
    _write_atomic(out_dir / f"{shard_id}.bin", bin_bytes)
    _write_atomic(out_dir / f"{shard_id}.mask", mask_bytes)
    os.replace(idx_tmp, out_dir / f"{shard_id}.idx.npy")
    os.replace(docs_tmp, out_dir / f"{shard_id}.docs.parquet")
    manifest = {
        "manifest_version": MANIFEST_VERSION, "shard_id": shard_id, "role": shard_role, "record_schema": record_schema,
        "documents": len(kept), "token_count": total, "trained_tokens": int(mask_all.sum()),
        "records_in": len(docs), "left_out": left_out, **({"pairs": len(kept) // 2} if shard_role == "dpo_pairs" else {}),
        "tokenizer_sha256": tokenizer_sha256, "dictionary_sha256": dictionary_sha256, "encoder_sha256": encoder_sha256,
        "vocab_size": vocab_size, "eos_id": eos_id, "allowed_special_ids": sorted(allowed),
        "bin_payload_sha256": bin_sha, "bin_sha256": sha256_file(out_dir / f"{shard_id}.bin"),
        "mask_sha256": sha256_file(out_dir / f"{shard_id}.mask"),
        "idx_sha256": sha256_file(out_dir / f"{shard_id}.idx.npy"),
        "docs_sha256": sha256_file(out_dir / f"{shard_id}.docs.parquet"),
    }
    _write_atomic(out_dir / f"{shard_id}.json", (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    try:                                            # spec section 6.5: the parity re-read is always on; a shard that fails it is not left behind
        check_shard(out_dir, shard_id, docs, expect_tokenizer_sha256=tokenizer_sha256, expect_dictionary_sha256=dictionary_sha256,
                    expect_encoder_sha256=encoder_sha256, expect_vocab_size=vocab_size)
    except Exception:
        for suffix in (".json", ".bin", ".mask", ".idx.npy", ".docs.parquet"):
            (out_dir / f"{shard_id}{suffix}").unlink(missing_ok=True)
        raise
    return manifest


# ---- the reader

class Shard:
    """A checked shard. `doc(i)` gives the ids and mask bits of document i; `labels(i)` the targets with -100 where the bit is 0."""

    def __init__(self, tokens: np.ndarray, mask_data: bytes, starts: np.ndarray, manifest: dict):
        self.tokens, self._mask, self.starts, self.manifest = tokens, mask_data, starts, manifest

    def __len__(self) -> int:
        return len(self.starts) - 1

    def doc(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = int(self.starts[i]), int(self.starts[i + 1])
        return np.asarray(self.tokens[a:b]), unpack_bits(self._mask, a, b)

    def labels(self, i: int) -> np.ndarray:
        """Per position, the label of that token (the token itself where the bit is 1, else -100). A trainer that predicts token t from
        t - 1 shifts these as it shifts the ids."""
        ids, bits = self.doc(i)
        return np.where(bits == 1, ids.astype(np.int64), IGNORE)


def open_shard(out_dir, shard_id: str, *, expect_tokenizer_sha256: str | None = None, expect_dictionary_sha256: str | None = None,
               expect_encoder_sha256: str | None = None, expect_vocab_size: int | None = None) -> Shard:
    """Open a shard and refuse it unless every check of the spec's section 4 holds: the manifest exists (written last), both headers,
    equal token counts, the mask is bound to this `.bin` by its sha256, the file hashes equal the manifest's, the index ends at the token
    count, ids are inside the vocabulary, and the pins of the consuming run (when given) equal the manifest's."""
    out_dir = Path(out_dir)
    mpath = out_dir / f"{shard_id}.json"
    if not mpath.is_file():
        raise ShardError(f"{shard_id}: no manifest (a shard without one is not a shard)")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for key, want in (("tokenizer_sha256", expect_tokenizer_sha256), ("dictionary_sha256", expect_dictionary_sha256),
                      ("encoder_sha256", expect_encoder_sha256), ("vocab_size", expect_vocab_size)):
        if want is not None and manifest.get(key) != want:
            raise ShardError(f"{shard_id}: manifest {key} is {manifest.get(key)!r}, this run expects {want!r}")
    for name, key in (("bin", "bin_sha256"), ("mask", "mask_sha256"), ("idx.npy", "idx_sha256"), ("docs.parquet", "docs_sha256")):
        path = out_dir / f"{shard_id}.{name}"
        if not path.is_file() or sha256_file(path) != manifest[key]:
            raise ShardError(f"{shard_id}.{name} is missing or does not match the manifest")
    bin_head = np.fromfile(out_dir / f"{shard_id}.bin", dtype="<i4", count=256)
    mask_raw = (out_dir / f"{shard_id}.mask").read_bytes()
    mask_head = np.frombuffer(mask_raw[:HEADER_BYTES], dtype="<i4")
    if bin_head[0] != BIN_MAGIC or bin_head[1] != BIN_VERSION:
        raise ShardError(f"{shard_id}.bin is not a version-{BIN_VERSION} shard")
    if mask_head.size != 256 or mask_head[0] != MASK_MAGIC or mask_head[1] != MASK_VERSION:
        raise ShardError(f"{shard_id}.mask is not a version-{MASK_VERSION} mask")
    count = int(bin_head[2])
    if int(mask_head[2]) != count or count != manifest["token_count"]:
        raise ShardError(f"{shard_id}: token counts differ (bin {count}, mask {int(mask_head[2])}, manifest {manifest['token_count']})")
    if _header_sha(bin_head) != manifest["tokenizer_sha256"]:
        raise ShardError(f"{shard_id}.bin header holds another tokenizer sha256 than the manifest")
    if _header_sha(mask_head) != manifest["bin_payload_sha256"]:
        raise ShardError(f"{shard_id}.mask is bound to another .bin")
    if len(mask_raw) != HEADER_BYTES + (count + 7) // 8:
        raise ShardError(f"{shard_id}.mask has the wrong size")
    if (out_dir / f"{shard_id}.bin").stat().st_size != HEADER_BYTES + 4 * count:
        raise ShardError(f"{shard_id}.bin has the wrong size")
    tokens = np.memmap(out_dir / f"{shard_id}.bin", dtype="<u4", mode="r", offset=HEADER_BYTES, shape=(count,))
    if sha256_bytes(np.asarray(tokens).tobytes()) != manifest["bin_payload_sha256"]:
        raise ShardError(f"{shard_id}.bin payload does not match the manifest")
    starts = np.load(out_dir / f"{shard_id}.idx.npy")
    if starts.dtype != np.int64 or starts[0] != 0 or starts[-1] != count or (np.diff(starts) <= 0).any() or len(starts) != manifest["documents"] + 1:
        raise ShardError(f"{shard_id}.idx.npy does not describe {manifest['documents']} documents ending at {count}")
    if count and int(tokens.max()) >= manifest["vocab_size"]:
        raise ShardError(f"{shard_id}: an id is outside the vocabulary of {manifest['vocab_size']}")
    mask_data = mask_raw[HEADER_BYTES:]
    return Shard(tokens, mask_data, starts, manifest)


def list_shards(out_dir) -> list[str]:
    """The shard ids in a folder, sorted: one per manifest `<id>.json` that names a mask file. A `.json` that is not a post-training
    manifest raises, so a folder of Team 1's pretraining shards is refused here and not read as if it had masks."""
    ids = []
    for path in sorted(Path(out_dir).glob("*.json")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ShardError(f"{path.name} is not a JSON manifest") from exc
        if not isinstance(manifest, dict) or "mask_sha256" not in manifest:
            raise ShardError(f"{path.name} is not a post-training shard manifest (no mask_sha256)")
        ids.append(path.stem)
    return ids


def read_rows(out_dir, shard_ids: Sequence[str] | None = None, *, roles: Sequence[str] | None = None, **pins) -> Iterator[dict]:
    """The documents of the shards, in shard order and document order, as the rows the bench trainer collates:
    `{"id", "input_ids", "loss_mask"}` (the mask bits as 0/1 ints) plus `set`, `role`, `pair_id`, `n_trained`, `shard`, `content_sha256` and `effort`, read from `.docs.parquet`.
    Every shard is opened with `open_shard`, so each check of the spec's section 4 runs before the first row of that shard is given. `roles`
    keeps only the documents of those roles; the filter is applied before the `n_trained` check, so documents of other roles in the same shard are not
    checked against their mask bits. A document ends with its one EOS (mask 0); the first token's bit is 0. Needs pyarrow."""
    import pyarrow.parquet as pq
    out_dir = Path(out_dir)
    for shard_id in (list_shards(out_dir) if shard_ids is None else list(shard_ids)):
        shard = open_shard(out_dir, shard_id, **pins)
        table = pq.read_table(out_dir / f"{shard_id}.docs.parquet").to_pydict()
        if len(table["record_id"]) != len(shard):
            raise ShardError(f"{shard_id}: {len(table['record_id'])} rows in .docs.parquet but {len(shard)} documents in the index")
        for i in range(len(shard)):
            if roles is not None and table["role"][i] not in roles:
                continue
            ids, bits = shard.doc(i)
            if int(bits.sum()) != table["n_trained"][i]:
                raise ShardError(f"{shard_id}: document {table['record_id'][i]} has {int(bits.sum())} mask bits set, .docs.parquet says {table['n_trained'][i]}")
            yield {"id": table["record_id"][i], "input_ids": ids.tolist(), "loss_mask": bits.tolist(), "set": table["set_id"][i],
                   "role": table["role"][i], "pair_id": table["pair_id"][i], "n_trained": table["n_trained"][i], "shard": shard_id,
                   "content_sha256": table["content_sha256"][i], "effort": table["effort"][i]}


def check_shard(out_dir, shard_id: str, docs: Sequence[dict], **pins) -> dict:
    """The parity check of the spec (section 6.5): every document of the shard equals its source row (ids, with the one EOS the writer
    adds; mask bits, with bit 0 on the first token and on an appended EOS), in order, and no source row is missing except those the
    manifest lists as left out. Raises ShardError on the first difference. Returns counts."""
    shard = open_shard(out_dir, shard_id, **pins)
    m = shard.manifest
    if any(not isinstance(x.get("index"), int) for x in m["left_out"]):
        raise ShardError("a left-out entry has no source row index")
    out_rows = {x["index"] for x in m["left_out"]}          # by position: a duplicate id leaves out the later copy only, never the kept first one
    if len(out_rows) != len(m["left_out"]) or any(not 0 <= i < len(docs) for i in out_rows):
        raise ShardError("the left-out source row indices are repeated or outside the source rows")
    expected = [d for i, d in enumerate(docs) if i not in out_rows]
    if len(expected) != len(shard):
        raise ShardError(f"{len(expected)} source rows are not left out but the shard holds {len(shard)} documents")
    eos = m["eos_id"]
    import pyarrow.parquet as pq
    table = pq.read_table(Path(out_dir) / f"{shard_id}.docs.parquet")
    if table.column("record_id").to_pylist() != [d["id"] for d in expected]:
        raise ShardError("the documents are not the source rows in the same order")
    want_roles = [_doc_role(d, m["role"]) for d in expected]
    if table.column("role").to_pylist() != want_roles:
        raise ShardError("the document roles in .docs.parquet are not the source rows' roles")
    if table.column("pair_id").to_pylist() != [d.get("pair_id") for d in expected]:
        raise ShardError("the pair ids in .docs.parquet are not the source rows' pair ids")
    if m["role"] == "dpo_pairs":
        _check_pairs(shard, table.column("role").to_pylist(), table.column("pair_id").to_pylist(), shard_id)
    for i, d in enumerate(expected):
        ids, bits = shard.doc(i)
        want_ids = list(d["input_ids"]) + ([] if d["input_ids"][-1] == eos else [eos])
        want_mask = list(d["loss_mask"]) + ([] if d["input_ids"][-1] == eos else [0])
        want_mask[0] = 0
        if ids.tolist() != want_ids:
            raise ShardError(f"document {d['id']}: ids differ from the source row")
        if bits.tolist() != want_mask:
            raise ShardError(f"document {d['id']}: mask bits differ from the source row")
    if m["records_in"] != len(docs) or m["documents"] + len(m["left_out"]) != len(docs):
        raise ShardError("counts do not reconcile: records in != documents + left out")
    return {"documents": len(shard), "tokens": m["token_count"], "trained_tokens": m["trained_tokens"], "left_out": len(m["left_out"])}


def _check_pairs(shard: "Shard", roles: list, pair_ids: list, shard_id: str) -> None:
    """The structure of a `dpo_pairs` shard: documents 2k and 2k + 1 are `dpo_chosen` then `dpo_rejected`, with the same `pair_id` (not used by another pair), the
    same prompt (what comes before the first target) and different completions, each side with a target."""
    if len(shard) % 2 or len(roles) != len(shard):
        raise ShardError(f"{shard_id}: a dpo_pairs shard holds an odd number of documents")
    seen: set[str] = set()
    for k in range(0, len(shard), 2):
        if roles[k] != "dpo_chosen" or roles[k + 1] != "dpo_rejected" or not pair_ids[k] or pair_ids[k] != pair_ids[k + 1]:
            raise ShardError(f"{shard_id}: documents {k} and {k + 1} are not a dpo_chosen / dpo_rejected pair with one pair_id")
        if pair_ids[k] in seen:
            raise ShardError(f"{shard_id}: pair_id {pair_ids[k]!r} is used by two pairs")
        seen.add(pair_ids[k])
        (ids_c, bits_c), (ids_r, bits_r) = shard.doc(k), shard.doc(k + 1)
        if not bits_c[1:].any() or not bits_r[1:].any():
            raise ShardError(f"{shard_id}: pair {pair_ids[k]!r} has a side with no target")
        pc, pr = int(np.argmax(bits_c)), int(np.argmax(bits_r))
        if pc != pr or ids_c[:pc].tolist() != ids_r[:pr].tolist():
            raise ShardError(f"{shard_id}: pair {pair_ids[k]!r} has two different prompts")
        if ids_c[pc:].tolist() == ids_r[pr:].tolist():
            raise ShardError(f"{shard_id}: pair {pair_ids[k]!r} has two identical completions")


def pair_docs(record: dict) -> list[dict]:
    """The two documents of a `preference-pair-v1` record (`adapters/preference_record.py`), `dpo_chosen` then `dpo_rejected`, ready for
    `write_shard(..., role="dpo_pairs")`. Each is the prompt, the actions through the stop id and what follows it (`branch_ids_and_mask`: the mask is 0 on the
    prompt and the suffix). `id` is `<pair_id>#chosen` / `<pair_id>#rejected`; `set` is the record's provenance source; `content_sha256` is the sha256 of the
    record as canonical JSON (the record has no hash of its own). Raises ShardError for a record `preference_record.validate` refuses."""
    pr = _preference_record()
    try:
        pr.validate(record)
    except pr.PreferenceRecordError as exc:
        raise ShardError(f"not a preference-pair-v1 record: {exc}") from None
    digest = sha256_bytes(json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    docs = []
    for which in ("chosen", "rejected"):
        ids, mask = pr.branch_ids_and_mask(record, which)
        docs.append({"id": f"{record['pair_id']}#{which}", "set": record["provenance"]["source"], "content_sha256": digest, "input_ids": ids, "loss_mask": mask,
                     "pair_id": record["pair_id"], "role": f"dpo_{which}"})
    return docs


def prompt_doc(doc_id: str, prompt_ids: Sequence[int], *, set_id: str | None = None, content_sha256: str | None = None, effort: str | None = None) -> dict:
    """One RL prompt document for `write_shard(..., role="rl_prompts")`: the serving prefix, which ends where the answer starts, with every mask bit 0
    (nothing in a prompt is trained). The writer adds the shard's terminal EOS; `read_prompts` removes it again."""
    ids = [int(x) for x in prompt_ids]
    return {"id": doc_id, "set": set_id, "content_sha256": content_sha256, "effort": effort, "input_ids": ids, "loss_mask": [0] * len(ids)}


@functools.lru_cache(maxsize=1)
def _preference_record():
    """`adapters/preference_record.py`, loaded once by path (it is not on this module's import path). Cached: `pair_docs` calls this once per record, and
    loading the file each time cost 0.24 ms per pair. One cached module also means one `PreferenceRecordError` class for every caller."""
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "adapters" / "preference_record.py"
    spec = importlib.util.spec_from_file_location("g10_preference_record_for_post_shard", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_pairs(out_dir, shard_ids: Sequence[str] | None = None, **pins) -> Iterator[dict]:
    """The pairs of the `dpo_pairs` shards, in shard order: `{"pair_id", "chosen", "rejected", "prompt_len", "shard"}`, `chosen` and `rejected` being the rows
    `read_rows` gives. Every shard is opened with `open_shard` and its pair structure is checked (`_check_pairs`) before the first pair is given. A shard
    of another role is refused, not skipped: asking for pairs from SFT shards is a mistake worth stopping at."""
    out_dir = Path(out_dir)
    ids = list_shards(out_dir) if shard_ids is None else list(shard_ids)
    for shard_id in ids:
        manifest = json.loads((out_dir / f"{shard_id}.json").read_text(encoding="utf-8"))
        if manifest.get("role") != "dpo_pairs":
            raise ShardError(f"{shard_id}: role {manifest.get('role')!r}, not dpo_pairs")
        import pyarrow.parquet as pq
        shard = open_shard(out_dir, shard_id, **pins)
        table = pq.read_table(out_dir / f"{shard_id}.docs.parquet").to_pydict()
        _check_pairs(shard, table["role"], table["pair_id"], shard_id)
        rows = list(read_rows(out_dir, [shard_id], **pins))
        for k in range(0, len(rows), 2):
            prompt_len = next(t for t in range(len(rows[k]["loss_mask"])) if rows[k]["loss_mask"][t])
            yield {"pair_id": rows[k]["pair_id"], "chosen": rows[k], "rejected": rows[k + 1], "prompt_len": prompt_len, "shard": shard_id}


def pair_batch(pairs: Sequence[dict], pad_id: int = 0) -> dict:
    """The batch `capstone/pref_optim.collate_preference_batch` builds from preference records, built from `read_pairs` pairs: rows `0:B` the chosen branches and
    rows `B:2*B` the rejected ones, right-padded with `pad_id`; `input_ids` (long), `score_mask` and `attention_mask` (bool), `chosen_len` and `rejected_len` (scored
    tokens per pair) and `pad_id`. A shard document is the record's branch plus the writer's one terminal EOS when the branch did not already end in it (mask 0), so
    a branch can be one token longer than the record's. That token is unscored and follows every scored one, so no log-probability `batched_branch_logprobs` reads
    changes. A pair whose scored tokens start at position 0 has no context token to score from and is refused, as `pref_optim` refuses it."""
    import torch

    pairs = list(pairs)
    if not pairs:
        raise ShardError("pair_batch needs at least one pair")
    for pair in pairs:
        if pair["prompt_len"] < 1:
            raise ShardError(f"pair {pair['pair_id']}: no context token before the first scored token")
    rows = [p["chosen"] for p in pairs] + [p["rejected"] for p in pairs]
    width = max(len(r["input_ids"]) for r in rows)
    input_ids = torch.full((len(rows), width), int(pad_id), dtype=torch.long)
    score_mask = torch.zeros((len(rows), width), dtype=torch.bool)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for k, row in enumerate(rows):
        n = len(row["input_ids"])
        input_ids[k, :n] = torch.tensor(row["input_ids"], dtype=torch.long)
        score_mask[k, :n] = torch.tensor(row["loss_mask"], dtype=torch.bool)
        attention_mask[k, :n] = True
    b = len(pairs)
    return {"input_ids": input_ids, "score_mask": score_mask, "attention_mask": attention_mask, "chosen_len": score_mask[:b].sum(dim=1),
            "rejected_len": score_mask[b:].sum(dim=1), "pad_id": int(pad_id)}


def read_prompts(out_dir, shard_ids: Sequence[str] | None = None, **pins) -> Iterator[dict]:
    """The serving prefixes of the `rl_prompts` shards, in shard order: `{"id", "prompt_ids", "set", "shard"}`. `prompt_ids` is the document without the terminal EOS
    the writer added, so it ends where the answer starts. Every shard is opened with `open_shard`; a shard of another role is refused, and so is a prompt
    with a mask bit set."""
    out_dir = Path(out_dir)
    for shard_id in (list_shards(out_dir) if shard_ids is None else list(shard_ids)):
        manifest = json.loads((out_dir / f"{shard_id}.json").read_text(encoding="utf-8"))
        if manifest.get("role") != "rl_prompts":
            raise ShardError(f"{shard_id}: role {manifest.get('role')!r}, not rl_prompts")
        for row in read_rows(out_dir, [shard_id], **pins):
            if row["role"] != "rl_prompt" or any(row["loss_mask"]) or row["n_trained"] != 0:
                raise ShardError(f"{shard_id}: document {row['id']} is not an untrained RL prompt")
            if row["input_ids"][-1] != manifest["eos_id"]:
                raise ShardError(f"{shard_id}: document {row['id']} does not end with the shard's EOS")
            yield {"id": row["id"], "prompt_ids": row["input_ids"][:-1], "set": row["set"], "shard": shard_id}
