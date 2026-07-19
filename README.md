# pupyarrow

Pure-Python Arrow IPC (Feather) reader **and writer**. Dependency
ledger: **numpy**. Nothing else — no pyarrow, no flatbuffers package,
no codegen.

Born inside [wsds](https://github.com/HumeAI/wsds) as a lazy,
range-reading Feather parser for multi-terabyte audio shards (eager
metadata, lazy payload buffers, coalesced async S3 reads, BlockCache).
Extracted to standalone once it grew a write path and its own
flatbuffers subset.

## What's here

- `reader.py` — `FeatherFile`, lazy arrays/buffers, async + S3 data
  paths, BlockCache. Metadata navigation via `fb.Tbl` (explicit offset
  math; ~12× faster than generated flatbuffers accessors on
  many-batch streams).
- `writer.py` — `StreamWriter` / `write_feather` for flat schemas
  (no nulls, no nesting, no compression — by design), plus
  `StreamReader` for incremental pipe protocols. pyarrow's verifier
  accepts everything emitted.
- `fb.py` — the flatbuffers subset: Tbl navigator + minimal builder
  (ported from google/flatbuffers, Apache-2.0; see NOTICE) + Arrow
  slot constants.

## Users

[wsds](https://github.com/HumeAI/wsds) (shard reading) and
[quiver](../quiver) (wire protocol, nock footers, schema compiler —
where pyarrow survives only as a test oracle).

```sh
python3 tests/test_roundtrip.py   # oracle tests need: pip install pyarrow
```
