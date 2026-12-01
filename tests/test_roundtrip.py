"""pupyarrow conformance: pyarrow is the oracle (dev-only dep)."""
import io, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import numpy as np
import pyarrow as pa, pyarrow.ipc as pa_ipc
from pupyarrow import (BytesReader, FeatherFile, StreamReader,
                       StreamWriter, write_feather)

# 1) reader parses pyarrow-written files (rich types)
sch = pa.schema([("s", pa.large_string()), ("i", pa.int64()),
                 ("f", pa.float64()), ("b", pa.bool_()),
                 ("fx", pa.binary(4)),
                 ("ts", pa.timestamp("ns", tz="UTC")),
                 ("lb", pa.large_binary())])
t = pa.table([["x", "żż", "z"], [1, 2, 3], [1.5, 2.5, 3.5],
              [True, False, True],
              pa.array([b"AAAA", b"BBBB", b"CCCC"], pa.binary(4)),
              pa.array([1, 2, 3], pa.timestamp("ns", tz="UTC")),
              pa.array([b"q", b"", b"rr"], pa.large_binary())],
             schema=sch)
p = tempfile.mktemp(suffix=".arrow")
with pa_ipc.new_file(p, sch) as w:
    w.write_table(t)
with FeatherFile(p) as ff:
    rb = ff.record_batch(0)
    assert rb.column("s").to_list() == ["x", "żż", "z"]
    assert rb.column("f").to_numpy().tolist() == [1.5, 2.5, 3.5]
    assert ff.schema.field("ts").type_metadata == {"unit": "ns",
                                                   "timezone": "UTC"}
print("ok: reader parses pyarrow output (strings/f64/bool/fixed/ts)")

# 2) writer output accepted by pyarrow + read back by our own reader
S = [("k", "large_string"), ("v", "i64"), ("blob", "large_binary")]
cols = [["a", "b"], [1, 2], [b"\x00\x01", b""]]
buf = io.BytesIO()
sw = StreamWriter(buf, S, meta={"m": "1"})
sw.write_batch(cols); sw.write_batch(cols); sw.close()
rt = pa_ipc.open_stream(io.BytesIO(buf.getvalue())).read_all()
assert rt.num_rows == 4 and rt.schema.metadata[b"m"] == b"1"
buf.seek(0)
got = list(StreamReader(buf))
assert got[0]["k"] == ["a", "b"] and got[0]["v"].tolist() == [1, 2]
fb_ = io.BytesIO(); write_feather(fb_, S, cols, batch_rows=1)
assert pa_ipc.open_file(pa.BufferReader(fb_.getvalue())) \
       .read_all().num_rows == 2
ff = FeatherFile(BytesReader(fb_.getvalue()))
assert ff.num_record_batches == 2
print("ok: writer round-trips through pyarrow, StreamReader, FeatherFile")

# 3) compressed batches, nulls, several batches, schema metadata, lazy binary cells
for comp in (None, "zstd"):
    sch = pa.schema([("__key__", pa.string()), ("n", pa.int32()), ("blob", pa.binary())],
                    metadata={"batch_size": "3"})
    keys = [f"k{i}" for i in range(8)]
    ns = [None if i == 4 else i for i in range(8)]
    blobs = [bytes([i]) * (1000 * i) for i in range(8)]
    p = tempfile.mktemp(suffix=".arrow")
    with pa_ipc.new_file(p, sch, options=pa_ipc.IpcWriteOptions(compression=comp)) as w:
        for i in range(0, 8, 3):
            w.write_batch(pa.record_batch([keys[i:i + 3], ns[i:i + 3], blobs[i:i + 3]], schema=sch))
    with FeatherFile(p) as ff:
        assert ff.schema.custom_metadata["batch_size"] == "3"
        assert ff.num_record_batches == 3
        got_keys, got_blobs, got_n = [], [], []
        for b in range(ff.num_record_batches):
            rb = ff.record_batch(b)
            got_keys += rb.column("__key__").to_list()
            col = rb.column("blob")
            for j in range(rb.num_rows):
                cell = col[j]
                assert len(cell) == len(blobs[len(got_blobs)])
                got_blobs.append(bytes(cell.read()))
            n = rb.column("n")
            mask = n.validity_mask()
            vals = n.to_numpy()
            got_n += [int(v) if mask is None or mask[j] else None for j, v in enumerate(vals)]
        assert got_keys == keys and got_blobs == blobs and got_n == ns, comp
        if comp is None:   # an uncompressed cell is a byte range of the file: read part of it
            cell = ff.record_batch(2).column("blob")[1]
            assert cell.read_range(10, 20) == blobs[7][10:20]
            cell.prefetch([(0, 100), (5000, 5100)])
            cell.seek(5000)
            assert cell.read(4096) == blobs[7][5000:5100] and cell.cache_misses == 0
print("ok: zstd and uncompressed batches, nulls, metadata, lazy binary cells")
print("all conformance tests passed")
