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
print("all conformance tests passed")
