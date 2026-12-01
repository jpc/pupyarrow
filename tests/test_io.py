"""IO layer: the block cache in front of a fake backend, and S3 range-request retries."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class _FakeObject:
    """An in-memory 'remote object' standing in for S3: counts range reads."""

    def __init__(self, data):
        self.data = data
        self.reads = []          # (offset, length)

    def reader(self):
        from pupyarrow.file_reader import FileReader

        obj = self

        class _R(FileReader):
            def _raw_read(self, offset, length):
                obj.reads.append((offset, length))
                return obj.data[offset : offset + length]

            def _raw_read_end(self, n):
                obj.reads.append((len(obj.data) - n, n))
                return obj.data[-n:]

        return _R()


class BlockCacheTest(unittest.TestCase):
    """CachedFileReader over a fake backend: what is fetched, what is served locally."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        import numpy as np
        rng = np.random.default_rng(0)
        self.blob = rng.integers(0, 256, 5 * 128 * 1024 + 12345, dtype=np.uint8).tobytes()   # 5.09 blocks

    def tearDown(self):
        self._tmp.cleanup()

    def _reader(self, obj, name="p/audio/x.wsds"):
        from pupyarrow.file_reader import CachedFileReader

        return CachedFileReader(obj.reader, lambda: len(obj.data), self.root, name)

    def test_cold_read_fetches_one_coalesced_range_then_serves_locally(self):
        from pupyarrow.block_cache import SLOT, drain_writes

        obj = _FakeObject(self.blob)
        r = self._reader(obj)
        got = r.read(SLOT + 100, 2 * SLOT)                # spans blocks 1..3 -> ONE fetch of 3 blocks
        self.assertEqual(got, self.blob[SLOT + 100 : SLOT + 100 + 2 * SLOT])
        self.assertEqual(r.fetches, 1)
        self.assertEqual(obj.reads, [(SLOT, 3 * SLOT)])
        drain_writes()
        r2 = self._reader(obj)                            # a new reader (another worker/process)
        self.assertEqual(r2.read(SLOT + 100, 2 * SLOT), got)
        self.assertEqual(r2.fetches, 0)                   # served from the mirror
        self.assertEqual(len(obj.reads), 1)
        self.assertEqual(r2.read(0, 10), self.blob[:10])  # block 0 is still a miss
        self.assertEqual(r2.fetches, 1)
        r.close()
        r2.close()

    def test_read_ahead_does_not_fetch_past_a_warmed_run(self):
        from unittest import mock

        from pupyarrow import file_reader
        from pupyarrow.block_cache import SLOT, drain_writes

        obj = _FakeObject(self.blob)
        r = self._reader(obj)
        r.read(0, 2 * SLOT)                               # warm blocks 0 and 1
        drain_writes()
        r.close()
        with mock.patch.object(file_reader, "BLOCK_SIZE", 4 * SLOT):
            r2 = self._reader(obj)
            got = r2.read(SLOT + 10, 100)                 # inside the warmed run: padding stops at block 2
            self.assertEqual(got, self.blob[SLOT + 10 : SLOT + 110])
            self.assertEqual(r2.fetches, 0)
            got = r2.read(3 * SLOT, 100)                  # cold block: padded as before, one request
            self.assertEqual(got, self.blob[3 * SLOT : 3 * SLOT + 100])
            self.assertEqual(r2.fetches, 1)
            r2.close()

    def test_a_failed_block_write_loses_only_that_block(self):
        from unittest import mock

        from pupyarrow.block_cache import SLOT, drain_writes

        obj = _FakeObject(self.blob)
        r = self._reader(obj)
        real_pwrite = os.pwrite

        def flaky(fd, data, off):
            if off == SLOT and len(data) == SLOT:         # the data write of block 1
                raise OSError("disk says no")
            return real_pwrite(fd, data, off)

        with mock.patch("os.pwrite", flaky):
            self.assertEqual(r.read(0, 3 * SLOT), self.blob[: 3 * SLOT])
            drain_writes()
        self.assertEqual(r.block_cache.dropped, 1)
        r2 = self._reader(obj)
        r2.read(0, 10), r2.read(2 * SLOT, 10)
        self.assertEqual(r2.fetches, 0)                   # blocks 0 and 2 were persisted
        r2.read(SLOT, 10)
        self.assertEqual(r2.fetches, 1)                   # block 1 was not
        r.close()
        r2.close()

    def test_read_end_and_size_from_footer(self):
        from pupyarrow.block_cache import drain_writes

        obj = _FakeObject(self.blob)
        r = self._reader(obj)
        self.assertEqual(r.read_end(-6, 6), self.blob[-6:])
        drain_writes()
        sizes = []
        r2 = self._reader(_FakeObject(self.blob))
        r2._size_fn_impl = lambda: sizes.append(1) or len(self.blob)
        self.assertEqual(r2.read_end(-6, 6), self.blob[-6:])
        self.assertEqual(sizes, [])                       # size came from the mirror footer, no HEAD
        self.assertEqual(r2.fetches, 0)
        r.close()
        r2.close()

    def test_inner_reader_is_never_built_when_mirrored(self):
        from pupyarrow.block_cache import SLOT, drain_writes

        obj = _FakeObject(self.blob)
        r = self._reader(obj)
        r.read(0, SLOT)
        drain_writes()
        r.close()
        built = []
        from pupyarrow.file_reader import CachedFileReader
        r2 = CachedFileReader(lambda: built.append(1) or obj.reader(), lambda: len(obj.data), self.root, "p/audio/x.wsds")
        self.assertEqual(r2.read(10, 100), self.blob[10:110])
        self.assertEqual(built, [])
        r2.close()

    def test_mirror_layout(self):
        from pupyarrow.block_cache import EXT, SLOT, MirrorFileReader, drain_writes

        obj = _FakeObject(self.blob)
        r = self._reader(obj, name="delivery/x_batch_0/source/audio/shard_1.wsds")
        r.read(2 * SLOT, 10)
        drain_writes()
        path = os.path.join(self.root, "delivery/x_batch_0/source/audio/shard_1.wsds" + EXT)
        self.assertTrue(os.path.exists(path))
        m = MirrorFileReader(path)
        self.assertEqual(m.size, len(self.blob))
        self.assertTrue(m.present(2 * SLOT, 10))
        self.assertFalse(m.present(0, 10))
        self.assertEqual(m.read(2 * SLOT + 5, 10), self.blob[2 * SLOT + 5 : 2 * SLOT + 15])
        m.close()
        r.close()

    def test_async_reads_await_misses(self):
        """The async path (what FeatherFile.async_record_batch / a gathered batch scan uses):
        misses are awaited on the inner reader's async impl, never parked on a thread; hits
        never build the inner reader at all."""
        import asyncio

        from pupyarrow.block_cache import SLOT, drain_writes
        from pupyarrow.file_reader import CachedFileReader, FileReader

        obj = _FakeObject(self.blob)
        calls = []

        class _AsyncInner(FileReader):
            async def _async_read_impl(self, offset, length):
                calls.append((offset, length))
                await asyncio.sleep(0)
                return obj.data[offset : offset + length]

            def _raw_read(self, offset, length):          # must not be used by the async path
                raise AssertionError("sync read on the async path")

        built = []
        r = CachedFileReader(lambda: built.append(1) or _AsyncInner(), lambda: len(obj.data), self.root, "p/audio/y.wsds")

        async def scan():                                   # many concurrent misses, like a batch scan
            return await asyncio.gather(*(r.async_read(k * SLOT, 100) for k in range(5)))

        got = asyncio.run(scan())
        self.assertEqual(got, [self.blob[k * SLOT : k * SLOT + 100] for k in range(5)])
        self.assertEqual(len(calls), 5)
        self.assertEqual(built, [1])
        drain_writes()
        r2 = CachedFileReader(lambda: built.append(1) or _AsyncInner(), lambda: len(obj.data), self.root, "p/audio/y.wsds")
        self.assertEqual(asyncio.run(r2.async_read(2 * SLOT + 7, 50)), self.blob[2 * SLOT + 7 : 2 * SLOT + 57])
        self.assertEqual(built, [1])                        # a hit: inner never built
        self.assertEqual(r2.fetches, 0)
        r.close()
        r2.close()

    def test_cached_s3_reader_compat_surface(self):
        from pupyarrow.file_reader import CachedS3FileReader, mirror_name

        self.assertEqual(mirror_name("b", "/d/x.wsds"), "d/x.wsds")
        self.assertEqual(mirror_name("b", "d/x.wsds", flat=False), "b/d/x.wsds")
        r = CachedS3FileReader(object(), "bucket", "d/x.wsds", self.root, name="p/audio/x.wsds")
        self.assertEqual((r._bucket, r._key, r._name, r.block_cache.root), ("bucket", "d/x.wsds", "p/audio/x.wsds", self.root))
        self.assertIsNone(r._inner)                        # no S3 reader until a miss


class S3RetryTest(unittest.TestCase):
    """S3FileReader against a fake client: what is retried, and when an object is given up on."""

    class _Body:
        def __init__(self, data):
            self.data = data

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def read(self):
            return self.data

    class _Client:
        def __init__(self, failures):
            self.failures = list(failures)
            self.calls = 0

        async def get_object(self, Bucket, Key, Range):
            self.calls += 1
            if self.failures:
                raise self.failures.pop(0)
            return {"Body": S3RetryTest._Body(b"x" * 10)}

    @staticmethod
    def _client_error(status, code):
        e = Exception(code)
        e.response = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}
        return e

    def setUp(self):
        from unittest import mock

        from pupyarrow import file_reader

        self.fr = file_reader
        patches = [mock.patch.object(file_reader, "_RANGE_BACKOFF", (0, 0, 0)), mock.patch.dict(file_reader._broken, clear=True)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_a_dropped_connection_and_a_5xx_are_retried(self):
        client = self._Client([ConnectionResetError("reset"), self._client_error(503, "ServiceUnavailable")])
        r = self.fr.S3FileReader(client, "b", "k")
        self.assertEqual(r._raw_read(0, 10), b"x" * 10)
        self.assertEqual(client.calls, 3)

    def test_a_missing_object_is_not_retried(self):
        client = self._Client([self._client_error(404, "NoSuchKey")])
        with self.assertRaisesRegex(Exception, "NoSuchKey"):
            self.fr.S3FileReader(client, "b", "k")._raw_read(0, 10)
        self.assertEqual(client.calls, 1)

    def test_an_object_that_keeps_failing_is_skipped_at_once_afterwards(self):
        client = self._Client([self._client_error(500, "InternalError")] * 10)
        r = self.fr.S3FileReader(client, "b", "k")
        with self.assertRaises(OSError):
            r._raw_read(0, 10)
        self.assertEqual(client.calls, self.fr.RANGE_TRIES)
        with self.assertRaises(self.fr.ObjectUnavailableError):      # a second reader of the same object
            self.fr.S3FileReader(client, "b", "k")._raw_read(0, 10)
        self.assertEqual(client.calls, self.fr.RANGE_TRIES)          # ...made no request
        other = self.fr.S3FileReader(self._Client([]), "b", "other")
        self.assertEqual(other._raw_read(0, 10), b"x" * 10)          # other objects are unaffected


class PrefetchTest(unittest.TestCase):
    """LazyBuffer.prefetch: planned ranges in memory, waiting or in the background."""

    def setUp(self):
        import numpy as np

        self.blob = np.random.default_rng(1).integers(0, 256, 3_000_000, dtype=np.uint8).tobytes()
        self.obj = _FakeObject(b"\x00" * 500 + self.blob)

    def _buffer(self, reader=None):
        from pupyarrow.reader import LazyBuffer

        return LazyBuffer(reader or self.obj.reader(), 500, len(self.blob))

    def test_reads_inside_prefetched_ranges_touch_no_backend(self):
        buf = self._buffer()
        self.assertEqual(buf.prefetch([(0, 1000), (2_000_000, 2_100_000)]), 101_000)
        n = len(self.obj.reads)
        self.assertEqual(n, 2)
        buf.seek(2_000_500)
        self.assertEqual(buf.read(1 << 20), self.blob[2_000_500:2_100_000])     # a short read
        self.assertEqual(buf.read_range(10, 20), self.blob[10:20])
        self.assertEqual((len(self.obj.reads), buf.cache_misses), (n, 0))
        buf.seek(1_000_000)
        self.assertEqual(buf.read(10), self.blob[1_000_000:1_000_010])          # outside the plan
        self.assertEqual((len(self.obj.reads), buf.cache_misses), (n + 1, 1))
        self.assertEqual(buf.prefetch([(0, 1000)]), 0)                          # already held

    def test_background_prefetch_is_waited_for_not_fetched_twice(self):
        import threading

        from pupyarrow.file_reader import FileReader

        gate, obj = threading.Event(), self.obj

        class _Slow(FileReader):
            def _raw_read(self, offset, length):
                gate.wait(5)
                obj.reads.append((offset, length))
                return obj.data[offset : offset + length]

        buf = self._buffer(_Slow())
        self.assertEqual(buf.prefetch([(1_000_000, 1_200_000)], wait=False), 200_000)   # returns at once
        self.assertEqual(self.obj.reads, [])
        threading.Timer(0.05, gate.set).start()
        buf.seek(1_000_100)
        self.assertEqual(buf.read(1000), self.blob[1_000_100:1_001_100])
        self.assertEqual((len(self.obj.reads), buf.cache_misses), (1, 0))

    def test_background_prefetch_is_skipped_when_too_many_are_pending(self):
        from unittest import mock

        from pupyarrow import reader

        buf = self._buffer()
        with mock.patch.object(reader, "_prefetch_pending", reader.PREFETCH_MAX_PENDING):
            self.assertEqual(buf.prefetch([(0, 1000)], wait=False), 0)
        self.assertEqual(self.obj.reads, [])
        self.assertEqual(buf.read_range(0, 10), self.blob[:10])                 # read on demand instead

    def test_a_failed_background_prefetch_leaves_reads_working(self):
        from pupyarrow.file_reader import FileReader

        obj, calls = self.obj, []

        class _FailsOnce(FileReader):
            def _raw_read(self, offset, length):
                calls.append(offset)
                if len(calls) == 1:
                    raise OSError("first request fails")
                return obj.data[offset : offset + length]

        buf = self._buffer(_FailsOnce())
        buf.prefetch([(100, 200)], wait=False)
        buf.seek(100)
        self.assertEqual(buf.read(50), self.blob[100:150])

    def test_detach_reads_the_same_bytes_through_another_reader(self):
        from pupyarrow.file_reader import LocalFileReader

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "f")
            with open(path, "wb") as f:
                f.write(self.obj.data)
            r = LocalFileReader(path)
            buf = self._buffer(r)
            twin = buf.detach()
            other = buf.detach(LocalFileReader(path, random_access=True))
            r.close()
            self.assertEqual(twin.read_range(5, 50), self.blob[5:50])
            self.assertEqual(other.read_range(5, 50), self.blob[5:50])
            self.assertIsNot(twin.reader, r)
            self.assertTrue(other.reader.random_access)


if __name__ == "__main__":
    unittest.main()
