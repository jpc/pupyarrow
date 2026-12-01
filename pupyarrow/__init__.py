"""pupyarrow — pure-Python Arrow IPC reader/writer. numpy-only.

reader        FeatherFile, RecordBatch, lazy arrays, LazyBuffer (range reads, prefetch)
writer        StreamWriter, StreamReader, write_feather
file_reader   FileReader and its backends: local file, S3, block-cached, Modal volume
block_cache   the on-disk sparse mirror behind CachedFileReader
"""
from .reader import (ArrowType, BytesReader, FeatherFile, Field,  # noqa
                     LazyBuffer, Schema)
from .writer import StreamReader, StreamWriter, write_feather  # noqa
from . import fb  # noqa
