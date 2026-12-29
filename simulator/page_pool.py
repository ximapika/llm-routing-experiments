"""Optional native page loops for the W1 matrix. Reference: frontier_cache.PagePool."""
from array import array
from collections import deque
import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

from .constants import PAGE


class PoolOverflow(RuntimeError):
    """Retry this trial with PagePool if dense native storage is unsuitable."""


@lru_cache(maxsize=1)
def build():
    """Load a private temporary library, then unlink it (also works on NFS)."""
    if array("I").itemsize != 4:
        raise PoolOverflow("native page IDs require uint32")
    # NFS may keep a mapped library under a hidden name until process exit.
    # Avoid removing the directory containing that still-open file.
    fd, path = tempfile.mkstemp(suffix=".so", prefix="llmr-pool-")
    os.close(fd)
    try:
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-fPIC", "-shared",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(path)], check=True)
        lib = ct.CDLL(str(path))
    finally:
        Path(path).unlink(missing_ok=True)
    ptr = ct.c_void_p
    lib.pool_new.argtypes = [ct.c_uint32]
    lib.pool_new.restype = ptr
    lib.pool_free.argtypes = [ptr]
    lib.pool_free.restype = None
    lib.pool_idle.argtypes = [ptr]
    lib.pool_evict.argtypes = [ptr, ct.c_int]
    lib.pool_peek.argtypes = [ptr, ptr, ct.c_int, ct.c_int]
    for fun in (lib.pool_reserve, lib.pool_publish, lib.pool_release, lib.pool_pinned_in):
        fun.argtypes = [ptr, ptr, ct.c_int]
    return lib


def _ids(req):
    p = req.pages
    return p if isinstance(p, array) and p.typecode == "I" else array("I", p)


class MatrixPool:
    """Equivalent token accounting, including page pins, reverse release and LRU eviction.

    The public refs and idle views expose cardinalities only. Pool entries and
    list links are held by the native code, never duplicated in Python.
    """
    _handle = None

    def __init__(self, tokens):
        self.capacity = tokens // PAGE
        self.private = self.reserved = self.peak = self.evictions = self._resident = 0
        self._reservations = deque()
        self._lib = build()
        self._handle = self._lib.pool_new(0)
        if not self._handle:
            raise PoolOverflow("native pool allocation failed")

    def __del__(self):
        if self._handle:
            self._lib.pool_free(self._handle)

    @property
    def refs(self):
        return range(self._resident)

    @property
    def idle(self):
        return range(self._lib.pool_idle(self._handle))

    def peek(self, req, *, scheduled=False):
        ids = _ids(req)
        address, size = ids.buffer_info()
        n = min(size, (req.input_tokens - 1) // PAGE)
        return self._lib.pool_peek(self._handle, address, n, scheduled) * PAGE

    def pinned_in(self, req):
        ids = _ids(req)
        return self._lib.pool_pinned_in(self._handle, *ids.buffer_info())

    def trim(self):
        used = self._resident + self.private + self.reserved
        if used > self.capacity:
            excess = used - self.capacity
            self._resident = self._lib.pool_evict(self._handle, excess)
            if self._resident < 0:
                raise PoolOverflow("live KV exceeds the physical engine budget")
            self.evictions += excess
            used = self.capacity
        if used > self.peak:
            self.peak = used

    def reserve(self, req):
        ids = _ids(req)
        missing = self._lib.pool_reserve(self._handle, *ids.buffer_info())
        if missing < 0:
            raise PoolOverflow("unsupported page id or allocation failure")
        missing += int(bool(req.input_tokens % PAGE))
        self._reservations.append((req, missing))
        self.reserved += missing
        self.trim()

    def publish(self, req):
        if not self._reservations or self._reservations[0][0] is not req:
            raise RuntimeError("prefills must publish in reservation order")
        ids = _ids(req)
        self._resident = self._lib.pool_publish(self._handle, *ids.buffer_info())
        if self._resident < 0:
            raise RuntimeError("publishing an unreserved page")
        self.reserved -= self._reservations.popleft()[1]

    def release(self, req):
        ids = _ids(req)
        if self._lib.pool_release(self._handle, *ids.buffer_info()) != 0:
            raise RuntimeError("releasing an unpinned page")
