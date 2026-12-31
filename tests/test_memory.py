"""Tests for the memory-management subsystem."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from neuralpy.backends import (
    BufferPool,
    MemoryInfo,
    MemoryManager,
    OutOfMemoryError,
    cuda_memory_info,
    host_memory_info,
    memory_manager,
)


class TestMemoryInfo:
    def test_host_memory_info(self):
        info = host_memory_info()
        assert isinstance(info, MemoryInfo)
        assert info.kind == "host"
        assert info.total_bytes is None or info.total_bytes > 0
        assert isinstance(info.to_dict(), dict)

    def test_cuda_memory_info_is_optional(self):
        info = cuda_memory_info()
        # Either a valid snapshot or an honest None when no driver is present.
        if info is not None:
            assert info.kind == "cuda"
            assert info.total_bytes > 0
            assert 0 <= info.free_bytes <= info.total_bytes


class TestBufferPool:
    def test_reuses_buffers(self):
        pool = BufferPool(lambda n: np.empty(n, dtype=np.uint8), lambda h: None, name="t")
        a = pool.acquire(1024)
        pool.release(a, 1024)
        b = pool.acquire(1024)
        assert b is a
        stats = pool.stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1

    def test_different_sizes_do_not_mix(self):
        pool = BufferPool(lambda n: np.empty(n, dtype=np.uint8), lambda h: None)
        a = pool.acquire(64)
        pool.release(a, 64)
        b = pool.acquire(128)
        assert b is not a

    def test_clear_releases_everything(self):
        freed = []
        pool = BufferPool(lambda n: object(), freed.append)
        pool.acquire(8)
        pool.release(pool.acquire(8), 8)
        pool.clear()
        assert freed

    def test_negative_size_rejected(self):
        pool = BufferPool(lambda n: None, lambda h: None)
        with pytest.raises(ValueError):
            pool.acquire(-1)

    def test_thread_safety(self):
        pool = BufferPool(lambda n: np.empty(n, dtype=np.uint8), lambda h: None)
        errors = []

        def worker():
            try:
                for _ in range(200):
                    h = pool.acquire(256)
                    pool.release(h, 256)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert pool.stats()["live_handles"] == 0


class TestMemoryManager:
    def test_singleton(self):
        assert memory_manager() is memory_manager()

    def test_snapshot_shape(self):
        snap = memory_manager().snapshot()
        assert "host" in snap and "reserved" in snap
        assert "cpu" in snap["reserved"] and "cuda" in snap["reserved"]

    def test_impossible_cpu_reservation_raises(self):
        mgr = MemoryManager()
        with pytest.raises(OutOfMemoryError):
            mgr.reserve(10**18, device="cpu", tag="test")
        assert mgr.snapshot()["oom_events"]

    def test_reserve_and_release(self):
        mgr = MemoryManager()
        mgr.reserve(1024, device="cpu", tag="ok")
        assert mgr.snapshot()["reserved"]["cpu"] >= 1024
        mgr.release(1024, device="cpu")

    def test_pressure_returns_bool(self):
        mgr = MemoryManager()
        assert isinstance(mgr.pressure(device="cpu"), bool)
        assert isinstance(mgr.pressure(device="cuda"), bool)

    def test_cpu_pool_is_cached_per_dtype(self):
        mgr = MemoryManager()
        assert mgr.cpu_pool(np.float32) is mgr.cpu_pool(np.float32)
        assert mgr.cpu_pool(np.float32) is not mgr.cpu_pool(np.float64)

    def test_gpu_pool_optional(self):
        mgr = MemoryManager()
        pool = mgr.gpu_pool()
        # Either a working device pool or an honest None.
        assert pool is None or hasattr(pool, "acquire")
