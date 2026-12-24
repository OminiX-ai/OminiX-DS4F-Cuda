"""CPU unit tests for parallel preadv Engram host table loading (#54412)."""

import io
import mmap
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn

from sglang.srt.layers import engram as engram_mod
from sglang.srt.layers.engram import (
    EngramEmbedding,
    _PAGEMAP_FILE,
    _PAGEMAP_PRESENT,
    _PAGEMAP_SWAPPED,
    _check_covers,
    _open_file_backing,
    _pages_unwritten,
    _pread_into,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _make_stub_embedding(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    row_start: int = 0,
    rows: int | None = None,
    shared: bool = True,
    layer_id: int = 1,
) -> EngramEmbedding:
    """Build a minimal EngramEmbedding stub backed by a host table without CUDA."""
    emb = EngramEmbedding.__new__(EngramEmbedding)
    nn.Module.__init__(emb)
    emb.layer_id = layer_id
    emb.row_start = row_start
    emb.rows = weight.shape[0] if rows is None else rows
    emb.host_table = SimpleNamespace(
        replication="per_numa_vmm" if shared else "none",
        dirty=False,
    )
    emb.weight = nn.Parameter(weight, requires_grad=False)
    emb.scale = nn.Parameter(scale, requires_grad=False)
    return emb


class TestEngramPreadvLoader(CustomTestCase):
    def test_pread_into_multichunk_and_dtypes_including_sliced_views(self):
        """Parallel preadv fills full and non-zero-offset sliced host tensors bit-exactly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "engram_shard.bin")
            # Deterministic non-repeating payload larger than a small test chunk size.
            raw = bytes((i * 131 + 17) & 0xFF for i in range(65536))
            with open(path, "wb") as f:
                f.write(raw)

            fd = os.open(path, os.O_RDONLY)
            try:
                with mock.patch.object(engram_mod, "_PREAD_CHUNK_BYTES", 4096):
                    # 1. uint8 full buffer at non-zero file offset
                    dst_u8 = torch.zeros((64, 512), dtype=torch.uint8)
                    _pread_into(fd, 1234, dst_u8)
                    expected = torch.frombuffer(
                        bytearray(raw[1234 : 1234 + dst_u8.nbytes]), dtype=torch.uint8
                    ).view(64, 512)
                    self.assertTrue(torch.equal(dst_u8, expected))

                    # 2. per_numa_vmm style 4-rank disjoint row slices into shared buffer
                    shared_w = torch.zeros((64, 256), dtype=torch.uint8)
                    base_off = 512
                    for r in range(4):
                        sl = slice(r * 16, (r + 1) * 16)
                        dst_slice = shared_w[sl]
                        _pread_into(fd, base_off + r * 16 * 256, dst_slice)
                    expected_shared = torch.frombuffer(
                        bytearray(raw[base_off : base_off + shared_w.nbytes]),
                        dtype=torch.uint8,
                    ).view(64, 256)
                    self.assertTrue(torch.equal(shared_w, expected_shared))

                    # 3. int8 and bfloat16 and float8_e8m0fnu contiguous views
                    for dtype, shape in (
                        (torch.int8, (32, 256)),
                        (torch.bfloat16, (32, 128)),
                        (torch.float8_e8m0fnu, (32, 64)),
                    ):
                        full = torch.zeros((64, shape[1]), dtype=dtype)
                        dst = full[16:48]
                        _pread_into(fd, 2048, dst)
                        exp_bytes = raw[2048 : 2048 + dst.nbytes]
                        self.assertEqual(
                            bytes(dst.view(-1).view(torch.uint8).numpy()),
                            exp_bytes,
                        )
            finally:
                os.close(fd)

    def test_pread_into_handles_short_reads_and_eof(self):
        """Partial preadv loops until chunk complete; zero-byte read raises EOFError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "short.bin")
            payload = bytes(range(256)) * 8  # 2048 bytes
            with open(path, "wb") as f:
                f.write(payload)

            real_preadv = os.preadv

            def short_preadv(fd, bufs, offset):
                # Force at most 113 bytes per call to exercise the retry loop.
                mv = bufs[0]
                return real_preadv(fd, [mv[: min(len(mv), 113)]], offset)

            fd = os.open(path, os.O_RDONLY)
            try:
                dst = torch.zeros(len(payload), dtype=torch.uint8)
                with (
                    mock.patch.object(engram_mod, "_PREAD_CHUNK_BYTES", 512),
                    mock.patch("os.preadv", side_effect=short_preadv),
                ):
                    _pread_into(fd, 0, dst)
                self.assertEqual(bytes(dst.numpy()), payload)

                # Reading past EOF raises EOFError.
                too_big = torch.zeros(len(payload) + 64, dtype=torch.uint8)
                with self.assertRaises(EOFError):
                    _pread_into(fd, 0, too_big)
            finally:
                os.close(fd)

    def test_check_covers_raises_on_truncated_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "trunc.bin")
            with open(path, "wb") as f:
                f.write(b"x" * 100)
            fd = os.open(path, os.O_RDONLY)
            try:
                _check_covers(fd, 100, "test")
                with self.assertRaisesRegex(RuntimeError, "truncated"):
                    _check_covers(fd, 101, "test")
            finally:
                os.close(fd)

    def test_pages_unwritten_accepts_clean_and_rejects_cow_or_swapped(self):
        page = mmap.PAGESIZE
        lo = 10 * page
        hi = 14 * page  # 4 pages

        def run_with_entries(vals: list[int]) -> bool:
            # Build a sparse fake pagemap large enough for seek(first * 8).
            buf = bytearray((14 + 1) * 8)
            arr = np.frombuffer(buf, dtype=np.uint64)
            arr[10:14] = np.array(vals, dtype=np.uint64)
            with mock.patch("builtins.open", return_value=io.BytesIO(buf)):
                return _pages_unwritten(lo, hi)

        # Clean: unmapped (0) or present file-backed pages.
        self.assertTrue(
            run_with_entries([0, _PAGEMAP_PRESENT | _PAGEMAP_FILE, 0, _PAGEMAP_PRESENT | _PAGEMAP_FILE])
        )
        # Dirty private COW page: PRESENT without FILE bit.
        self.assertFalse(run_with_entries([0, _PAGEMAP_PRESENT, 0, 0]))
        # Swapped page.
        self.assertFalse(run_with_entries([0, 0, _PAGEMAP_SWAPPED, 0]))

    def test_open_file_backing_validation_and_mocked_proc_maps(self):
        # Empty / non-contiguous / anonymous CPU tensors return None cleanly.
        self.assertIsNone(_open_file_backing(torch.empty(0, dtype=torch.uint8)))
        non_contig = torch.zeros((4, 8), dtype=torch.uint8)[:, ::2]
        self.assertIsNone(_open_file_backing(non_contig))

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model shard 0.safetensors")
            data = bytes((i * 7) & 0xFF for i in range(4096))
            with open(path, "wb") as f:
                f.write(data)
            st = os.stat(path)
            maj, minor = os.major(st.st_dev), os.minor(st.st_dev)

            src = torch.zeros((64, 16), dtype=torch.uint8)
            lo = src.data_ptr()
            mid = lo + 512
            hi = lo + src.nbytes
            file_off = 128

            # Contiguous split across two adjacent VMAs of the same file.
            maps_ok = (
                f"{lo:x}-{mid:x} r--p {file_off:x} {maj:02x}:{minor:02x} {st.st_ino} {path}\n"
                f"{mid:x}-{hi:x} r--p {file_off + 512:x} {maj:02x}:{minor:02x} {st.st_ino} {path}\n"
            )
            with (
                mock.patch("builtins.open", return_value=io.StringIO(maps_ok)),
                mock.patch.object(engram_mod, "_pages_unwritten", return_value=True),
            ):
                found = _open_file_backing(src)
                self.assertIsNotNone(found)
                fd, off = found
                try:
                    self.assertEqual(off, file_off)
                finally:
                    os.close(fd)

            # Discontiguous file offset between adjacent VMAs -> rejected.
            maps_bad_off = (
                f"{lo:x}-{mid:x} r--p {file_off:x} {maj:02x}:{minor:02x} {st.st_ino} {path}\n"
                f"{mid:x}-{hi:x} r--p {file_off + 1024:x} {maj:02x}:{minor:02x} {st.st_ino} {path}\n"
            )
            with (
                mock.patch("builtins.open", return_value=io.StringIO(maps_bad_off)),
                mock.patch.object(engram_mod, "_pages_unwritten", return_value=True),
            ):
                self.assertIsNone(_open_file_backing(src))

            # Dirty page in pagemap -> rejected (and fd closed cleanly).
            with (
                mock.patch("builtins.open", return_value=io.StringIO(maps_ok)),
                mock.patch.object(engram_mod, "_pages_unwritten", return_value=False),
            ):
                self.assertIsNone(_open_file_backing(src))

    def test_load_rows_uses_preadv_and_falls_back_cleanly_on_oserror(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "weights.safetensors")
            src_data = torch.arange(64 * 32, dtype=torch.int64).remainder(256).to(
                torch.uint8
            ).view(64, 32)
            with open(path, "wb") as f:
                f.write(b"\x00" * 64)  # 64-byte header
                f.write(bytes(src_data.view(-1).numpy()))

            # 1. Happy path: 4 per_numa_vmm shards load disjoint rows via _pread_into.
            shared_w = torch.zeros((64, 32), dtype=torch.uint8)
            shared_s = torch.zeros((64, 4), dtype=torch.float8_e8m0fnu)
            for rank in range(4):
                row_start = rank * 16
                emb = _make_stub_embedding(
                    shared_w, shared_s, row_start=row_start, rows=16, shared=True
                )
                file_off = 64 + row_start * 32

                def _open_backing(_src, _off=file_off):
                    return os.open(path, os.O_RDONLY), _off

                with mock.patch.object(
                    engram_mod, "_open_file_backing", side_effect=_open_backing
                ):
                    emb._load_rows(emb.weight, src_data)
                self.assertTrue(emb.host_table.dirty)
            self.assertTrue(torch.equal(shared_w, src_data))

            # 2. Fallback path: OSError during preadv falls back cleanly to dst.copy_(src).
            fallback_w = torch.zeros((64, 32), dtype=torch.uint8)
            emb_fb = _make_stub_embedding(
                fallback_w, shared_s, row_start=16, rows=16, shared=True
            )
            with (
                mock.patch.object(
                    engram_mod,
                    "_open_file_backing",
                    side_effect=lambda _s: (os.open(path, os.O_RDONLY), 64 + 16 * 32),
                ),
                mock.patch.object(
                    engram_mod, "_pread_into", side_effect=OSError("EFAULT simulated")
                ),
                mock.patch.object(
                    engram_mod, "_in_checkpoint_mapping", return_value=False
                ),
            ):
                emb_fb._load_rows(emb_fb.weight, src_data)
            self.assertTrue(torch.equal(fallback_w[16:32], src_data[16:32]))
            self.assertTrue(emb_fb.host_table.dirty)

            # 3. Real Linux end-to-end mmap + _open_file_backing + _pread_into integration.
            if os.path.exists("/proc/self/maps") and os.path.exists(
                "/proc/self/pagemap"
            ):
                fd = os.open(path, os.O_RDONLY)
                mm = mmap.mmap(fd, 64 + src_data.nbytes, access=mmap.ACCESS_READ)
                try:
                    mapped = torch.frombuffer(mm, dtype=torch.uint8)[64:].view(64, 32)
                    dst_w = torch.zeros((64, 32), dtype=torch.uint8)
                    emb_linux = _make_stub_embedding(
                        dst_w, shared_s, row_start=0, rows=64, shared=True
                    )
                    used_pread = emb_linux._read_host_rows(
                        emb_linux.weight, mapped, dst_w
                    )
                    self.assertTrue(used_pread)
                    self.assertTrue(torch.equal(dst_w, src_data))
                finally:
                    del mapped
                    mm.close()
                    os.close(fd)


if __name__ == "__main__":
    unittest.main()
