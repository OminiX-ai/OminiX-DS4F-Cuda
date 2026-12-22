"""CPU unit tests for Engram per_numa & per_numa_sharded (2MB THP + intra-NUMA)."""

import mmap
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.arg_groups.engram_config import (
    EngramConfig,
    EngramLookup,
    EngramPlacement,
    EngramReplication,
    cols_per_rank,
)
from sglang.srt.layers import engram


class TestEngramPerNumaCpu(unittest.TestCase):
    def test_engram_config_per_numa_and_per_numa_sharded_validation(self):
        for mode in (EngramReplication.PER_NUMA, EngramReplication.PER_NUMA_SHARDED):
            cfg = EngramConfig.from_dict({"placement": "cpu", "replication": mode})
            self.assertEqual(cfg.placement, EngramPlacement.CPU)
            self.assertEqual(cfg.replication, mode)
            self.assertEqual(cfg.lookup, EngramLookup.AUTO)
            with self.assertRaises(ValueError):
                EngramConfig.from_dict({"placement": "gpu", "replication": mode})

    def test_numa_placement_first_touch_and_2mb_thp(self):
        self.assertEqual(
            engram._parse_cpulist("0-3,8,10-11"), {0, 1, 2, 3, 8, 10, 11}
        )
        self.assertEqual(engram._numa_node_cpus(62), set())

        nbytes = 4 << 20
        mm_anon = mmap.mmap(
            -1,
            nbytes,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        mm_anon.madvise(mmap.MADV_HUGEPAGE)
        buf_anon = torch.frombuffer(mm_anon, dtype=torch.uint8)
        try:
            self.assertFalse(
                engram._bind_memory_to_numa_node(buf_anon.data_ptr(), nbytes, 62)
            )
            target_node = 1 if engram._numa_node_cpus(1) else 0
            with engram._numa_first_touch_context(target_node) as pinned:
                self.assertTrue(pinned)
                buf_anon[:: mmap.PAGESIZE] = 1
            addr_hex = f"{buf_anon.data_ptr():x}"
            if os.path.exists("/proc/self/numa_maps"):
                with open("/proc/self/numa_maps") as f:
                    matches = [l for l in f if l.startswith(addr_hex)]
                if matches:
                    self.assertIn(f"N{target_node}=", matches[0])
            mapped_kb, huge_kb = engram._huge_pages_backing(buf_anon.data_ptr())
            self.assertGreaterEqual(mapped_kb, 4096)
            if engram._thp_mode("enabled") in ("always", "madvise"):
                self.assertGreater(huge_kb, 0)
        finally:
            del buf_anon
            mm_anon.close()

    def test_partition_numa_groups_8gpu_dual_socket_and_24_cols(self):
        # DeepSeek-V4.1 has 24 hash columns; 4 ranks/NUMA -> 6 cols/rank!
        self.assertEqual(cols_per_rank(24, 4), 6)
        keys = [("host0", 1234, 0 if r < 4 else 1) for r in range(8)]
        for rank in range(8):
            grp = SimpleNamespace(rank_in_group=rank, world_size=8, cpu_group="g")

            def fake_ago(out_list, obj, group=None):
                out_list[:] = list(keys)

            with patch.object(torch.distributed, "all_gather_object", side_effect=fake_ago):
                subgroups, my_peers, local_idx = engram._partition_numa_groups(
                    grp, keys[rank]
                )
            self.assertEqual(subgroups, [[0, 1, 2, 3], [4, 5, 6, 7]])
            self.assertEqual(my_peers, [0, 1, 2, 3] if rank < 4 else [4, 5, 6, 7])
            self.assertEqual(local_idx, rank % 4)

    def test_dp_sizes_slices_to_intra_numa_peers(self):
        emb = engram.EngramEmbedding.__new__(engram.EngramEmbedding)
        emb.tp_size = 8
        emb._shard_world = 4
        emb._numa_peers = [4, 5, 6, 7]
        fb_varlen = SimpleNamespace(
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: False)
        )
        fb_maxlen = SimpleNamespace(
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: True)
        )
        fake_par = SimpleNamespace(attn_cp_size=1, attn_dp_size=8, attn_dp_rank=5)
        global_sizes = [10, 20, 30, 40, 50, 60, 70, 80]
        with (
            patch.object(engram, "_is_hip", False),
            patch.object(engram, "get_parallel", return_value=fake_par),
            patch.object(engram, "world_dp_gather_enabled", return_value=False),
            patch.object(engram, "get_dp_global_num_tokens", return_value=global_sizes),
            patch.object(engram, "get_global_dp_buffer_len", return_value=8 * 16),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            self.assertEqual(
                emb._dp_sizes(torch.zeros((60, 24)), fb_varlen),
                [50, 60, 70, 80],
            )
            self.assertEqual(
                emb._dp_sizes(torch.zeros((16, 24)), fb_maxlen),
                [16, 16, 16, 16],
            )

    def test_dp_global_buffer_lookup_avoids_cross_replica_reduce_scatter(self):
        emb = engram.EngramEmbedding.__new__(engram.EngramEmbedding)
        emb.tp_size = 8
        emb.dim = 4
        emb._shard_world = 4
        emb._numa_peers = [0, 1, 2, 3]
        called = {"rs": 0, "reduce": 0, "scatter": 0}
        emb._owned_rows = lambda ids: torch.ones((*ids.shape, 4), dtype=torch.bfloat16)

        def fake_reduce(v):
            called["reduce"] += 1
            return v

        def fake_scatter(local, glob, fb):
            called["scatter"] += 1
            local.copy_(glob[: local.shape[0]])

        emb._reduce_owned_rows = fake_reduce
        fb = SimpleNamespace(
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: True)
        )
        with (
            patch.object(engram, "get_global_dp_buffer_len", return_value=16),
            patch.object(engram, "dp_gather_replicate", lambda dst, src, fb: dst.zero_()),
            patch.object(
                engram,
                "get_parallel",
                return_value=SimpleNamespace(attn_dp_size=8),
            ),
            patch.object(engram, "is_dp_gatherv_active", return_value=False),
            patch.object(
                engram,
                "dp_reduce_scatter_tensor",
                side_effect=lambda *a, **k: called.__setitem__("rs", called["rs"] + 1),
            ),
            patch.object(engram, "dp_scatter", side_effect=fake_scatter),
        ):
            out = emb._dp_global_buffer_lookup(
                torch.zeros((2, 3), dtype=torch.int32), fb
            )
        self.assertEqual(tuple(out.shape), (2, 3, 4))
        self.assertEqual(called, {"rs": 0, "reduce": 1, "scatter": 1})

    def test_finish_load_zero_huge_pages_logs_without_error(self):
        ht = engram._HostTable.__new__(engram._HostTable)
        ht.dirty = True
        ht.replication = EngramReplication.PER_NUMA
        ht.bytes = torch.zeros(16, dtype=torch.uint8)
        ht.group = SimpleNamespace(barrier=lambda: None)
        with (
            patch.object(engram, "_huge_pages_backing", return_value=(1024, 0)),
            patch.object(engram, "_thp_mode", return_value="never"),
        ):
            ht.finish_load("L1")
        self.assertFalse(ht.dirty)


    def test_numa_shard_group_disables_custom_allreduce(self):
        engram._NUMA_SHARD_GROUP_CACHE.clear()
        calls = []

        def fake_init_group(ranks, local_rank, backend, **kwargs):
            calls.append((ranks, local_rank, backend, kwargs))
            return SimpleNamespace(ranks=ranks[0])

        tp_group = SimpleNamespace(
            rank_in_group=0,
            world_size=8,
            local_rank=0,
            ranks=list(range(8)),
            cpu_group="cpu",
            device_group="dev",
        )
        keys = [("h", 1, 0 if r < 4 else 1) for r in range(8)]

        def fake_ago(out_list, obj, group=None):
            out_list[:] = list(keys)

        from sglang.srt.distributed import parallel_state

        with (
            patch.object(torch.distributed, "all_gather_object", side_effect=fake_ago),
            patch.object(torch.distributed, "get_backend", return_value="nccl"),
            patch.object(
                parallel_state, "init_model_parallel_group", side_effect=fake_init_group
            ),
        ):
            _, peers, idx = engram._get_or_create_numa_shard_group(tp_group, keys[0])
        self.assertEqual(peers, [0, 1, 2, 3])
        self.assertEqual(idx, 0)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][3].get("use_custom_allreduce"), False)
        engram._NUMA_SHARD_GROUP_CACHE.clear()


    def test_numa_shard_group_disables_custom_allreduce(self):
        engram._NUMA_SHARD_GROUP_CACHE.clear()
        calls = []

        def fake_init_group(ranks, local_rank, backend, **kwargs):
            calls.append((ranks, local_rank, backend, kwargs))
            return SimpleNamespace(ranks=ranks[0])

        tp_group = SimpleNamespace(
            rank_in_group=0,
            world_size=8,
            local_rank=0,
            ranks=list(range(8)),
            cpu_group="cpu",
            device_group="dev",
        )
        keys = [("h", 1, 0 if r < 4 else 1) for r in range(8)]

        def fake_ago(out_list, obj, group=None):
            out_list[:] = list(keys)

        from sglang.srt.distributed import parallel_state

        with (
            patch.object(torch.distributed, "all_gather_object", side_effect=fake_ago),
            patch.object(torch.distributed, "get_backend", return_value="nccl"),
            patch.object(
                parallel_state, "init_model_parallel_group", side_effect=fake_init_group
            ),
        ):
            _, peers, idx = engram._get_or_create_numa_shard_group(tp_group, keys[0])
        self.assertEqual(peers, [0, 1, 2, 3])
        self.assertEqual(idx, 0)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][3].get("use_custom_allreduce"), False)
        engram._NUMA_SHARD_GROUP_CACHE.clear()



    def test_engram_config_per_numa_vmm_validation(self):
        cfg = EngramConfig.from_dict(
            {"placement": "cpu", "replication": "per_numa_vmm"}
        )
        self.assertEqual(cfg.placement, EngramPlacement.CPU)
        self.assertEqual(cfg.replication, EngramReplication.PER_NUMA_VMM)
        with self.assertRaises(ValueError):
            EngramConfig.from_dict(
                {"placement": "gpu", "replication": "per_numa_vmm"}
            )

    def test_raw_host_buffer_view_zero_copy_and_lifetime(self):
        import sglang.srt.layers.engram as engram_mod

        buf = bytearray(64)
        arr_backing = np.frombuffer(buf, dtype=np.uint8)
        ptr = int(arr_backing.ctypes.data)
        marker = {"alive": True}

        class _Owner:
            def __del__(self):
                marker["alive"] = False

        owner = _Owner()
        view = engram_mod._RawHostBufferView(ptr, 64, owner)
        tensor = torch.from_numpy(np.asarray(view))
        self.assertEqual(tensor.data_ptr(), ptr)
        self.assertEqual(tensor.shape, (64,))
        self.assertEqual(tensor.dtype, torch.uint8)
        tensor[7] = 123
        self.assertEqual(buf[7], 123)
        del owner, view
        self.assertTrue(marker["alive"])
        del tensor

    def test_host_table_per_numa_vmm_lifecycle_and_shared_contract(self):
        import gc
        import sglang.srt.layers.engram as engram_mod
        from sglang.srt.utils import cuda_vmm_utils

        backing = bytearray(4 * 1024 * 1024)
        backing_np = np.frombuffer(backing, dtype=np.uint8)
        backing_ptr = int(backing_np.ctypes.data)
        events = []

        class _FakeStruct:
            def __init__(self):
                self.location = SimpleNamespace(type=0, id=0)
                self.type = 0
                self.requestedHandleTypes = 0
                self.flags = 0

        class _FakeDrv:
            class CUresult:
                CUDA_SUCCESS = 0

            class CUmemAllocationType:
                CU_MEM_ALLOCATION_TYPE_PINNED = 1

            class CUmemLocationType:
                CU_MEM_LOCATION_TYPE_DEVICE = 1
                CU_MEM_LOCATION_TYPE_HOST_NUMA = 3

            class CUmemAllocationHandleType:
                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1

            class CUmemAllocationGranularity_flags:
                CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0

            class CUmemAccess_flags:
                CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3

            CUmemAllocationProp = _FakeStruct
            CUmemAccessDesc = _FakeStruct

            def cuMemGetAllocationGranularity(self, prop, flag):
                events.append(("gran", prop.location.type, prop.location.id, prop.requestedHandleTypes))
                return (0, 2 * 1024 * 1024)

            def cuMemCreate(self, size, prop, flags):
                events.append(("create", size, prop.location.type, prop.location.id))
                return (0, 999)

            def cuMemExportToShareableHandle(self, handle, htype, flags):
                r_fd, w_fd = os.pipe()
                os.close(w_fd)
                events.append(("export", handle, htype))
                return (0, r_fd)

            def cuCtxGetDevice(self):
                return (0, 4)

            def cuMemAddressReserve(self, size, align, req, flags):
                events.append(("reserve", size, align))
                return (0, backing_ptr)

            def cuMemMap(self, base, size, off, handle, flags):
                events.append(("map", base, size, handle))
                return (0,)

            def cuMemSetAccess(self, base, size, descs, count):
                events.append(
                    (
                        "set_access",
                        count,
                        [(d.location.type, d.location.id, d.flags) for d in descs],
                    )
                )
                return (0,)

            def cuMemUnmap(self, base, size):
                events.append(("unmap", base, size))
                return (0,)

            def cuMemAddressFree(self, base, size):
                events.append(("free", base, size))
                return (0,)

            def cuMemRelease(self, handle):
                events.append(("release", handle))
                return (0,)

        fake_drv = _FakeDrv()
        group = SimpleNamespace(
            rank_in_group=4,
            world_size=8,
            cpu_group="cpu",
            barrier=lambda: events.append(("barrier",)),
        )

        def fake_all_gather(out_list, obj, group=None):
            for i in range(len(out_list)):
                out_list[i] = 1 if i in (0, 4) else 0

        def fake_exchange(cpu_group, rank, world, local_fds, counts):
            events.append(("exchange", rank, len(local_fds), counts))
            r_fd, w_fd = os.pipe()
            os.close(w_fd)
            return {(0, 0): r_fd}

        cudart_register_called = []

        with (
            patch.object(engram_mod, "_gpu_numa_node", return_value=1),
            patch.object(engram_mod, "_host_replica_identity", return_value=("h", 1)),
            patch.object(engram_mod, "_partition_numa_replicas", return_value=(4, 0, 4)),
            patch.object(cuda_vmm_utils, "_get_cuda_driver", return_value=fake_drv),
            patch.object(cuda_vmm_utils, "exchange_posix_fds", side_effect=fake_exchange),
            patch("torch.distributed.all_gather_object", side_effect=fake_all_gather),
            patch(
                "torch.cuda.cudart",
                side_effect=lambda: SimpleNamespace(
                    cudaHostRegister=lambda *a: cudart_register_called.append(a) or 0
                ),
            ),
        ):
            ht = engram_mod._HostTable(
                EngramReplication.PER_NUMA_VMM, 3 * 1024 * 1024, "layer1", group
            )
            self.assertEqual(cudart_register_called, [])
            self.assertEqual(ht.device_ptr, backing_ptr)
            self.assertEqual(ht.bytes.data_ptr(), backing_ptr)
            self.assertEqual(ht.bytes.numel(), 3 * 1024 * 1024)
            self.assertEqual(ht.vmm_alloc.size, 4 * 1024 * 1024)
            self.assertEqual(ht.vmm_alloc.granularity, 2 * 1024 * 1024)
            self.assertTrue(ht.numa_bound)
            self.assertEqual(ht.owner_rank, 4)
            self.assertEqual(ht.replica_rank, 0)
            self.assertEqual(ht.replica_size, 4)

            # Verify access descriptors include BOTH DEVICE(4) and HOST_NUMA(1).
            access_ev = [e for e in events if e[0] == "set_access"][0]
            self.assertEqual(access_ev[1], 2)
            self.assertEqual(access_ev[2], [(1, 4, 3), (3, 1, 3)])

            # finish_load should barrier and log cleanly without warning.
            ht.dirty = True
            with self.assertLogs(engram_mod.logger, level="INFO") as cm:
                ht.finish_load("layer 1")
            self.assertTrue(any("per_numa_vmm" in m for m in cm.output))

            ht.vmm_alloc.close()
            self.assertIn(("unmap", backing_ptr, 4 * 1024 * 1024), events)
            self.assertIn(("free", backing_ptr, 4 * 1024 * 1024), events)
            self.assertIn(("release", 999), events)
            del ht
            gc.collect()

    def test_posix_fd_scm_rights_roundtrip_in_container(self):
        import socket
        from sglang.srt.utils.cuda_vmm_utils import _recv_fd, _send_fd

        s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        r_fd, w_fd = os.pipe()
        try:
            os.write(w_fd, b"vmm_ok")
            _send_fd(s1, r_fd, src_rank=4, base_idx=0)
            src_rank, base_idx, recv_fd = _recv_fd(s2)
            try:
                self.assertEqual((src_rank, base_idx), (4, 0))
                self.assertEqual(os.read(recv_fd, 6), b"vmm_ok")
            finally:
                os.close(recv_fd)
        finally:
            os.close(r_fd)
            os.close(w_fd)
            s1.close()
            s2.close()

if __name__ == "__main__":
    unittest.main()


def test_per_numa_vmm_drops_checkpoint_page_cache(monkeypatch):
    """per_numa_vmm must drop checkpoint page cache in finish_load on rank 0."""
    from types import SimpleNamespace
    from sglang.srt.layers import engram

    calls = []
    monkeypatch.setattr(engram, "drop_checkpoint_page_cache", lambda: calls.append(1) or (0, 0))

    barriers = []
    tbl = object.__new__(engram._HostTable)
    tbl.dirty = True
    tbl.replication = engram.EngramReplication.PER_NUMA_VMM
    tbl.group = SimpleNamespace(rank_in_group=0, barrier=lambda: barriers.append(1))
    tbl.vmm_alloc = SimpleNamespace(granularity=2 * 1024 * 1024)
    tbl.numa_node = 0
    tbl.nbytes = 64 * 1024 * 1024

    tbl.finish_load("L1")
    assert barriers == [1]
    assert calls == [1]

    # Non-zero rank must not redundantly invoke posix_fadvise
    tbl.dirty = True
    tbl.group = SimpleNamespace(rank_in_group=4, barrier=lambda: barriers.append(2))
    tbl.finish_load("L1")
    assert barriers == [1, 2]
    assert calls == [1]
