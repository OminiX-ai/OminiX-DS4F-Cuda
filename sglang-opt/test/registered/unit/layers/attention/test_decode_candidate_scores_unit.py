"""CPU unit tests for C4a decode candidate-only scoring & DeepGEMM publish."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks, scoring
from sglang.srt.layers.attention.dsv4.v41_indexer.types import DecodeInputs


class _StubSelector:
    needs_topk_plan = False

    def dense(self, scores, k):
        top = scores.topk(k, dim=-1, sorted=False)
        return top.values, top.indices

    def amax_blocks(self, logits, lens, num_blocks, topk_blocks):
        bs = logits.shape[0]
        k = min(topk_blocks, logits.shape[1] // 8)
        return torch.arange(k, dtype=torch.int32).unsqueeze(0).expand(bs, k).contiguous()

    def paged_from_metadata(self, logits, metadata, out, rows=None, plan=None):
        bs = logits.shape[0]
        out[:bs, :4] = torch.arange(4, dtype=torch.int32)


class TestDecodeCandidateScoresUnit(unittest.TestCase):
    def _make_inputs(self, *, rows=4, capacity=2048, ratio=1, topk=8):
        lens = torch.tensor([1500, 1499, 9, 1], dtype=torch.int64)[:rows]
        req = torch.zeros(rows, dtype=torch.int32)
        req_table = torch.arange(capacity * ratio, dtype=torch.int32).unsqueeze(0)
        indexer = SimpleNamespace(
            queries=lambda q, freqs: q,
            head_weights=lambda x: x,
            index_topk=topk,
            n_heads=32,
            n_local_heads=32,
        )
        metadata = SimpleNamespace(
            max_compressed_seq_len=capacity,
            compressed_seq_lens=lens.to(torch.int32),
            deep_gemm_metadata=MagicMock(),
            compressed_page_size=64,
        )
        out = torch.full((rows, topk), -7, dtype=torch.int32)
        inputs = DecodeInputs(
            indexer=indexer,
            layer_id=0,
            compress_ratio=ratio,
            freqs_cis=torch.zeros(capacity * ratio + 1),
            x=torch.ones((rows, 32)),
            q_lora=torch.ones((rows, 32, 128)),
            positions=lens * ratio - 1,
            req_rows=req,
            paged_metadata=metadata,
            out_page_indices=out,
            is_verify=True,
        )
        return inputs, req_table, lens

    def test_decode_candidate_width_threshold(self):
        inputs, req_table, _ = self._make_inputs(capacity=2048, ratio=1)
        self.assertEqual(
            scoring.decode_candidate_width(
                inputs=inputs, req_to_token=req_table, num_blocks=128, block_size=8
            ),
            1024,
        )
        # More than half capacity -> returns 0 (fall back to normal path).
        self.assertEqual(
            scoring.decode_candidate_width(
                inputs=inputs, req_to_token=req_table, num_blocks=129, block_size=8
            ),
            0,
        )

    def test_select_decode_candidates_sorts_by_position_and_masks_invalid(self):
        inputs, req_table, lens = self._make_inputs(rows=2, capacity=2048, ratio=1, topk=4)
        # Row 0 has len=1500, Row 1 has len=1499. Blocks include valid and -1 padding.
        blocks = torch.tensor([[2, 0, -1, 1], [187, 0, -1, -1]], dtype=torch.int32)
        # Fake fp4_index_logits_decode returning deterministic increasing scores by column.
        def fake_decode(q, weights, slots, fake_lens, table, page_size):
            bs, width = slots.shape
            # Make higher slot indices score higher, verifying argsort sorts by position.
            return slots.float()

        pool = SimpleNamespace(
            get_index_k_with_scale_buffer=lambda layer: torch.zeros((4, 64 * 68), dtype=torch.uint8)
        )
        with patch.object(scoring, "fp4_index_logits_decode", side_effect=fake_decode):
            scoring.select_decode_candidates(
                inputs=inputs,
                token_to_kv_pool=pool,
                req_to_token=req_table,
                blocks=blocks,
                block_size=8,
                selector=_StubSelector(),
            )
        # Row 0: blocks [2 (16..23), 0 (0..7), -1, 1 (8..15)] -> top-4 scores are 20,21,22,23, sorted by pos!
        self.assertEqual(inputs.out_page_indices[0].tolist(), [20, 21, 22, 23])
        # Row 1: len=1499, block 187 covers 1496..1503 -> valid 1496,1497,1498 + block 0 (7) -> sorted [7, 1496, 1497, 1498].
        self.assertEqual(inputs.out_page_indices[1].tolist(), [7, 1496, 1497, 1498])

    def test_publish_and_consume_skip_mask_and_full_scores_when_candidate_only(self):
        inputs, req_table, lens = self._make_inputs(rows=2, capacity=2048, ratio=1, topk=4)
        pool = SimpleNamespace(
            get_index_k_with_scale_buffer=lambda layer: torch.zeros((4, 64 * 68), dtype=torch.uint8)
        )
        backend = dense_blocks.DenseBlocksBackend(
            token_to_kv_pool=pool,
            req_to_token=req_table,
            candidate_topk_blocks=16,
            candidate_block_size=8,
            use_deep_gemm_publish=False,
            use_deep_gemm_consume=False,
            selector=_StubSelector(),
            use_decode_candidate_only_scores=True,
        )
        paged = scoring.PagedDecodeScores(
            bs=2,
            lmax=2048,
            lens=lens.to(torch.int32),
            scores=torch.zeros((2, 2048)),
            req=inputs.req_rows,
            req_to_token=req_table,
            ratio=1,
            plan=None,
            has_candidate_mask=False,
        )
        with (
            patch.object(dense_blocks, "decode_scores", return_value=paged),
            patch.object(dense_blocks, "select_decode"),
            patch.object(dense_blocks, "candidate_block_mask") as mock_mask,
        ):
            published = backend.publish_decode(inputs)
        self.assertIsNotNone(published)
        self.assertIsNone(published.decode_mask)
        mock_mask.assert_not_called()

        with (
            patch.object(dense_blocks, "decode_scores") as mock_ds,
            patch.object(dense_blocks, "select_decode_candidates") as mock_cand,
        ):
            backend.consume_decode(inputs, published)
        mock_ds.assert_not_called()
        mock_cand.assert_called_once()

    def test_deep_gemm_publish_decode_populates_mask_when_candidate_only_off(self):
        inputs, req_table, _ = self._make_inputs(rows=2, capacity=2048, ratio=1, topk=4)
        pool = SimpleNamespace(
            get_index_k_with_scale_buffer=lambda layer: torch.zeros((4, 64 * 68), dtype=torch.uint8)
        )
        fake_data = SimpleNamespace(
            k_cache=torch.zeros((1,)),
            weights=torch.ones((2, 32)),
            paged_logits_args=lambda meta, rows: (None, None, None, None),
        )
        for cand_only in (False, True):
            backend = dense_blocks.DenseBlocksBackend(
                token_to_kv_pool=pool,
                req_to_token=req_table,
                candidate_topk_blocks=16,
                candidate_block_size=8,
                use_deep_gemm_publish=False,
                use_deep_gemm_consume=False,
                selector=_StubSelector(),
                use_decode_candidate_only_scores=cand_only,
                use_deep_gemm_decode_publish=True,
            )
            with (
                patch.object(dense_blocks, "get_deep_gemm_decode_data", return_value=fake_data),
                patch.object(
                    dense_blocks,
                    "deep_gemm_fp4_paged_mqa_logits",
                    return_value=torch.zeros((2, 2048)),
                ),
                patch.object(
                    dense_blocks,
                    "candidate_block_mask",
                    return_value=torch.ones((2, 256), dtype=torch.uint8),
                ) as mock_mask,
            ):
                published = backend.publish_decode(inputs)
            self.assertIsNotNone(published)
            if cand_only:
                self.assertIsNone(published.decode_mask)
                mock_mask.assert_not_called()
            else:
                self.assertIsNotNone(published.decode_mask)
                mock_mask.assert_called_once()


    def test_deep_gemm_publish_decode_falls_back_when_metadata_none(self):
        inputs, req_table, _ = self._make_inputs(rows=2, capacity=2048, ratio=1, topk=4)
        inputs.paged_metadata.deep_gemm_metadata = None
        pool = SimpleNamespace(
            get_index_k_with_scale_buffer=lambda layer: torch.zeros((4, 64 * 68), dtype=torch.uint8)
        )
        backend = dense_blocks.DenseBlocksBackend(
            token_to_kv_pool=pool,
            req_to_token=req_table,
            candidate_topk_blocks=16,
            candidate_block_size=8,
            use_deep_gemm_publish=False,
            use_deep_gemm_consume=False,
            selector=_StubSelector(),
            use_decode_candidate_only_scores=False,
            use_deep_gemm_decode_publish=True,
        )
        with patch.object(dense_blocks, "decode_scores", return_value=None) as mock_ds:
            self.assertIsNone(backend.publish_decode(inputs))
        mock_ds.assert_called_once()


    def test_deep_gemm_publish_decode_falls_back_when_metadata_none(self):
        inputs, req_table, _ = self._make_inputs(rows=2, capacity=2048, ratio=1, topk=4)
        inputs.paged_metadata.deep_gemm_metadata = None
        pool = SimpleNamespace(
            get_index_k_with_scale_buffer=lambda layer: torch.zeros((4, 64 * 68), dtype=torch.uint8)
        )
        backend = dense_blocks.DenseBlocksBackend(
            token_to_kv_pool=pool,
            req_to_token=req_table,
            candidate_topk_blocks=16,
            candidate_block_size=8,
            use_deep_gemm_publish=False,
            use_deep_gemm_consume=False,
            selector=_StubSelector(),
            use_decode_candidate_only_scores=False,
            use_deep_gemm_decode_publish=True,
        )
        with patch.object(dense_blocks, "decode_scores", return_value=None) as mock_ds:
            self.assertIsNone(backend.publish_decode(inputs))
        mock_ds.assert_called_once()


if __name__ == "__main__":
    unittest.main()
