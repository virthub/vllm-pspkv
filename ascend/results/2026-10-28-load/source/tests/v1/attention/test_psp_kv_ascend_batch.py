# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.v1.attention.backends.psp_kv_ascend_batch import query_ranges


def test_multiple_decode_tokens_are_not_misclassified_as_prefill():
    metadata = SimpleNamespace(
        actual_seq_lengths_q=[1, 2, 3], seq_lens_list=[8193, 32769, 135], num_decodes=3
    )
    assert query_ranges(metadata) == ([0, 1, 2], [1, 2, 3], 3)


def test_mixed_batch_keeps_each_prefill_range_separate():
    metadata = SimpleNamespace(
        actual_seq_lengths_q=[1, 2, 137, 32905],
        seq_lens_list=[500, 90, 135, 32768],
        num_decodes=2,
    )
    assert query_ranges(metadata) == ([0, 1, 2, 137], [1, 2, 137, 32905], 2)


def test_chunked_prefill_fails_instead_of_recalibrating_old_cache():
    metadata = SimpleNamespace(
        actual_seq_lengths_q=[1, 129], seq_lens_list=[500, 8192], num_decodes=1
    )
    with pytest.raises(NotImplementedError, match="unchunked"):
        query_ranges(metadata)


def test_multiple_queries_per_decode_are_rejected():
    metadata = SimpleNamespace(
        actual_seq_lengths_q=[2], seq_lens_list=[500], num_decodes=1
    )
    with pytest.raises(ValueError, match="one decode"):
        query_ranges(metadata)
