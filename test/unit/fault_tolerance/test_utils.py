from types import SimpleNamespace

import pytest
import torch
from sglang.srt.fault_tolerance.utils import (
    is_fault_tolerance_enabled,
    poll_ft_rank_faults,
)
from sglang.srt.runtime_context import get_context


@pytest.mark.parametrize("enabled", [False, True])
def test_ft_flag_follows_runtime_config(enabled):
    with get_context().override_server_args(enable_fault_tolerance=enabled):
        assert is_fault_tolerance_enabled() is enabled


def test_ft_checks_transport_before_retirement():
    marks = torch.tensor([0, 0, 0, 1], dtype=torch.int32)
    buffer = SimpleNamespace(
        group_size=4, query_mask_buffer=lambda out: out.copy_(marks)
    )
    ep = SimpleNamespace(buffer=buffer, mask_buffer=None)
    backend = SimpleNamespace(_state=lambda: ep)
    state = SimpleNamespace(
        active_ranks=torch.tensor([1, 0, 1, 0], dtype=torch.int32), effective_ep_size=3
    )
    poll_ft_rank_faults(state, backend)
    assert state.active_ranks.tolist() == [1, 0, 1, 0]
    marks[2] = 1
    poll_ft_rank_faults(state, backend)
    assert state.active_ranks.tolist() == [1, 0, 0, 0]
