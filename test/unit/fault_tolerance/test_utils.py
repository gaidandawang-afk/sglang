from types import SimpleNamespace

import pytest
import torch

from sglang.srt.arg_groups.parallel_hook import (
    handle_elastic_ep,
    handle_fault_tolerance,
)
from sglang.srt.fault_tolerance.utils import (
    is_fault_tolerance_enabled,
    poll_ft_rank_faults,
)
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs


@pytest.mark.parametrize("enabled", [False, True])
def test_ft_flag_follows_runtime_config(enabled):
    with get_context().override_server_args(enable_fault_tolerance=enabled):
        assert is_fault_tolerance_enabled() is enabled


@pytest.mark.parametrize("strategy", ["pause", "continue"])
@pytest.mark.parametrize("capacity", [2, 4])
def test_ft_strategy_with_elastic_capacity(strategy, capacity):
    args = ServerArgs(
        model_path="dummy",
        tp_size=2,
        ep_size=2,
        attn_dp_size=2,
        moe_dense_tp_size=1,
        elastic_ep_backend="mooncake",
        moe_a2a_backend="nixl",
        max_ep_size=capacity,
        enable_dp_lm_head=True,
        load_balance_method="round_robin",
        enable_eplb=True,
        enable_fault_tolerance=True,
        fault_tolerance_on_error_strategy=strategy,
        cuda_graph_config=CudaGraphConfig(decode=PhaseConfig(), prefill=PhaseConfig()),
    )
    handle_elastic_ep(args)
    if strategy == "continue" and capacity > args.tp_size:
        with pytest.raises(AssertionError, match="fixed EP size"):
            handle_fault_tolerance(args)
    else:
        handle_fault_tolerance(args)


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
