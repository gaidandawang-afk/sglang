from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.elastic_ep import elastic_ep
from sglang.srt.managers import scheduler_ft_mixin as ft
from sglang.srt.managers.scheduler_components import dp_attn
from sglang.srt.managers.scheduler_components.dp_attn import DPExtensionWord
from sglang.srt.runtime_context import get_context, get_parallel


def test_pause_vote_tracks_scheduler():
    scheduler = SimpleNamespace(_ft_pause_vote=None)
    callbacks = ft.SchedulerFaultToleranceMixin._ft_pause_vote_callbacks
    assert callbacks(scheduler) == {}
    scheduler._ft_pause_vote = False
    hooks = callbacks(scheduler)
    word = DPExtensionWord(hooks["get_extension_word"](None))
    hooks["on_extension_word"](word)
    word.words = torch.tensor([[0, 0], [0, 1]])
    with pytest.raises(ft.FaultTolerancePause):
        hooks["on_extension_word"](word)
    scheduler._ft_pause_vote = True
    with pytest.raises(ft.FaultTolerancePause):
        hooks["on_extension_word"](DPExtensionWord(hooks["get_extension_word"](None)))


def test_prepare_installs_mask_without_resuming():
    scheduler = ft.SchedulerFaultToleranceMixin()
    scheduler.pause_state = Mock(paused=True)
    scheduler.tp_worker = Mock()
    req = ft.FaultToleranceCommandReqInput(
        request_id="scale",
        command="scale_down_prepare",
        target_ranks=[0],
        active_mask=[True, False],
    )
    with get_context().override_server_args(tp_size=2, attn_dp_size=2):
        with get_parallel().override(
            launch_world_rank=0, attn_tp_rank=0, attn_cp_rank=0
        ):
            ack = scheduler.handle_fault_tolerance_command(req)
    runner = scheduler.tp_worker.model_runner
    runner.update_fault_tolerance_active_ranks.assert_called_once_with(req.active_mask)
    scheduler.pause_state.resume.assert_not_called()
    assert ack.rank == 0 and ack.error is None


def test_ft_keeps_gather_width_only_for_masked_tail(monkeypatch):
    state = SimpleNamespace(
        effective_ep_size=3,
        active_ranks_cpu=torch.tensor([1, 1, 1, 0]),
        has_scaled=True,
        pending_ep_size=None,
    )
    monkeypatch.setattr(ft.ElasticEPStateManager, "_instance", state)
    monkeypatch.setattr(dp_attn, "world_dp_gather_enabled", lambda: True)
    monkeypatch.setattr(dp_attn, "dp_gather_width", lambda: 3)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)

    def width():
        return dp_attn._resolve_elastic_world_num_dp_ranks(
            3, group=None, local_num_tokens=1, local_forward_mode=1
        )

    with get_context().override_server_args(
        tp_size=3, attn_dp_size=3, enable_fault_tolerance=True
    ):
        with pytest.raises(RuntimeError, match="exceeds WORLD size"):
            width()
        state.active_ranks_cpu[2] = 0
        assert width() == 3
        state.pending_ep_size = 4
        with pytest.raises(RuntimeError, match="exceeds WORLD size"):
            width()
    state.pending_ep_size = None
    with get_context().override_server_args(tp_size=3, attn_dp_size=3):
        with pytest.raises(RuntimeError, match="exceeds WORLD size"):
            width()


@pytest.mark.parametrize("removed", [1, 2])
def test_fixed_nixl_scale_down_masks_peer_before_dispatch(monkeypatch, removed):
    active = torch.ones(3, dtype=torch.int32)
    active[removed] = 0
    state = SimpleNamespace(
        has_scaled=False, effective_ep_size=3, active_ranks_cpu=active
    )
    monkeypatch.setattr(ft.ElasticEPStateManager, "_instance", state)
    backend = Mock()
    monkeypatch.setattr(elastic_ep, "_get_retire_buffer_cls", lambda: backend)
    elastic_ep.mask_inactive_ep_peers()
    backend._mask_unwired.assert_called_once_with(backend._state(), [removed])
