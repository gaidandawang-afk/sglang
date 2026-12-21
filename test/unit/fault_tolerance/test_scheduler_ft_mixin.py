from unittest.mock import Mock

from sglang.srt.managers import scheduler_ft_mixin as ft
from sglang.srt.runtime_context import get_context, get_parallel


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
    runner.update_fault_tolerance_active_ranks.assert_called_once_with(
        req.active_mask, "scale"
    )
    scheduler.pause_state.resume.assert_not_called()
    assert ack.rank == 0 and ack.error is None
