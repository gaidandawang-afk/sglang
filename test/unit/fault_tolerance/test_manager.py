import asyncio
from unittest.mock import Mock

from sglang.srt.fault_tolerance.manager import FaultToleranceManager
from sglang.srt.managers import io_struct as io
from sglang.srt.runtime_context import get_context


def test_scale_down_commits_only_after_route_ack():
    commands = []

    async def send(req):
        if isinstance(req, io.ActiveRanksOutput):
            assert req.status == [True, False]
            assert manager.routed_dp_ranks(2) == {0, 1}
            manager.handle_route_update_ack(
                io.RouteUpdateAckOutput(request_id=req.request_id)
            )
            return
        assert req.target_ranks == [0]
        commands.append(req.command)
        manager.handle_command_output(
            io.FaultToleranceCommandReqOutput(
                request_id=req.request_id, command=req.command, rank=0
            )
        )

    async def recover():
        manager.bind_event_loop(asyncio.get_running_loop())
        manager.state.observe_rank_fault(0)
        assert await manager._apply_retry(1) == "retry_requires_all_expected_dp_paused"
        assert await manager._apply_scale_down([1], 1) is None
        assert commands == ["scale_down_prepare", "scale_down"]
        assert manager.routed_dp_ranks(2) == {0}

    with get_context().override_server_args(tp_size=2, attn_dp_size=2):
        manager = FaultToleranceManager(
            send_to_scheduler=send, on_scale_down_committed=Mock()
        )
        asyncio.run(recover())
