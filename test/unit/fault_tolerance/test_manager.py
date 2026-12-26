import asyncio
from unittest.mock import Mock

from sglang.srt.fault_tolerance import ft_state
from sglang.srt.fault_tolerance.manager import FaultToleranceManager as Manager
from sglang.srt.managers import io_struct as io
from sglang.srt.runtime_context import get_context


def test_scale_down_commits_only_after_route_ack():
    commands = []

    async def send(req):
        rid = req.request_id
        if isinstance(req, io.ActiveRanksOutput):
            assert req.status == [True, False] and ft.routed_dp_ranks() == {0, 1}
            ft.handle_route_update_ack(Mock(request_id=rid))
        elif req.command == "pause":
            ft.handle_rank_fault(io.FaultToleranceRankFaultOutput(rank=0))
        else:
            assert req.target_ranks == [0]
            commands.append(req.command)
            ack = Mock(request_id=rid, command=req.command, rank=0, error=None)
            ft.handle_command_output(ack)

    async def recover():
        ft.bind_event_loop(asyncio.get_running_loop())
        ft.submit(Mock(instruction="pause", params=Mock(target_dp_ranks=None)))
        await asyncio.sleep(0)
        assert ft.state.unhealthy_dp_ranks == {0}
        ft.submit(Mock(instruction="retry", request_id="early"))
        await ft._recovery_task
        assert ft.status()[1]["ft_error"] == "retry_requires_all_expected_dp_paused"
        ft.submit(Mock(instruction="scale_down", params=Mock(removed_dp_ranks=[1])))
        await ft._recovery_task
        assert commands == ["scale_down_prepare", "scale_down"]
        assert ft.routed_dp_ranks() == {0}

    with get_context().override_server_args(tp_size=2, attn_dp_size=2):
        ft = Manager(
            send_to_scheduler=send,
            get_dp_size=lambda: 2,
            on_scale_down_committed=Mock(),
        )
        asyncio.run(recover())


def test_watchdog_timeout_only_changes_status(monkeypatch):
    clock = Mock()
    monkeypatch.setattr(ft_state, "time", clock)
    with get_context().override_server_args(tp_size=4, attn_dp_size=4):
        ft = Manager(
            send_to_scheduler=Mock(),
            get_dp_size=lambda: 4,
            on_scale_down_committed=Mock(),
        )

        def statuses():
            return [e["status"] for e in ft.status()[1]["engines"]]

        clock.monotonic.return_value = 0
        ft.state.observe_watchdog_heartbeat(1, [1, 2, 3])
        clock.monotonic.return_value = 59
        assert statuses() == ["healthy"] * 4
        clock.monotonic.return_value = 60
        assert statuses() == ["healthy"] + ["unreachable"] * 3
        assert ft.routed_dp_ranks() == {0, 1, 2, 3}
        assert ft.admission_error(1) is None
        ft.state.diagnosing_dp_ranks.add(1)
        ft.state.unhealthy_dp_ranks.add(2)
        ft.state.exited_dp_ranks.add(3)
        assert statuses() == ["healthy", "diagnosing", "unhealthy", "dead"]
        ft.state.clear_fault(1)
        ft.state.observe_watchdog_heartbeat(1, [1, 2, 3])
        assert statuses() == ["healthy", "healthy", "unhealthy", "dead"]
