from unittest.mock import MagicMock, Mock

from sglang.srt.fault_tolerance import dpc_watchdog as watchdog
from sglang.srt.managers.io_struct import (
    FaultToleranceDPExitOutput,
    FaultToleranceWatchdogHeartbeatOutput,
)


def test_watchdog_reports_dead_dp_once(monkeypatch):
    send = Mock(side_effect=[watchdog.zmq.Again(), None, None, None])
    monkeypatch.setattr(watchdog, "get_zmq_socket", MagicMock())
    monkeypatch.setattr(watchdog, "sock_send", send)
    monkeypatch.setattr(watchdog, "wait", Mock(side_effect=[[], [], [13], [10]]))
    monitor = watchdog.DPCFaultToleranceWatchdog(
        context=MagicMock(),
        first_global_rank=0,
        tokenizer_endpoint="ipc://test",
        processes=[Mock(sentinel=10, exitcode=0), Mock(sentinel=13, exitcode=-9)],
        process_dp_ranks=[0, 3],
    )
    monitor._monitor_loop()
    heartbeat = FaultToleranceWatchdogHeartbeatOutput(
        first_global_rank=0, dp_ranks=[0, 3]
    )
    assert send.call_args_list[0].kwargs["flags"] == watchdog.zmq.NOBLOCK
    assert [call.args[1] for call in send.call_args_list] == [
        heartbeat,
        heartbeat,
        FaultToleranceDPExitOutput(dp_rank=3),
        FaultToleranceDPExitOutput(dp_rank=0),
    ]
