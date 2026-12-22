from unittest.mock import MagicMock, Mock

from sglang.srt.fault_tolerance import dpc_watchdog as watchdog
from sglang.srt.managers.io_struct import FaultToleranceDPExitOutput


def test_watchdog_reports_dead_dp_once(monkeypatch):
    send = Mock()
    monkeypatch.setattr(watchdog, "get_zmq_socket", MagicMock())
    monkeypatch.setattr(watchdog, "sock_send", send)
    monkeypatch.setattr(watchdog, "wait", Mock(side_effect=[[13], [10]]))
    monitor = watchdog.DPCFaultToleranceWatchdog(
        context=Mock(),
        tokenizer_endpoint="ipc://test",
        processes=[Mock(sentinel=10, exitcode=0), Mock(sentinel=13, exitcode=-9)],
        process_dp_ranks=[0, 3],
    )
    monitor._monitor_loop()
    assert [call.args[1] for call in send.call_args_list] == [
        FaultToleranceDPExitOutput(dp_rank=3),
        FaultToleranceDPExitOutput(dp_rank=0),
    ]
