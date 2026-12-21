from unittest.mock import MagicMock, Mock

from sglang.srt.fault_tolerance import dpc_watchdog as watchdog
from sglang.srt.managers.io_struct import FaultToleranceDPExitOutput


def test_watchdog_reports_dead_dp_once(monkeypatch):
    send = Mock()
    monkeypatch.setattr(watchdog, "get_zmq_socket", MagicMock())
    monkeypatch.setattr(watchdog, "sock_send", send)
    monitor = watchdog.DPCFaultToleranceWatchdog(
        context=Mock(),
        tokenizer_endpoint="ipc://test",
        processes=[Mock(exitcode=None), Mock(exitcode=-9)],
        process_dp_ranks=[0, 3],
    )
    monitor._stop_event.wait = Mock(side_effect=[False, False, True])
    monitor._monitor_loop()
    send.assert_called_once()
    assert send.call_args.args[1] == FaultToleranceDPExitOutput(dp_rank=3)
