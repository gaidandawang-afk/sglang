import asyncio
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from sglang.srt.managers import io_struct as io
from sglang.srt.managers import tokenizer_manager
from sglang.srt.managers.tokenizer_manager import TokenizerManager


def test_watchdog_heartbeat_is_not_inference_progress(monkeypatch):
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.last_receive_tstamp = 0
    tm.soft_watchdog = MagicMock()
    tm.recv_from_detokenizer = Mock()
    tm.fault_tolerance = Mock()
    heartbeat = io.FaultToleranceWatchdogHeartbeatOutput(
        first_global_rank=2, dp_ranks=[1]
    )
    recv = AsyncMock(side_effect=[heartbeat, asyncio.CancelledError()])
    monkeypatch.setattr(tokenizer_manager, "async_sock_recv", recv)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(tm.handle_loop())
    tm.fault_tolerance.state.observe_watchdog_heartbeat.assert_called_once_with(2, [1])
    assert tm.last_receive_tstamp == 0
