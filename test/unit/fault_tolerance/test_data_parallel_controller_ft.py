from unittest.mock import Mock

import pytest
from sglang.srt.managers import data_parallel_controller as dpc
from sglang.srt.runtime_context import get_context


@pytest.mark.parametrize("rank", [None, 0])
def test_disconnected_worker_rejects_request_without_blocking(monkeypatch, rank):
    controller = dpc.DataParallelController.__new__(dpc.DataParallelController)
    controller.workers = [object()]
    controller._active_workers = [0]
    controller._draining_slots = set()
    controller.round_robin_counter = 0
    controller.send_to_tokenizer = object()
    req = Mock(rid="r", routed_dp_rank=rank)
    sender = Mock(side_effect=[dpc.zmq.Again(), None])
    monkeypatch.setattr(dpc, "sock_send", sender)
    with get_context().override_server_args(enable_fault_tolerance=True):
        controller.round_robin_scheduler(req)
    send, reject = sender.call_args_list
    assert send.kwargs["flags"] == dpc.zmq.NOBLOCK
    assert reject.args[1].rid == req.rid
    assert reject.args[1].finished_reason["status_code"] == 503
