import asyncio
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

from sglang.srt.fault_tolerance.protocol import ScaleDownRequest
from sglang.srt.managers import io_struct as io
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.runtime_context import get_context
from sglang.srt.utils.common import TypeBasedDispatcher


def test_continue_requires_confirmed_rejoin():
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.elastic_worker_count = 4
    tm._dispatch_to_scheduler = Mock()
    tm._result_dispatcher = TypeBasedDispatcher([])

    async def check_replies():
        comm = tm.get_internal_state_communicator
        call = asyncio.create_task(comm(None))
        await asyncio.sleep(0)
        comm.handle_recv(1, sender=1)
        tm.update_ft_dp_exit(io.FaultToleranceDPExitOutput(dp_rank=1))
        tm.update_active_ranks(io.ActiveRanksOutput(status=[True] * 4))
        assert tm.fault_tolerance.admission_error(1)
        for rank in (0, 1, 2, 3):
            comm.handle_recv(rank, sender=rank)
        assert await asyncio.wait_for(call, timeout=1) == [0, 2, 3]
        tm.update_ft_dp_recovered(io.FaultToleranceDPRecoveredOutput(dp_ranks=[1]))
        assert tm.fault_tolerance.admission_error(1) is None
        assert tm._dispatch_to_scheduler.call_args.args[0].status == [True] * 4
        assert comm._fan_out == 4

    with get_context().override_server_args(
        tp_size=4,
        attn_dp_size=4,
        enable_dp_attention_local_control_broadcast=True,
        enable_fault_tolerance=True,
        fault_tolerance_on_error_strategy="continue",
    ):
        tm.init_communicators()
        tm.init_fault_tolerance()
        asyncio.run(check_replies())
        tm.update_active_ranks(io.ActiveRanksOutput(status=[True, False, True, True]))
        assert tm.fault_tolerance_status()[1]["engines"][1]["status"] == "dead"
        tm.update_active_ranks(io.ActiveRanksOutput(status=[True] * 4))
        assert tm.fault_tolerance_status()[1]["engines"][1]["status"] == "healthy"


@pytest.mark.parametrize("removed", [1, 3])
def test_routing_range_changes_only_on_normal_resize(removed):
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.elastic_worker_count = 4
    tm.attn_replica_size = 1
    tm._dispatch_to_scheduler = Mock()
    tm.update_control_communicator_fan_out = Mock()
    tm._set_control_communicator_fan_out = Mock()

    async def send(msg):
        if isinstance(msg, io.ActiveRanksOutput):
            ft.handle_route_update_ack(
                io.RouteUpdateAckOutput(request_id=msg.request_id)
            )
        else:
            for rank in msg.target_ranks:
                ft.handle_command_output(
                    io.FaultToleranceCommandReqOutput(
                        request_id=msg.request_id, command=msg.command, rank=rank
                    )
                )

    tm._async_dispatch_to_scheduler = send
    tm._open_elastic_shrink_gate = Mock()
    tm._clear_staged_scale()
    req = io.GenerateReqInput(text="test", routed_dp_rank=3)

    def resize(direction, size):
        tm.forward_elastic_scale_update(
            io.ElasticScaleUpdateReq(
                success=True,
                effective_ep_size=size,
                direction=direction,
                slot_offset=3,
                slot_count=1,
            )
        )
        return tm.fault_tolerance_status()[1]["total_engines"]

    scale = ScaleDownRequest(
        instruction="scale_down",
        params={"removed_dp_ranks": [removed]},
        request_id="remove",
    )
    live = set(range(4)) - {removed}

    async def recover():
        ft.bind_event_loop(asyncio.get_running_loop())
        ft.state.unhealthy_dp_ranks.update(live)
        assert tm.fault_tolerance_apply(scale)[0] == 202
        await ft._recovery_task

    with get_context().override_server_args(
        tp_size=4, attn_dp_size=4, enable_fault_tolerance=True
    ):
        tm.init_fault_tolerance()
        ft = tm.fault_tolerance
        assert resize("shrink", 3) == 3
        if removed == 3:
            assert tm.fault_tolerance_apply(scale)[0] == 400
        with pytest.raises(ValueError, match="out of range"):
            tm._validate_request_routing(req)
        assert resize("grow", 4) == 4
        tm._validate_request_routing(req)
        asyncio.run(recover())
    assert (
        tm.elastic_worker_count == tm.fault_tolerance_status()[1]["total_engines"] == 4
    )
    tm._set_control_communicator_fan_out.assert_called_once_with(live)
    for rank in live:
        req.routed_dp_rank = rank
        tm._validate_request_routing(req)
    req.routed_dp_rank = removed
    with pytest.raises(HTTPException) as exc:
        tm._validate_request_routing(req)
    assert exc.value.status_code == 503

    def reply(obj):
        for rank in sorted(live):
            tm._handle_update_weights_from_disk_req_output(
                io.UpdateWeightFromDiskReqOutput(success=True, message=str(rank))
            )

    tm._dispatch_to_scheduler = reply
    tm._update_model_path_info = Mock()
    update = io.UpdateWeightFromDiskReqInput(model_path="new")
    ok, message, _ = asyncio.run(
        asyncio.wait_for(tm._wait_for_model_update_from_disk(update), timeout=1)
    )
    assert ok and message == " | ".join(map(str, sorted(live)))
