import asyncio
from unittest.mock import Mock

from sglang.srt.fault_tolerance.manager import FaultToleranceManager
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
        fault_tolerance_on_error_strategy="continue",
    ):
        tm.init_communicators()
        tm.fault_tolerance = FaultToleranceManager(
            send_to_scheduler=tm._dispatch_to_scheduler, on_scale_down_committed=Mock()
        )
        asyncio.run(check_replies())
