from unittest.mock import Mock

from sglang.srt.fault_tolerance.manager import FaultToleranceManager
from sglang.srt.managers import io_struct as io
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.runtime_context import get_context


def test_continue_requires_confirmed_rejoin():
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.elastic_worker_count = 2
    tm._dispatch_to_scheduler = Mock()
    tm.update_control_communicator_fan_out = Mock()
    with get_context().override_server_args(
        tp_size=2, attn_dp_size=2, fault_tolerance_on_error_strategy="continue"
    ):
        tm.fault_tolerance = FaultToleranceManager(
            send_to_scheduler=tm._dispatch_to_scheduler, on_scale_down_committed=Mock()
        )
    tm.update_ft_dp_exit(io.FaultToleranceDPExitOutput(dp_rank=1))
    tm.update_active_ranks(io.ActiveRanksOutput(status=[True, True]))
    assert tm.fault_tolerance.admission_error(1)
    tm.update_ft_dp_recovered(io.FaultToleranceDPRecoveredOutput(dp_ranks=[1]))
    assert tm.fault_tolerance.admission_error(1) is None
    assert tm._dispatch_to_scheduler.call_args.args[0].status == [True, True]
