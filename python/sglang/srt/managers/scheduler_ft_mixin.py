from __future__ import annotations

import logging
import time
from http import HTTPStatus
from typing import TYPE_CHECKING, Callable, Optional

from sglang.srt.elastic_ep.elastic_ep import (
    ElasticEPStateManager,
    maybe_rebalance_after_rank_fault,
)
from sglang.srt.elastic_ep.topology import (
    attn_replica_size,
    physical_ep_rank_to_dp_rank,
)
from sglang.srt.fault_tolerance.constants import (
    FT_OPERATION_PAUSE,
    FT_OPERATION_RETRY,
    FT_OPERATION_RETRY_PREPARE,
    FT_OPERATION_SCALE_DOWN,
    FT_OPERATION_SCALE_DOWN_PREPARE,
)
from sglang.srt.fault_tolerance.pause import FaultTolerancePause, PauseVote
from sglang.srt.fault_tolerance.utils import (
    is_fault_tolerance_enabled,
    uses_mooncake_ft_recovery,
)
from sglang.srt.managers.io_struct import (
    AbortReq,
    ElasticScaleUpdateReq,
    FaultToleranceCommandReqInput,
    FaultToleranceCommandReqOutput,
    FaultToleranceRankFaultOutput,
)
from sglang.srt.managers.schedule_batch import FINISH_ABORT, ScheduleBatch
from sglang.srt.mem_cache.kv.alloc.forward_steps import ForwardLaunch, forward_steps_of
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import notify_node_main_process_failure

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)


def _ft_dp_rank() -> int:
    return physical_ep_rank_to_dp_rank(
        get_parallel().launch_world_rank, attn_replica_size()
    )


class SchedulerFaultToleranceMixin:
    def init_fault_tolerance(self: Scheduler) -> None:
        self._ft_pause_deadline: Optional[float] = None
        self._ft_pending_pause = None
        self._ft_pause_vote = None
        if (
            is_fault_tolerance_enabled()
            and get_exec().features.fault_tolerance_on_error_strategy == "pause"
        ):
            self._ft_pause_vote = PauseVote()

    def _run_event_loop_fault_tolerance(
        self: Scheduler, dispatch: Callable[[Scheduler], None]
    ) -> None:
        while True:
            try:
                dispatch(self)
                return
            except Exception as exc:
                send = self.ipc_channels.send_to_tokenizer.send_output
                rank = _ft_dp_rank()
                if get_exec().features.fault_tolerance_on_error_strategy == "continue":
                    self._ft_abort_requests()
                    self._ft_discard_steps()
                    send(FaultToleranceRankFaultOutput(rank=rank, message=str(exc)))
                    continue

                active_pause = isinstance(exc, FaultTolerancePause)
                if not active_pause:
                    send(FaultToleranceRankFaultOutput(rank=rank, diagnosing=True))
                self._ft_pause(active_pause)
                if not active_pause:
                    mask = None
                    if uses_mooncake_ft_recovery():
                        state = ElasticEPStateManager.instance()
                        active = state.active_ranks[: state.effective_ep_size]
                        mask = (~active.bool()).int().tolist()
                    send(
                        FaultToleranceRankFaultOutput(
                            rank=rank, message=str(exc), mask=mask
                        )
                    )
                if self._ft_pending_pause is not None:
                    ack, req = self._ft_pending_pause
                    self._ft_pending_pause = None
                    self._ft_pause_vote.requested = False
                    if ack is not None:
                        self.send_control_output(ack, req)

    def _ft_pause(self: Scheduler, active: bool) -> None:
        if active:
            self.device_module.synchronize()
        self._ft_abort_requests()
        if active:
            self._ft_discard_steps()
        self.pause_state.pause()
        self._ft_pause_deadline = (
            time.monotonic() + get_exec().features.fault_tolerance_pause_timeout
        )

    def _ft_abort_requests(self: Scheduler) -> None:
        # Each live request has one owner, even when several steps reference it.
        # Snapshot before release mutates the lists and before intake resumes.
        requests = [
            req
            for queue in self.request_lists().values()
            for req in queue
            if not req.finished()
        ]

        # The failed forward may not have returned a result or installed its
        # usual write-after-read barrier.
        if self.schedule_stream is not self.forward_stream:
            self.schedule_stream.wait_stream(self.forward_stream)
        self.grammar_manager.grammar_queue.abort(AbortReq(abort_all=True))
        for req in requests:
            reason = FINISH_ABORT(
                message="Request discarded during fault tolerance recovery.",
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                err_type="SchedulerFault",
            )
            self.request_retirer.abort(
                req, reason=reason, finished_reason=reason.to_json()
            )

        self.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
        self._pending_chunked_abort_req = None
        self._pending_chunked_abort_reason = None
        logger.warning("FT aborted %d unfinished request(s)", len(requests))

    def _ft_discard_steps(self: Scheduler) -> None:
        # A paused engine reports the fault before waiting for any old GPU work.
        # Retire the steps in launch order without committing their tokens.
        while self.inflight_steps:
            step = self.inflight_steps.popleft()
            if step.result.copy_done is not None:
                step.result.copy_done.synchronize()
            self._on_step_processed(step.batch, step.result)

        # run_batch can record the current forward before its result is queued.
        # After retiring the older steps, only that forward can remain.
        steps = forward_steps_of(self.token_to_kv_pool_allocator)
        if steps is not None and (pending := steps.pending_key()) is not None:
            seq, event = pending
            if event is not None:
                event.synchronize()
            steps.forward_processed(ForwardLaunch(seq))

        # A launch that raised before returning has no queued result.
        if self.cur_batch_for_debug is not None:
            for req in self.cur_batch_for_debug.launched_reqs or ():
                req.inflight_steps = 0
        self.cur_batch_for_debug = None
        self.last_batch = None

    def handle_fault_tolerance_command(
        self: Scheduler, recv_req: FaultToleranceCommandReqInput
    ) -> Optional[FaultToleranceCommandReqOutput]:
        rank = _ft_dp_rank()
        if rank not in recv_req.target_ranks:
            return None

        parallel = get_parallel()
        is_leader = parallel.attn_tp_rank == 0 and parallel.attn_cp_rank == 0
        ack = (
            FaultToleranceCommandReqOutput(
                request_id=recv_req.request_id, command=recv_req.command, rank=rank
            )
            if is_leader
            else None
        )
        if recv_req.command == FT_OPERATION_PAUSE:
            if self._ft_pause_deadline is not None:
                return ack
            if self.require_mlp_sync and not self.pause_state.paused:
                self._ft_pending_pause = (ack, recv_req)
                self._ft_pause_vote.requested = True
                return None
            self._ft_pause(active=True)
            return ack

        model_runner = self.tp_worker.model_runner
        if recv_req.command in (
            FT_OPERATION_RETRY_PREPARE,
            FT_OPERATION_SCALE_DOWN_PREPARE,
        ):
            if not self.pause_state.paused:
                if ack is not None:
                    ack.error = f"{recv_req.command}_requires_paused"
                return ack
            if recv_req.command == FT_OPERATION_SCALE_DOWN_PREPARE:
                assert recv_req.active_mask is not None
            try:
                if recv_req.command == FT_OPERATION_RETRY_PREPARE:
                    self._ft_discard_steps()
                model_runner.update_fault_tolerance_active_ranks(
                    recv_req.active_mask, recv_req.request_id
                )
            except (RuntimeError, TimeoutError) as exc:
                logger.exception("FT %s failed", recv_req.command)
                if ack is not None:
                    ack.error = f"{recv_req.command}_failed: {exc}"
            return ack

        if recv_req.command == FT_OPERATION_RETRY:
            if get_exec().features.fault_tolerance_on_error_strategy == "continue":
                model_runner.update_fault_tolerance_active_ranks(
                    None, recv_req.request_id
                )
            new_ep_size = None
        elif recv_req.command == FT_OPERATION_SCALE_DOWN:
            if not self.pause_state.paused:
                return None
            maybe_rebalance_after_rank_fault(eplb_manager=model_runner.eplb_manager)
            new_ep_size = model_runner.shrink_elastic_ep_after_rank_loss()
            if self._ft_pause_deadline is not None:
                self._ft_discard_steps()
        else:
            logger.warning("FT unknown command: %s", recv_req.command)
            return None

        if new_ep_size is not None:
            model_runner.maybe_recapture_elastic_graphs()
        self.pause_state.resume()
        self._ft_pause_deadline = None

        if is_leader and new_ep_size is not None and rank == min(recv_req.target_ranks):
            self.ipc_channels.send_to_tokenizer.send_output(
                ElasticScaleUpdateReq(
                    success=True, effective_ep_size=new_ep_size, direction="shrink"
                )
            )
        return ack

    def _check_ft_pause_deadline(self: Scheduler) -> None:
        if not is_fault_tolerance_enabled():
            return
        deadline = self._ft_pause_deadline
        if deadline is None or time.monotonic() < deadline:
            return
        self._ft_pause_deadline = None
        logger.error(
            "Fault tolerance pause unattended: timeout_sec=%s dp_rank=%s",
            get_exec().features.fault_tolerance_pause_timeout,
            get_parallel().dp_rank,
        )
        notify_node_main_process_failure()
