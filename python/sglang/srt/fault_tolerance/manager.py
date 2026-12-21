from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import traceback
import uuid
from typing import Callable, Dict, List, Optional

from sglang.srt.elastic_ep.topology import attn_replica_size
from sglang.srt.fault_tolerance.constants import (
    FT_OPERATION_PAUSE,
    FT_OPERATION_RETRY,
    FT_OPERATION_RETRY_PREPARE,
    FT_OPERATION_SCALE_DOWN,
    FT_OPERATION_SCALE_DOWN_PREPARE,
)
from sglang.srt.fault_tolerance.ft_state import FaultToleranceState
from sglang.srt.fault_tolerance.protocol import FaultToleranceApplyRequest
from sglang.srt.managers.io_struct import (
    ActiveRanksOutput,
    ElasticScaleUpdateReq,
    FaultToleranceCommandReqInput,
    FaultToleranceCommandReqOutput,
    FaultToleranceDPExitOutput,
    FaultToleranceRankFaultOutput,
    RouteUpdateAckOutput,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.common import TypeBasedDispatcher

logger = logging.getLogger(__name__)

FT_REQUEST_ACCEPTED_MESSAGE = (
    "Request accepted; poll /v1/fault_tolerance/status for updates."
)


@dataclasses.dataclass
class PendingFTCommand:
    command: str
    remaining_ranks: set[int]
    future: asyncio.Future
    error: Optional[str] = None
    pause_acks: set[int] = dataclasses.field(default_factory=set)

    def acknowledge(self, rank: int, error: Optional[str]) -> None:
        if self.command == FT_OPERATION_PAUSE and not error:
            self.pause_acks.add(rank)
        self.error = self.error or error
        self.remaining_ranks.discard(rank)
        if not self.remaining_ranks and not self.future.done():
            self.future.set_result(self.error)


class FaultToleranceManager:
    def __init__(
        self, *, send_to_scheduler, on_scale_down_committed: Callable[[], None]
    ):
        self.send_to_scheduler = send_to_scheduler
        self.on_scale_down_committed = on_scale_down_committed
        parallel = get_parallel()
        self.state = FaultToleranceState(
            dp_size=parallel.num_dp_ranks,
            strategy=get_exec().features.fault_tolerance_on_error_strategy,
            max_world_size=parallel.max_world_size,
            attn_replica_size=attn_replica_size(),
        )
        self.event_loop = None
        self.asyncio_tasks: set[asyncio.Task] = set()
        self._pending_commands: Dict[str, PendingFTCommand] = {}
        self._pending_active_rank_updates: Dict[str, asyncio.Future] = {}
        self._route_dp_mask = self.state.expected_dp_mask.copy()
        self._last_ft_request_id: Optional[str] = None
        self._ft_error: Optional[str] = None
        self._pausing = False

    def bind_event_loop(self, loop) -> None:
        if self.event_loop is loop:
            return
        if self.event_loop is not None:
            raise RuntimeError(
                "fault tolerance manager is already bound to an event loop"
            )
        self.event_loop = loop

    @property
    def recovery_in_progress(self) -> bool:
        return any(not task.done() for task in self.asyncio_tasks)

    def is_paused_or_recovering(self) -> bool:
        return self.state.cluster_paused or self.recovery_in_progress

    def init_request_dispatcher(self) -> TypeBasedDispatcher:
        return TypeBasedDispatcher(
            [
                (RouteUpdateAckOutput, self.handle_route_update_ack),
                (FaultToleranceCommandReqOutput, self.handle_command_output),
                (FaultToleranceRankFaultOutput, self.handle_rank_fault),
            ]
        )

    def status(self) -> tuple[int, dict]:
        body = self.state.status_response()
        if self._last_ft_request_id is not None:
            body["last_ft_request_id"] = self._last_ft_request_id
            if self.recovery_in_progress and not self._pausing:
                body["ft_state"] = "recovering"
            elif self._ft_error is not None:
                body["ft_state"] = "failed"
                body["ft_error"] = self._ft_error
        return 200, body

    def observe_elastic_scale(self, update: ElasticScaleUpdateReq) -> None:
        st = self.state
        active = update.direction == "grow"
        end = update.slot_offset + update.slot_count
        for rank in range(update.slot_offset, end):
            if active and st.expected_dp_mask[rank]:
                continue
            st.expected_dp_mask[rank] = active
            st.runtime_active_dp_mask[rank] = active
            self._route_dp_mask[rank] = active
            st.exited_dp_ranks.discard(rank)
            st.clear_fault(rank)
        if active:
            st.dp_size = max(st.dp_size, end)

    def submit(self, request: FaultToleranceApplyRequest) -> tuple[int, dict]:
        if request.instruction == FT_OPERATION_PAUSE and self.state.strategy != "pause":
            return 400, {"message": "pause requires the FT pause strategy."}
        if request.instruction == FT_OPERATION_SCALE_DOWN:
            if self.state.strategy != "pause":
                return 400, {"message": "scale_down requires the FT pause strategy."}
            if any(
                rank >= self.state.dp_size for rank in request.params.removed_dp_ranks
            ):
                return 400, {
                    "message": "'removed_dp_ranks' contains a rank out of range."
                }
        if self.recovery_in_progress:
            self.event_loop.call_soon(
                logger.warning,
                "FT recovery request %s rejected: another recovery %s is in progress",
                request.request_id,
                self._last_ft_request_id,
            )
        elif request.instruction == FT_OPERATION_PAUSE:
            st = self.state
            targets = set(st.expected_dp_ranks()) - st.exited_dp_ranks
            if request.params.target_dp_ranks is not None:
                requested = set(request.params.target_dp_ranks)
                if not requested.issubset(targets):
                    return 400, {
                        "message": "'target_dp_ranks' must contain only live expected DP ranks."
                    }
                targets = requested
            targets -= st.unhealthy_dp_ranks
            if targets:
                st.diagnosing_dp_ranks.update(targets)
                self._pausing = True
                self._create_task(self._apply_pause(sorted(targets)))
        else:
            self._create_task(self._run_submitted_apply(request))
            self._last_ft_request_id = request.request_id
            self._ft_error = None
        return 202, {
            "message": FT_REQUEST_ACCEPTED_MESSAGE,
            "request_id": request.request_id,
        }

    async def _apply_pause(self, targets: List[int]) -> None:
        try:
            await self._send_command_collect(
                command=FT_OPERATION_PAUSE,
                target_ranks=targets,
                timeout_sec=get_exec().features.fault_tolerance_timeout,
            )
        except TimeoutError:
            # Pending ranks remain diagnosing. Do not report a pause that never completed.
            logger.warning(
                "FT pause still pending on %s", self.state.diagnosing_dp_ranks
            )
        finally:
            self._pausing = False

    async def _run_submitted_apply(self, request: FaultToleranceApplyRequest) -> None:
        timeout = get_exec().features.fault_tolerance_timeout

        if not self.state.has_unresolved_expected_dp_fault():
            self._ft_error = (
                f"{request.instruction}_requires_unresolved_expected_dp_fault"
            )
            return

        if request.instruction == FT_OPERATION_RETRY:
            self._ft_error = await self._apply_retry(timeout)
        elif request.instruction == FT_OPERATION_SCALE_DOWN:
            self._ft_error = await self._apply_scale_down(
                request.params.removed_dp_ranks, timeout
            )

    async def _apply_retry(self, timeout: int) -> Optional[str]:
        st = self.state
        if st.exited_dp_ranks.intersection(st.expected_dp_ranks()):
            return "retry_requires_all_expected_processes_alive"
        targets = st.expected_dp_ranks()
        if st.strategy == "pause" and not st.unhealthy_dp_ranks.issuperset(targets):
            return "retry_requires_all_expected_dp_paused"

        return await self._recover(
            FT_OPERATION_RETRY, targets, timeout, st.expected_dp_mask
        )

    async def _recover(
        self, command: str, targets: List[int], timeout: int, dp_mask: List[bool]
    ) -> Optional[str]:
        st = self.state
        request_id = uuid.uuid4().hex
        scale_down = command == FT_OPERATION_SCALE_DOWN
        if st.strategy == "pause":
            prepare = (
                FT_OPERATION_SCALE_DOWN_PREPARE
                if scale_down
                else FT_OPERATION_RETRY_PREPARE
            )
            try:
                error = await self._send_command_collect(
                    command=prepare,
                    target_ranks=targets,
                    timeout_sec=timeout,
                    request_id=request_id,
                    active_global_rank_mask=(
                        st.expand_dp_mask_to_global_rank_mask(dp_mask)
                        if scale_down
                        else None
                    ),
                )
            except TimeoutError:
                return f"{prepare}_timeout"
            if error:
                return error
        await self._send_command_collect(
            command=command,
            target_ranks=targets,
            timeout_sec=timeout,
            request_id=request_id,
        )
        for rank in targets:
            st.clear_fault(rank)
        await self._publish_route_dp_mask(dp_mask, timeout)
        return None

    async def _apply_scale_down(self, ranks: List[int], timeout: int) -> Optional[str]:
        st = self.state
        requested = set(ranks)
        if not requested:
            return "scale_down_requires_ranks"
        if any(not st.expected_dp_mask[rank] for rank in requested):
            return "scale_down_requires_expected_ranks"

        # DP ranks that remain active after the scale-down.
        candidate_dp_mask = [
            expected and rank not in requested
            for rank, expected in enumerate(st.expected_dp_mask)
        ]
        target_ranks = [rank for rank, active in enumerate(candidate_dp_mask) if active]
        if not target_ranks:
            return "cannot_scale_down_all_expected_ranks"
        if st.exited_dp_ranks.intersection(target_ranks):
            return "scale_down_requires_remaining_processes_alive"
        if not st.unhealthy_dp_ranks.issuperset(target_ranks):
            return "scale_down_requires_remaining_dp_paused"

        # The caller stops the removed DP's old processes before applying.
        error = await self._recover(
            FT_OPERATION_SCALE_DOWN, target_ranks, timeout, candidate_dp_mask
        )
        if error:
            return error
        for rank in requested:
            st.expected_dp_mask[rank] = False
            st.clear_fault(rank)
        self.on_scale_down_committed()
        return None

    def routed_dp_ranks(self, slot_count: int) -> frozenset[int]:
        return frozenset(
            rank
            for rank, active in enumerate(self._route_dp_mask[:slot_count])
            if active
        )

    def admission_error(self, routed_dp_rank: Optional[int]) -> Optional[str]:
        if routed_dp_rank is not None and not self._route_dp_mask[routed_dp_rank]:
            return f"routed_dp_rank={routed_dp_rank} is not active"
        if self.is_paused_or_recovering() or not any(self._route_dp_mask):
            return "fault_tolerance_paused"
        return None

    def _route_dp_update(
        self, route_dp_mask: List[bool]
    ) -> Optional[ActiveRanksOutput]:
        # Cache a changed route mask and return the update for TokenizerManager.
        if route_dp_mask == self._route_dp_mask:
            return None
        self._route_dp_mask = list(route_dp_mask)
        return ActiveRanksOutput(status=route_dp_mask)

    def _update_route_after_observation(self) -> Optional[ActiveRanksOutput]:
        st = self.state
        return self._route_dp_update(
            [
                expected
                and dp_rank not in st.exited_dp_ranks
                and (st.strategy != "continue" or st.runtime_active_dp_mask[dp_rank])
                for dp_rank, expected in enumerate(st.expected_dp_mask)
            ]
        )

    def observe_active_ranks(
        self, ranks: ActiveRanksOutput
    ) -> Optional[ActiveRanksOutput]:
        st = self.state
        st.runtime_active_dp_mask = list(ranks.status)
        # Native rejoin can restore an original slot after FT scale-down commits.
        for dp_rank, active in enumerate(ranks.status[: st.dp_size]):
            if active and not st.expected_dp_mask[dp_rank]:
                st.exited_dp_ranks.discard(dp_rank)
                st.expected_dp_mask[dp_rank] = True
        return self._update_route_after_observation()

    def observe_dp_exit(
        self, event: FaultToleranceDPExitOutput
    ) -> Optional[ActiveRanksOutput]:
        self.state.exited_dp_ranks.add(event.dp_rank)
        return self._update_route_after_observation()

    def observe_dp_recovery(self, dp_ranks: List[int]) -> Optional[ActiveRanksOutput]:
        # An ordinary active mask can predate the exit. Only a completed native
        # rejoin clears it, and routing still requires the whole DP to be active.
        self.state.exited_dp_ranks.difference_update(dp_ranks)
        return self._update_route_after_observation()

    def handle_command_output(self, output: FaultToleranceCommandReqOutput) -> None:
        pending = self._pending_commands.get(output.request_id)
        if (
            pending is None
            or pending.command != output.command
            or output.rank not in pending.remaining_ranks
        ):
            return
        pending.acknowledge(output.rank, output.error)

    def handle_route_update_ack(self, output: RouteUpdateAckOutput) -> None:
        future = self._pending_active_rank_updates.get(output.request_id)
        if future is None or future.done():
            return
        future.set_result(None)

    def handle_rank_fault(self, event: FaultToleranceRankFaultOutput) -> None:
        if event.diagnosing:
            if self.state.expected_dp_mask[event.rank]:
                self.state.diagnosing_dp_ranks.add(event.rank)
            return
        self.state.observe_rank_fault(event.rank, event.message, event.mask)
        logger.warning(
            "FT observed scheduler exception on rank %s: %s", event.rank, event.message
        )

    def _create_task(self, coro):
        if self.event_loop is None:
            coro.close()
            raise RuntimeError("fault tolerance manager has no bound event loop")
        task = self.event_loop.create_task(self._fatal_task_wrapper(coro))
        self.asyncio_tasks.add(task)
        task.add_done_callback(self.asyncio_tasks.discard)
        return task

    async def _fatal_task_wrapper(self, coro):
        try:
            await coro
        except Exception:
            self._failstop(
                f"FaultToleranceManager hit an exception: {traceback.format_exc()}"
            )

    async def _publish_route_dp_mask(
        self, route_dp_mask: List[bool], timeout_sec: int
    ) -> None:
        request_id = uuid.uuid4().hex
        future = self.event_loop.create_future()
        self._pending_active_rank_updates[request_id] = future
        try:
            await self.send_to_scheduler(
                ActiveRanksOutput(status=list(route_dp_mask), request_id=request_id)
            )
            await asyncio.wait_for(future, timeout=timeout_sec)
            self._route_dp_mask = list(route_dp_mask)
        finally:
            self._pending_active_rank_updates.pop(request_id, None)

    async def _send_command_collect(
        self,
        *,
        command: str,
        target_ranks: List[int],
        timeout_sec: int,
        active_global_rank_mask: Optional[List[bool]] = None,
        request_id: Optional[str] = None,
    ) -> Optional[str]:
        targets = set(target_ranks)
        if not targets:
            return
        request_id = request_id or uuid.uuid4().hex
        pending = PendingFTCommand(
            command=command,
            remaining_ranks=targets,
            future=self.event_loop.create_future(),
        )
        self._pending_commands[request_id] = pending
        req = FaultToleranceCommandReqInput(
            request_id=request_id,
            command=command,
            target_ranks=sorted(targets),
            # This command is consumed by per-scheduler Elastic EP control, so
            # its active_mask remains a physical scheduler/global-rank mask.
            active_mask=active_global_rank_mask,
        )
        try:
            await self.send_to_scheduler(req)
            return await asyncio.wait_for(pending.future, timeout=timeout_sec)
        finally:
            self._pending_commands.pop(request_id, None)
            # Publish successful pauses together as the wait ends, including on timeout.
            for rank in pending.pause_acks:
                if rank in self.state.diagnosing_dp_ranks:
                    self.state.observe_rank_fault(rank, "FaultTolerancePause")

    @staticmethod
    def _failstop(message: str) -> None:
        logger.error(message)
        kill_process_tree(os.getpid(), include_parent=True)
        raise RuntimeError(message)
