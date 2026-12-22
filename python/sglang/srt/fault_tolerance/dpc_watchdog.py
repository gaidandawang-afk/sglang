from __future__ import annotations

import logging
import threading
from multiprocessing import Process
from multiprocessing.connection import wait

import zmq
from sglang.srt.managers.io_struct import FaultToleranceDPExitOutput, sock_send
from sglang.srt.utils.network import get_zmq_socket

logger = logging.getLogger(__name__)


class DPCFaultToleranceWatchdog:
    """Report local scheduler exits by DP rank."""

    def __init__(
        self,
        *,
        context: zmq.Context,
        tokenizer_endpoint: str,
        processes: list[Process],
        process_dp_ranks: list[int],
    ) -> None:
        self._context = context
        self._tokenizer_endpoint = tokenizer_endpoint
        self._pending = {
            proc.sentinel: (proc, dp_rank)
            for proc, dp_rank in zip(processes, process_dp_ranks)
        }
        self._thread = threading.Thread(
            target=self._monitor_loop, daemon=True, name="ft-dpc-watchdog"
        )

    def start(self) -> None:
        self._thread.start()

    def _monitor_loop(self) -> None:
        with get_zmq_socket(
            self._context, zmq.PUSH, self._tokenizer_endpoint, False
        ) as sender:
            while self._pending:
                for sentinel in wait(self._pending):
                    proc, dp_rank = self._pending.pop(sentinel)
                    logger.warning(
                        "Scheduler for DP rank %s exited (pid=%s, exitcode=%s)",
                        dp_rank,
                        proc.pid,
                        proc.exitcode,
                    )
                    sock_send(sender, FaultToleranceDPExitOutput(dp_rank=dp_rank))
