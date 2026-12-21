from __future__ import annotations

import logging
import threading
from multiprocessing import Process

import zmq
from sglang.srt.managers.io_struct import FaultToleranceDPExitOutput, sock_send
from sglang.srt.utils.network import get_zmq_socket

logger = logging.getLogger(__name__)

FT_WATCHDOG_POLL_INTERVAL = 3.0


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
        self._children = list(zip(processes, process_dp_ranks))
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._monitor_loop, daemon=True, name="ft-dpc-watchdog"
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=FT_WATCHDOG_POLL_INTERVAL * 2)

    def _monitor_loop(self) -> None:
        pending = list(self._children)
        with get_zmq_socket(
            self._context, zmq.PUSH, self._tokenizer_endpoint, False
        ) as sender:
            while not self._stop_event.wait(FT_WATCHDOG_POLL_INTERVAL):
                for proc, dp_rank in pending[:]:
                    exitcode = proc.exitcode
                    if exitcode is None:
                        continue
                    logger.warning(
                        "Scheduler for DP rank %s exited (pid=%s, exitcode=%s)",
                        dp_rank,
                        proc.pid,
                        exitcode,
                    )
                    sock_send(sender, FaultToleranceDPExitOutput(dp_rank=dp_rank))
                    pending.remove((proc, dp_rank))
