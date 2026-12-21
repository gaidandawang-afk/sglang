import pytest
from sglang.srt.fault_tolerance.pause import FaultTolerancePause, PauseVote


def test_remote_pause_vote_interrupts_once():
    vote = PauseVote()
    with pytest.raises(FaultTolerancePause):
        vote.check(True)
    vote.check(False)
