from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.managers import scheduler_ft_mixin as ft
from sglang.srt.managers.scheduler_components.dp_attn import DPExtensionWord


def test_pause_vote_tracks_scheduler():
    scheduler = SimpleNamespace(_ft_pause_vote=None)
    callbacks = ft.SchedulerFaultToleranceMixin._ft_pause_vote_callbacks
    assert callbacks(scheduler) == {}
    scheduler._ft_pause_vote = False
    hooks = callbacks(scheduler)
    word = DPExtensionWord(hooks["get_extension_word"](None))
    hooks["on_extension_word"](word)
    word.words = torch.tensor([[0, 0], [0, 1]])
    with pytest.raises(ft.FaultTolerancePause):
        hooks["on_extension_word"](word)
    scheduler._ft_pause_vote = True
    with pytest.raises(ft.FaultTolerancePause):
        hooks["on_extension_word"](DPExtensionWord(hooks["get_extension_word"](None)))
