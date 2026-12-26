from sglang.srt.fault_tolerance import constants as ft


def test_ft_command_names_match_wire_protocol():
    assert ft.FT_OPERATION_PAUSE == "pause"
    assert ft.FT_OPERATION_RETRY_PREPARE == "retry_prepare"
    assert ft.FT_OPERATION_RETRY == "retry"
    assert ft.FT_OPERATION_SCALE_DOWN_PREPARE == "scale_down_prepare"
    assert ft.FT_OPERATION_SCALE_DOWN == "scale_down"
