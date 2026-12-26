import pytest
from sglang.srt.fault_tolerance.protocol import parse_apply_request


def test_pause_targets():
    req = parse_apply_request(
        b'{"instruction":"pause","request_id":"p","params":{"target_dp_ranks":[0,2]}}'
    )
    assert req.params.target_dp_ranks == [0, 2]
    with pytest.raises(ValueError, match="non-empty string"):
        parse_apply_request(b'{"instruction":"retry"}')
