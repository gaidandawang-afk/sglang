"""Fault-tolerance configuration and EP fault detection."""


def is_fault_tolerance_enabled() -> bool:
    """Return False until exec configuration is published, then its FT flag."""
    from sglang.srt.runtime_context import get_context, get_exec

    if not get_context().is_config_namespace_published("exec"):
        return False
    return get_exec().features.enable_fault_tolerance


def poll_ft_rank_faults(state, buffer_cls) -> None:
    """Fold transport faults into the existing post-forward mask check on device."""
    from sglang.srt.utils.device import is_device_stream_capturing

    ep = buffer_cls._state()
    if ep.buffer is None or is_device_stream_capturing(state.active_ranks.device):
        return
    if ep.mask_buffer is None:
        ep.mask_buffer = state.active_ranks.new_empty(ep.buffer.group_size)
    ep.buffer.query_mask_buffer(ep.mask_buffer)
    # Never reactivate a slot removed by a previous FT scale-down.
    n = state.effective_ep_size
    state.active_ranks[:n].masked_fill_(ep.mask_buffer[:n].bool(), 0)
