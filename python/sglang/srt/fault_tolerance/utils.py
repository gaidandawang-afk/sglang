"""Shared fault-tolerance configuration queries."""


def is_fault_tolerance_enabled() -> bool:
    """Return False until exec configuration is published, then its FT flag."""
    from sglang.srt.runtime_context import get_context, get_exec

    if not get_context().is_config_namespace_published("exec"):
        return False
    return get_exec().features.enable_fault_tolerance


def uses_mooncake_ft_recovery() -> bool:
    from sglang.srt.runtime_context import get_exec

    return (
        is_fault_tolerance_enabled()
        and get_exec().features.fault_tolerance_on_error_strategy == "pause"
        and get_exec().moe.moe_a2a_backend == "mooncake"
        and get_exec().moe.elastic_ep_backend == "mooncake"
    )
