# SPDX-License-Identifier: Apache-2.0
"""KV cache placement for the optional paged second pass of the GLM loop."""

from dataclasses import fields, replace

from vllm.config import ModelConfig, VllmConfig
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, KVCacheSpec, UniformTypeKVCacheSpecs

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSlidingWindowMLASpec

WINDOW_ARCH = "Glm54LoopWindowForCausalLM"
WINDOW_SUFFIX = ".loop_window"
PROFILE_WINDOW = 128


def uses_loop_window_pages(model_config: ModelConfig) -> bool:
    return WINDOW_ARCH in (getattr(model_config, "architectures", None) or ())


def loop_window_spec(main: KVCacheSpec, bounded_replay: bool) -> AscendSlidingWindowMLASpec:
    if not isinstance(main, AscendMLAAttentionSpec):
        raise TypeError("GLM loop windows require the Ascend SFA main cache spec.")
    # The global owner has already selected ModelSlim's physical row format.
    # Only the lifetime and prefix-cache policy change for its window.
    common = {
        field.name: getattr(main, field.name)
        for field in fields(AscendSlidingWindowMLASpec)
        if field.init and hasattr(main, field.name)
    }
    common.update(sliding_window=PROFILE_WINDOW, bounded_replay=bounded_replay)
    window = AscendSlidingWindowMLASpec(**common)
    if window.page_size_bytes != main.page_size_bytes:
        raise ValueError("GLM loop window and main KV must have identical physical pages.")
    return window


def loop_window_groups(config: VllmConfig, specs: dict[str, KVCacheSpec]) -> list[KVCacheGroupSpec]:
    if config.scheduler_config.disable_hybrid_kv_cache_manager:
        raise ValueError("GLM loop window paging requires the hybrid KV cache manager.")
    windows = {name: spec for name, spec in specs.items() if name.endswith(WINDOW_SUFFIX)}
    history = {name: spec for name, spec in specs.items() if name not in windows}
    full = UniformTypeKVCacheSpecs.from_specs(history)
    local = UniformTypeKVCacheSpecs.from_specs(windows) if windows else None
    if full is None or local is None:
        raise ValueError("Expected GLM full-history SFA and loop window owners.")
    for name, window in windows.items():
        source = history[name.removesuffix(WINDOW_SUFFIX)]
        if not isinstance(window, AscendSlidingWindowMLASpec) or window != loop_window_spec(
            source, window.bounded_replay
        ):
            raise ValueError(f"Incompatible GLM loop window page for {name}.")
    return [
        KVCacheGroupSpec(list(history), full),
        KVCacheGroupSpec(list(windows), local),
    ]


def place_loop_windows(full_config: KVCacheConfig, groups: list[KVCacheGroupSpec]) -> KVCacheConfig:
    # Both managers draw disjoint live block IDs from the same pool. A window
    # can use its first-pass layer's physical slab with its own block table.
    # Indexer K and scales retain their original first-pass-only placements.
    placements = {
        name: (tensor, tensor.offset + idx * tensor.layer_stride)
        for tensor in full_config.kv_cache_tensors
        for idx, name in enumerate(tensor.layers)
    }
    tensors = list(full_config.kv_cache_tensors)
    for name in groups[1].layer_names:
        tensor, offset = placements[name.removesuffix(WINDOW_SUFFIX)]
        tensors.append(replace(tensor, layers=[name], offset=offset))
    return replace(full_config, kv_cache_tensors=tensors, kv_cache_groups=groups)


def full_history_allocation(config: KVCacheConfig) -> tuple[KVCacheConfig, dict[str, str]]:
    """Allocate each shared slab once with its original GLM SFA component views."""
    windows = config.kv_cache_groups[1].layer_names
    aliases = {name: name.removesuffix(WINDOW_SUFFIX) for name in windows}
    tensors = [tensor for tensor in config.kv_cache_tensors if tensor.layers[0] not in aliases]
    return replace(config, kv_cache_tensors=tensors, kv_cache_groups=config.kv_cache_groups[:1]), aliases
