# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.models import glm54_loop
from vllm_ascend.models.glm54_loop import _ReplaySFA, _window_indices
from vllm_ascend.models.glm54_loop_cache import (
    PROFILE_WINDOW,
    WINDOW_SUFFIX,
    full_history_allocation,
    loop_window_groups,
    loop_window_spec,
    place_loop_windows,
)
from vllm_ascend.models.glm54_loop_state import Glm54LoopWindowState
from vllm_ascend.worker.v2.model_states.default import AscendModelState


@pytest.mark.parametrize("replay", [False, True])
def test_window_placement_preserves_packed_rows_and_indexer_ownership(replay):
    config = SimpleNamespace(scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False))
    main = AscendMLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=656, dtype=torch.float8_e4m3fn, cache_sparse_sfa_c8=True
    )
    indexer = AscendSFAIndexerCacheSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.int8, scale_dim=1, scale_dtype=torch.float32
    )
    owners = ["layers.25.attn", "layers.26.attn", "layers.27.attn"]
    specs = dict.fromkeys(owners, main)
    specs["layers.26.indexer.k_cache"] = indexer
    windows = [name + WINDOW_SUFFIX for name in owners[1:]]
    specs.update(dict.fromkeys(windows, loop_window_spec(main, replay)))
    full, local = loop_window_groups(config, specs)
    assert full.kv_cache_spec.prefix_cacheable and full.kv_cache_spec.prefix_replay_tokens == 0
    assert local.layer_names == windows
    assert local.kv_cache_spec.prefix_replay_tokens == (PROFILE_WINDOW if replay else 0)
    assert local.kv_cache_spec.prefix_cacheable == (not replay)
    for spec in local.kv_cache_spec.kv_cache_specs.values():
        assert spec.page_size_bytes == main.page_size_bytes
        assert spec.dtype == main.dtype

    blocks = 5
    stride = blocks * main.page_size_bytes
    size = len(owners) * stride + blocks * indexer.page_size_bytes
    main_tensor = KVCacheTensor(
        size=size, layers=owners, offset=0, layer_stride=stride, block_stride=main.page_size_bytes
    )
    index_tensor = KVCacheTensor(
        size=size,
        layers=["layers.26.indexer.k_cache"],
        offset=len(owners) * stride,
        layer_stride=blocks * indexer.page_size_bytes,
        block_stride=indexer.page_size_bytes,
    )
    original = KVCacheConfig(num_blocks=blocks, kv_cache_tensors=[main_tensor, index_tensor], kv_cache_groups=[full])
    plan = place_loop_windows(original, [full, local])
    assert [tensor.offset for tensor in plan.kv_cache_tensors[2:]] == [stride, 2 * stride]
    assert {tensor.size for tensor in plan.kv_cache_tensors} == {size}
    allocation, aliases = full_history_allocation(plan)
    assert allocation.kv_cache_tensors == original.kv_cache_tensors
    assert aliases == dict(zip(windows, owners[1:], strict=True))
    assert plan.kv_cache_groups == [full, local]


def test_mixed_chunked_replay_preserves_shared_slots_and_resets_on_readmission(monkeypatch):
    local_name = "layers.26.attn.loop_window"
    state = object.__new__(Glm54LoopWindowState)
    state.model = SimpleNamespace(replay_caches=[SimpleNamespace(layer_name=local_name)])
    state.device = torch.device("cpu")
    state._loop_replay_starts = np.zeros(2, dtype=np.int32)
    window_spec = SimpleNamespace(prefix_replay_tokens=128)
    config = SimpleNamespace(kv_cache_groups=[None, SimpleNamespace(kv_cache_spec=window_spec)])
    monkeypatch.setattr(AscendModelState, "add_request", lambda *args: None)
    monkeypatch.setattr(AscendModelState, "prepare_attn", lambda *args, **kwargs: {local_name: SimpleNamespace()})

    def step(order, positions_by_request):
        positions = torch.tensor([p for row in positions_by_request for p in row])
        offsets = np.cumsum([0, *(len(row) for row in positions_by_request)])
        batch = SimpleNamespace(
            num_reqs=len(order),
            num_tokens=len(positions),
            idx_mapping_np=np.array(order),
            num_computed_tokens_np=np.array([row[0] for row in positions_by_request]),
            query_start_loc=torch.tensor(offsets),
            positions=positions,
            is_dummy=False,
        )
        slots = torch.stack((positions + 1000, positions + 2000))
        meta = state.prepare_attn(batch, None, (), slots, (), config)
        assert torch.equal(slots[1], positions + 2000)
        floor = meta[local_name].loop_replay_floor
        indices = _window_indices(positions, torch.arange(PROFILE_WINDOW), floor)
        return slots[0].tolist(), indices.squeeze(1), floor

    state.add_request(0, SimpleNamespace(replay_start=3968))
    state.add_request(1, SimpleNamespace(replay_start=0))
    slots, indices, _ = step([1, 0], [[300], [3968, 3969]])
    assert slots == [1300, -1, -1]
    assert indices[0, 0] == 173
    assert indices[1, :3].tolist() == [3968, -1, -1]
    assert indices[2, :3].tolist() == [3968, 3969, -1]

    slots, indices, _ = step([0, 1], [[4095, 4096], [301]])
    assert slots == [-1, 5096, 1301]
    assert indices[0].tolist() == list(range(3968, 4096))
    assert indices[1].tolist() == list(range(3969, 4097))
    assert step([0], [[4097]])[2] is None

    state.add_request(0, SimpleNamespace(replay_start=0))
    slots, _, floor = step([0], [[3968]])
    assert slots == [4968] and floor is None


def test_two_branches_use_their_own_pages_and_local_floor(monkeypatch):
    # One scalar per physical page. Global positions 0 and 4 map to pages 2
    # and 3; only local position 4 (page 1) is live at the replay boundary.
    # Page zero is poisoned to expose an accidentally visible retired slot.
    slab = torch.tensor([99.0, 1.0, 2.0, 3.0])
    history = SimpleNamespace(block_table=torch.tensor([2, 0, 0, 0, 3]))
    local = SimpleNamespace(block_table=torch.tensor([0, 0, 0, 0, 1]))
    floor = torch.tensor([4])
    impl = SimpleNamespace(
        global_layer=SimpleNamespace(layer_name="global", kv_cache=slab),
        window_indices=_window_indices(floor, torch.arange(4), floor),
    )
    monkeypatch.setattr(glm54_loop, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"global": history}))

    def attend(impl, q, pe, cache, indices, meta, q_lens, k_lens, *, return_lse):
        assert return_lse
        valid = indices[indices >= 0].long()
        values = cache[meta.block_table[valid]]
        scores = q * values
        maximum = scores.max()
        weights = (scores - maximum).exp()
        return tuple(x.reshape(1, 1, 1) for x in ((weights * values).sum() / weights.sum(), maximum, weights.sum()))

    monkeypatch.setattr(glm54_loop.DeviceOperator, "execute_sparse_flash_attention_process", staticmethod(attend))
    result = _ReplaySFA._execute_sparse_flash_attention_process(
        impl, torch.ones(1), None, slab, torch.tensor([[[0, 4]]]), local, torch.tensor([1]), torch.tensor([5])
    )
    reference = torch.tensor([2.0, 3.0, 1.0])
    torch.testing.assert_close(result.flatten(), (reference.softmax(0) * reference).sum().reshape(1))
