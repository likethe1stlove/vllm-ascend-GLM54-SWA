# SPDX-License-Identifier: Apache-2.0
"""Prefix replay for the colocated, eager GLM loop profile."""

import numpy as np
import torch
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.worker.v2.model_states.default import AscendModelState


def _protect_replay_slots(full_slots, positions, query_start_loc, starts, window):
    # Use this step's packed row order for both the shared main/indexer writes
    # and the local SFA lower bounds. A replay can span scheduler chunks.
    lengths = query_start_loc[1:] - query_start_loc[:-1]
    floors = torch.repeat_interleave(starts, lengths.long(), output_size=positions.numel())
    replayed = (floors > 0) & (positions >= floors) & (positions < floors + window)
    full_slots.masked_fill_(replayed, PAD_SLOT_ID)
    return floors


class Glm54LoopWindowState(AscendModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._loop_replay_starts = np.zeros(self.max_num_reqs, dtype=np.int32)

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        # V2 readmission and reuse of a request slot both arrive here.
        self._loop_replay_starts[req_index] = new_req_data.replay_start

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        groups = kv_cache_config.kv_cache_groups
        # Memory profiling may run dummy batches before cache groups exist.
        window = groups[1].kv_cache_spec.prefix_replay_tokens if groups and not input_batch.is_dummy else 0
        floors = None
        if window:
            n = input_batch.num_reqs
            starts = self._loop_replay_starts[input_batch.idx_mapping_np[:n]]
            # Skip all device work once every request has crossed its replay
            # interval. Ordinary decode and cold prefill take this path.
            if np.any((starts > 0) & (input_batch.num_computed_tokens_np[:n] < starts + window)):
                t = input_batch.num_tokens
                floors = _protect_replay_slots(
                    slot_mappings[0, :t],
                    input_batch.positions[:t],
                    input_batch.query_start_loc[: n + 1],
                    torch.from_numpy(starts).to(self.device, non_blocking=True),
                    window,
                )
        metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )
        # The model builds one index tensor for all 28 local layers. Their
        # query rows share the same batch order irrespective of cache pages.
        if metadata:
            metadata[self.model.replay_caches[0].layer_name].loop_replay_floor = floors
        return metadata
