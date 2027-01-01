# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Data-space rollout (sea-ice work, xp_11).

Default WeatherGenerator rollout, in the latent space:
    z_0 = Enc(x_0, f_0),  z_k = FE(z_{k-1}),  x_k = Dec(z_k).
Data-space rollout, for the streams in `data_rollout.streams`:
    x_k = Dec(FE(Enc(x_{k-1}, f_{k-1}))),  x_0 = the true initial state,
i.e. every forecast step starts again from an encoded state, as the model does at the first step
(GenSIM-like: train on one step, roll out by feeding the predictions back).

How: the source tokens of a stream are rows [stream_id, time enc, local coords, geoinfo, values]
of the points of each token (tokenizer_utils.tokenize_apply_mask_source). For every step k > first
output step the sampler builds the input of that step at the window of step k-1: the other input
streams as usual (true data, e.g. the ERA5 forcing), and the data-rollout streams with their
values set to zero (no truth can leak) plus, per token row, the index of the same point in the
step-(k-1) prediction (`perm`, -1 for padding). The model writes its own step-(k-1) prediction
into the value columns before encoding (write_predictions).

Off by default: data_rollout.enabled False -> no rollout samples, original code path.

    data_rollout:
      enabled: True
      streams: [CICE]        # streams fed back (source channels == target channels)
      detach: True           # no gradient through the fed-back prediction
      member: 0              # ensemble member fed back (-1: ensemble mean)
"""

import numpy as np
import torch

_DEFAULTS = {"enabled": False, "streams": [], "detach": True, "member": 0}


def get_data_rollout_config(cf) -> dict:
    """data_rollout config with defaults; disabled when absent or enabled is False."""
    dr = cf.get("data_rollout", None) if hasattr(cf, "get") else None
    out = dict(_DEFAULTS)
    if not dr:
        return out
    for key in _DEFAULTS:
        if dr.get(key, None) is not None:
            out[key] = dr.get(key)
    out["enabled"] = bool(out["enabled"])
    out["streams"] = list(out["streams"] or [])
    if out["enabled"]:
        assert out["streams"], "data_rollout.enabled requires data_rollout.streams"
    return out


def target_point_order(idxs_cells, idxs_cells_lens, token_mask) -> torch.Tensor:
    """
    Point indices (into the reader data) of the target rows, in the order of the targets and
    predictions: the tokens kept by token_mask, flattened (as tokenize_apply_mask_target).
    Tokenization without padding (indices are point indices).
    """
    del idxs_cells_lens
    tokens = [t for cell in idxs_cells for t in cell]
    if token_mask is None or len(tokens) == 0:
        return torch.zeros(0, dtype=torch.long)
    kept = [t for t, m in zip(tokens, token_mask, strict=True) if m]
    if not kept:
        return torch.zeros(0, dtype=torch.long)
    return torch.cat(kept).to(torch.long)


def source_point_index(idxs_cells) -> torch.Tensor:
    """
    (num_tokens, token_size) point index + 1 of every source row, 0 for padding, in the order of
    the source tokens of a full mask (tokenization with padding, as tokenize_apply_mask_source).
    """
    tokens = [t for cell in idxs_cells for t in cell]
    if not tokens:
        return torch.zeros((0, 0), dtype=torch.long)
    return torch.stack([t.to(torch.long) for t in tokens])


def rollout_perm(src_idx: torch.Tensor, tgt_order: torch.Tensor, num_points: int) -> torch.Tensor:
    """
    src_idx (T, S): point index + 1 of each source row (0 = padding); tgt_order (N,): point index
    of each target/prediction row. Returns perm (T, S) int64: the prediction row of each source
    row, -1 for padding and for points without a prediction.
    """
    pos = torch.full((num_points + 1,), -1, dtype=torch.long)
    pos[tgt_order + 1] = torch.arange(len(tgt_order), dtype=torch.long)
    pos[0] = -1
    return pos[src_idx]


def zero_values(cells: torch.Tensor, num_channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    cells (T, S, F) source tokens whose last num_channels columns are the values. Returns the
    tokens with the values set to zero (no truth kept) and the mask of the values that were NaN
    (missing data: they stay missing when the prediction is written back).
    """
    out = cells.clone()
    nan = torch.isnan(out[..., -num_channels:])
    out[..., -num_channels:] = 0.0
    return out, nan


def write_predictions(
    cells: torch.Tensor,
    pred: torch.Tensor,
    perm: torch.Tensor,
    nan_mask: torch.Tensor,
    mask_value: float,
) -> torch.Tensor:
    """
    Write a prediction into the value columns of source tokens.

    cells (T, S, F) zeroed source tokens; pred (N, C) normalised prediction (target rows);
    perm (T, S) prediction row of each token row (-1: keep 0, padding); nan_mask (T, S, C) values
    missing in the data (set to mask_value, as StreamData.add_source does). Differentiable in
    pred. Returns new tokens.
    """
    num_channels = pred.shape[-1]
    valid = perm >= 0
    vals = torch.zeros((*perm.shape, num_channels), dtype=cells.dtype, device=cells.device)
    vals[valid] = pred[perm[valid]].to(cells.dtype)
    vals = torch.where(nan_mask, torch.full_like(vals, mask_value), vals)
    return torch.cat([cells[..., :-num_channels], vals], dim=-1)


def select_member(pred: torch.Tensor, member: int) -> torch.Tensor:
    """pred (members, N, C) -> (N, C): one member, or the mean with member = -1."""
    if pred.dim() == 2:
        return pred
    return pred.mean(0) if member < 0 else pred[min(member, pred.shape[0] - 1)]


def check_channels(stream_info: dict) -> None:
    """A fed-back stream needs the same source and target channels, in the same order."""
    src, tgt = list(stream_info.get("source", [])), list(stream_info.get("target", []))
    assert src and src == tgt, (
        f"data_rollout: stream {stream_info.get('name')} needs source == target channels "
        f"(source {src}, target {tgt})"
    )


def num_points(rdata) -> int:
    coords = rdata.coords
    return int(coords.shape[0]) if hasattr(coords, "shape") else len(np.asarray(coords))
