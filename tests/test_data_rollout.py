"""Data-space rollout (xp_11): model/data_rollout.py and its sampler and model hooks."""

import types

import numpy as np
import pytest
import torch

from weathergen.common.io import IOReaderData
from weathergen.datasets.tokenizer_masking import TokenizerMasking
from weathergen.model import data_rollout as drl

HL = 2
NCELLS = 12 * 4**HL
MASK_VALUE = -99.0


def _rdata(n=1500, channels=4, seed=0, nan_frac=0.05):
    rng = np.random.default_rng(seed)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    lon = rng.uniform(-180, 180, n)
    data = rng.standard_normal((n, channels)).astype(np.float32)
    data[rng.random((n, channels)) < nan_frac] = np.nan
    t0 = np.datetime64("2023-05-01T00:00")
    return IOReaderData(
        coords=np.stack([lat, lon], 1).astype(np.float32),
        geoinfos=np.zeros((n, 0), dtype=np.float32),
        data=data,
        datetimes=np.full(n, t0),
    )


INFO = {"name": "CICE", "stream_id": 1, "token_size": 32, "source": ["a"], "target": ["a"]}
TWIN = (np.datetime64("2023-05-01T00:00"), np.datetime64("2023-05-02T00:00"))


def _tokens(rdata, target_mask):
    """Source tokens (padded, all cells) and target values/order, as the sampler builds them."""
    tok = TokenizerMasking(HL, None)
    full = torch.ones(NCELLS, dtype=torch.bool)
    tok_pad = tok.get_tokens_windows(INFO, [rdata], True)[0]
    tok_tgt = tok.get_tokens_windows(INFO, [rdata], False)[0]
    cells, _ = tok.get_source(INFO, rdata, tok_pad, TWIN, full)
    src = torch.stack(list(cells))
    tgt_values, *_ = tok.get_target_values(INFO, rdata, tok_tgt, TWIN, target_mask)
    token_mask, _ = tok.cell_to_token_mask(*tok_tgt, target_mask)
    order = drl.target_point_order(*tok_tgt, token_mask)
    src_idx = drl.source_point_index(tok_pad[0])
    return src, tgt_values, order, src_idx


def test_config_default_off_and_on():
    assert drl.get_data_rollout_config({})["enabled"] is False
    assert drl.get_data_rollout_config({"data_rollout": None})["streams"] == []
    cfg = drl.get_data_rollout_config({"data_rollout": {"enabled": True, "streams": ["CICE"]}})
    assert cfg == {"enabled": True, "streams": ["CICE"], "detach": True, "member": 0}
    with pytest.raises(AssertionError):
        drl.get_data_rollout_config({"data_rollout": {"enabled": True}})


def test_check_channels():
    drl.check_channels({"name": "CICE", "source": ["a", "b"], "target": ["a", "b"]})
    with pytest.raises(AssertionError):
        drl.check_channels({"name": "CICE", "source": ["a", "b"], "target": ["b", "a"]})


def test_perm_maps_rows_to_the_same_point():
    rdata = _rdata()
    src, tgt_values, order, src_idx = _tokens(rdata, torch.ones(NCELLS, dtype=torch.bool))
    perm = drl.rollout_perm(src_idx, order, len(rdata.data))
    assert perm.shape == src.shape[:2]
    assert ((perm >= 0) == (src_idx > 0)).all()  # padding rows only are unmapped
    # same point: source coordinates of the row = coordinates of the target row
    pts_src = src_idx[perm >= 0] - 1
    pts_tgt = order[perm[perm >= 0]]
    assert torch.equal(pts_src, pts_tgt)


@pytest.mark.parametrize("partial", [False, True])
def test_identity_true_values_give_the_original_tokens(partial):
    """Writing the true target values into the zeroed tokens gives back the source tokens."""
    rdata = _rdata(seed=1)
    mask = torch.ones(NCELLS, dtype=torch.bool)
    if partial:  # cells without a target: their rows stay zero
        mask[::3] = False
    src, tgt_values, order, src_idx = _tokens(rdata, mask)
    num_ch = rdata.data.shape[-1]
    zeroed, nan = drl.zero_values(src, num_ch)
    assert torch.count_nonzero(zeroed[..., -num_ch:]) == 0  # no truth left
    perm = drl.rollout_perm(src_idx, order, len(rdata.data))
    out = drl.write_predictions(zeroed, tgt_values, perm, nan, MASK_VALUE)
    expected = src.clone()
    expected[torch.isnan(expected)] = MASK_VALUE  # as StreamData.add_source
    if partial:
        unmapped = (perm < 0) & (src_idx > 0)
        assert unmapped.any()
        vals = expected[..., -num_ch:]
        vals[unmapped] = torch.where(nan[unmapped], torch.tensor(MASK_VALUE), torch.tensor(0.0))
    assert torch.equal(out, expected)


def test_write_predictions_is_differentiable():
    perm = torch.tensor([[0, 2, -1]])
    cells = torch.zeros((1, 3, 5))
    nan = torch.zeros((1, 3, 2), dtype=torch.bool)
    pred = torch.randn(3, 2, requires_grad=True)
    out = drl.write_predictions(cells, pred, perm, nan, MASK_VALUE)
    out[..., -2:].sum().backward()
    assert torch.equal(pred.grad, torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]]))


def test_select_member():
    p = torch.arange(12.0).reshape(3, 2, 2)
    assert torch.equal(drl.select_member(p, 0), p[0])
    assert torch.equal(drl.select_member(p, 5), p[2])
    assert torch.equal(drl.select_member(p, -1), p.mean(0))


def test_model_encodes_the_fed_back_prediction():
    """Model.encode_rollout_input writes the previous prediction and calls the encoder once."""
    from weathergen.model.model import Model, ModelOutput

    perm = torch.tensor([[1, 0, -1]])
    sd = types.SimpleNamespace(
        source_tokens_cells=[torch.zeros((1, 3, 4))],
        rollout_perm=perm,
        rollout_nan=torch.zeros((1, 3, 2), dtype=torch.bool),
        mask_value=MASK_VALUE,
    )
    sample = types.SimpleNamespace(streams_data={"CICE": sd})
    seen = {}

    def encoder(model_params, batch):
        seen["cells"] = batch.samples[0].streams_data["CICE"].source_tokens_cells[0].clone()
        return torch.ones((1, 6, 8)), None

    fake = types.SimpleNamespace(
        data_rollout={"enabled": True, "streams": ["CICE"], "detach": True, "member": 0},
        encoder=encoder,
    )
    output = ModelOutput(3)
    pred = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])  # (members, N, C)
    output.add_physical_prediction(1, "CICE", [pred])

    class _RB(types.SimpleNamespace):
        def __len__(self):
            return 1

    rb = _RB(samples=[sample], get_num_source_steps=lambda: 1)
    tokens = Model.encode_rollout_input(fake, None, rb, output, 1)
    assert tokens.shape == (1, 6, 8)
    assert torch.equal(seen["cells"][0, :, -2:], torch.tensor([[3.0, 4.0], [1.0, 2.0], [0, 0]]))
    # missing prediction: the caller keeps the latent
    assert Model.encode_rollout_input(fake, None, rb, ModelOutput(3), 1) is None


def test_sampler_builds_zeroed_rollout_inputs(monkeypatch):
    """Sampler: per-step inputs with the fed-back stream zeroed + perm, other streams as read."""
    from weathergen.datasets import multi_stream_data_sampler as msds
    from weathergen.datasets.data_reader_base import TimeWindowHandler

    cice = _rdata(seed=2, nan_frac=0.0)
    era5 = _rdata(n=800, channels=3, seed=3, nan_frac=0.0)
    era5_info = {"name": "ERA5", "stream_id": 0, "token_size": 8, "source": ["u", "v", "t"]}
    cice_info = dict(INFO, source=["a", "b", "c", "d"], target=["a", "b", "c", "d"])
    calls = []

    def fake_collect(readers, widx, kind, rng):
        calls.append((readers[0], widx, kind))
        return era5 if readers[0] == "era5" else cice

    monkeypatch.setattr(msds, "collect_datasources", fake_collect)
    s = object.__new__(msds.MultiStreamDataSampler)
    s.tokenizer = TokenizerMasking(HL, None)
    s.num_healpix_cells = NCELLS
    s.healpix_level = HL
    s.output_offset, s.time_step, s.step_timedelta = (
        1,
        np.timedelta64(24, "h"),
        np.timedelta64(24, "h"),
    )
    s.time_window_handler = TimeWindowHandler(
        np.datetime64("2023-01-01T00:00"), np.datetime64("2023-12-31T00:00"),
        np.timedelta64(24, "h"), np.timedelta64(24, "h"),
    )  # fmt: skip
    s.streams_datasets = {
        "ERA5": msds._Stream(era5_info, ["era5"]),
        "CICE": msds._Stream(cice_info, ["cice"]),
    }
    s.rollout_streams = ["CICE"]
    s.rng = None

    num_steps = 3  # output steps 1, 2, 3
    output_data = [cice, cice, cice]
    output_tokens = s.tokenizer.get_tokens_windows(cice_info, output_data, False)
    full = torch.ones(NCELLS, dtype=torch.bool)
    parts = s._rollout_stream_inputs(cice_info, 10, output_data, output_tokens, [full, full])
    assert sorted(parts) == [0, 1]  # no input is needed after the last step
    cells, lens, nan_mask, perms = parts[0]
    assert torch.count_nonzero(cells[..., -4:]) == 0 and len(perms) == 2

    rollout = s._build_rollout_samples(10, num_steps, 2, {"CICE": parts})
    assert sorted(rollout) == [2, 3]  # steps fed by the predictions of steps 1 and 2
    bs = rollout[2]
    assert len(bs.samples) == 2 and bs.tokens_lens.shape == (1, 2, 2, NCELLS)
    cice_sd = bs.samples[1].streams_data["CICE"]
    assert torch.equal(cice_sd.rollout_perm, perms[1])
    assert torch.count_nonzero(cice_sd.source_tokens_cells[0][..., -4:]) == 0
    era5_sd = bs.samples[0].streams_data["ERA5"]
    assert era5_sd.source_tokens_cells[0].shape[-1] > 0
    # ERA5 read at the window of the previous step (base 10 + 1 day for step 2)
    assert ("era5", 11, "source") in calls and ("era5", 12, "source") in calls
    # device move keeps the rollout fields
    bs.to_device("cpu")
    assert bs.get_subset([1]).samples[0].streams_data["CICE"].rollout_perm is not None
