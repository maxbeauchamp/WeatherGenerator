# CLAUDE.md — sea-ice work on WeatherGenerator (branch `beauchamp1/dev/seaice`)

Context for Claude Code sessions. The owner (Maxime Beauchamp) writes in French; code, comments,
docs and figure labels are in **English**.

## Project in one paragraph

Adapt the CMCC WeatherGenerator ocean model `d5xirkmf` (earthgen3) to sea ice (CICE coupled to
C-GLORS v8), on JUPITER (JSC). One doc per experiment; the code switches are all **off by
default** (no module created, original code path when off):

| Doc | Switch | Main files |
|---|---|---|
| `xp_01_ice_era5.md` CICE stream + ice + ERA5 base | stream file `cice.yml` | `packages/readers_extra/.../data_reader_grep.py` (`zero_as_nan`, `domain`, `stats_override`) |
| `xp_02_d5xirkmf_cice.md` CICE in `d5xirkmf` | `streams/earthgen3_cice/` | configs only |
| `xp_03_forcing_reinjection.md` | `forcing_reinjection` | `model/forcing_injection.py`, `model/model.py` (`forward`, `inject_forcing`), `datasets/multi_stream_data_sampler.py` (`_build_forcing_samples`), `datasets/batch.py` |
| `xp_04_flow_matching.md` | `flow_matching` | `model/flow_matching.py`, `model/model.py` (`predict_flow_matching`), sampler `_fm_values`, `datasets/stream_data.py`, `train/trainer.py` |
| `xp_06_radiation_from_scratch.md` ice + ERA5 + ssrd/strd from scratch | streams `ice_era5_rad/` | configs and scripts only (`ice_era5_rad.sbatch`, `submit_ice_era5_rad.sh`) |
| `xp_07_forcing_conditioning.md` ice + ERA5 + ssrd/strd, stronger forcing path | `forcing_reinjection.train_encoder` + `forcing_reinjection.conditioning` | `model/forcing_injection.py` (`ForcingConditioner`, config), `model/engines.py` (`ForecastingEngine` `aux`), `model/model.py` (`create`, `forward`, `inject_forcing`); `ice_era5_cond.sbatch`, `submit_ice_era5_cond.sh` |
| `xp_08_throughput.md` training throughput (ERA5 north of 40N, daily ERA5) | anemoi stream `domain` | `datasets/domain.py`, `datasets/data_reader_anemoi.py`; `profile_ice_era5.sbatch` |
| `xp_09_degree_days.md` ice + ERA5 north of 40N + GenSIM degree-day forcing | stream `DD` (`streams/ice_era5_rad_n40_dd/`), `forcing_conditioning_A_dd.yml` | `scripts/make_degree_days.py`; `submit_ice_era5_cond.sh` `VARIANT=A40 | A40dd` |
| `xp_10_forcing_sensitivity.md` 90-day rollouts with perturbed ERA5 (2t, 2d + 5 K) | anemoi stream `perturb` (`streams/ice_era5_rad_n40_t2p5/`) | `datasets/domain.py` (`perturb_indices`, `apply_perturbation`), `datasets/data_reader_anemoi.py`; `ice_era5_cond.sbatch` phase `long` |
| `xp_11_data_space_rollout.md` data-space rollout (predictions fed back as the next input), one-step training | `data_rollout` | `model/data_rollout.py`, `model/model.py` (`forward`, `encode_rollout_input`), sampler (`_rollout_stream_inputs`, `_build_rollout_samples`, `_tokenize_source_full`), `datasets/batch.py`, `datasets/stream_data.py`; `submit_ice_era5_cond.sh` `VARIANT=OS` |
| `xp_05_decoder_partition_of_unity.md` | `partition_of_unity`; variant `fmpuro`: `flow_matching.prev_rollout` | `model/partition_of_unity.py`, `model/model.py` (`predict_decoders`; `_fm_rollout_prev`), `datasets/tokenizer_masking.py`, `datasets/stream_data.py` |

**Docs live in `../WeatherGenerator-configs/docs/`:**
- `seaice/README.md` is the index;
- each `seaice/xp_0*.md` follows the same plan: goal, method (maths, figures), implementation (files touched), configs, running, status/decisions/open questions, where the outputs are;
- `seaice/roadmap.md` is the visual guide (Mermaid): pipeline hooks, one card per experiment, run lineage;
- `seaice/runbook.md` holds the shared commands and troubleshooting;
- `handoff.md` holds the current state, the preferences and the next actions.

Read the relevant `xp_0*.md` before changing a feature (see *Documentation workflow* below).

## Documentation workflow (mandatory)

Every experiment has its own file `../WeatherGenerator-configs/docs/seaice/xp_NN_<name>.md`.
**Whenever an experiment is created or changed, create or update its xp file in the same piece of
work, before committing.** Do not leave a feature, config or run undocumented.

- **New experiment** (new feature, new training chain, new config family):
  - create `xp_NN_<name>.md`, with NN the next free number;
  - follow the plan of the existing files: 1. Goal, 2. Method (text, maths, figures),
    3. Implementation (files touched, level, why), 4. Configs (path, settings),
    5. Running (train / inference / eval commands), 6. Status, decisions, open questions,
    7. Where the outputs are (one row per run: checkpoints, logs, results / evaluation);
  - add it to the tables and the dependency graph of `seaice/README.md`, and its tags to the file map.
- **Change to an existing experiment** (code, config, new run, result, decision): update the
  matching sections of its xp file:
  - §3.1, the code function by function (file, function, new / modified, what, why) and §3.2,
    the other files; check with `uv run --offline python scripts/code_changes.py --base 5680e9c`
    (5680e9c = last commit before the sea-ice work) and update the index in `roadmap.md` §8;
  - the configs (§4);
  - the commands (§5);
  - the status, decisions and open questions (§6);
  - **the outputs table (§7): add a row for every new run (checkpoints, logs, results, eval)**;
  - the run table of `seaice/README.md`;
  - `seaice/roadmap.md` when files, scripts, runs or output paths change (card, pipeline, lineage).
- **Figures**: `docs/seaice/figs/xp_NN_*.png`, produced by a script in `figs/src/`. Sketches and
  toy problems must be labelled as such, never presented as model output.
- **Shared commands or a new pitfall**: `seaice/runbook.md`.
- **End of every work step**: update `docs/handoff.md` ("Where we are" and "Next actions"; keep
  it under one page).

## Design rules (keep them)

- New modules that are added to a pretrained model are **zero-initialised so that the model is
  exactly unchanged at start**, and keep their parameters directly on the module (not an
  `nn.Linear`), so that `reset_parameters()` on checkpoint loading keeps the zeros.
  **Exception (owner's decision): the partition of unity (xp_05)** has no parameters but cannot
  be the identity at start (the identity is the discontinuous limit); it needs a decoder fine-tuning.
- Every feature has a non-regression check (`./run_cice_pipeline.sh reinj-check | fm-check |
  pu-check`): zero-init feature vs original on the same dates, compared with
  `scripts/compare_inference_zips.py`. For `pu-check`: off == original, on = report the change at start.
- Every feature has unit tests in `tests/test_<feature>.py`. Run them after any change:
  `uv run --offline pytest -q tests/test_forcing_reinjection.py tests/test_flow_matching.py tests/test_partition_of_unity.py tests/test_seam_diagnostic.py tests/test_data_rollout.py`
- Defaults in `config/default_config.yml` stay disabled.
- Keep diffs to upstream files small and localised (this branch must stay mergeable).

## Environment

- Real paths: `/e/project1/weatherai/beauchamp1/{WeatherGenerator,WeatherGenerator-configs}`.
  Runs: `/e/scratch/weatherai/shared_work/{models,results,logs}/<run_id>/`.
- **Never put backups or large files in `$HOME`** (quota). Backups go to `/e/project1/weatherai/beauchamp1/.backup_*`.
- JUPITER login nodes have internet (git, `uv sync`, `sbatch`); **compute nodes do not** (always `uv run --offline`).
- Booster: 4 GPUs per node, 72 CPU cores per GPU, 12 h max, account `e-ext-2025e01-128`.
  `srun` binds one GPU per task: `LOCAL_RANK=0`, `RANK=$SLURM_PROCID`, `WORLD_SIZE=$SLURM_NTASKS`
  (see `run()` in `slurm_submissions/*.sbatch`).
- sbatch jobs take **no code snapshot**: do not edit code/configs used by queued or running jobs.
- The team launcher `../WeatherGenerator-private/hpc/launch-slurm.py` is set aside (pitfalls: `docs/seaice/runbook.md` §8).
- **CASSANDRA (CMCC, LSF)**: `WORK=/work/cmcc/<user>`, repos in `$WORK/projects/`, inputs in `/data/inputs/WEATHERGENERATOR`,
  machine config `WEATHERGEN_PRIVATE_CONF=$WORK/projects/WeatherGenerator-configs/config/sites/cassandra.yml`
  (an empty `WeatherGenerator-private/` must exist next to the repo), runs in `$WORK/shared_work`. Jobs: the same
  `*.sbatch` scripts through `slurm_submissions/lsf/run_sbatch.sh` (bsub -P <project> -q g_short|g_medium|g_long,
  `-gpu "num=4"`, `-R span[ptile=<ncpu>]` mandatory); so far wired in `submit_ice_era5_cond.sh` (SITE auto-detected).

## Do not commit

- The temporary CICE path in `WeatherGenerator-configs/config/streams/{earthgen3_cice,ice_era5}/cice.yml`
  (`/e/scratch/weatherai/broccoli1/cice_cglorsv8_1993_2023_subset.zarr`). Revert with
  `git checkout -- earthgen3_cice/cice.yml ice_era5/cice.yml` before committing configs.
- `log_*.txt`, `config/evaluate/eval_inf_*.yml` (generated).

## Common commands

```bash
CF=../WeatherGenerator-configs/config; WD=/e/scratch/weatherai/shared_work
uv run --offline train_continue --from-run-id <run> --mini-epoch <N> --run-id <new> --config <cfg>
uv run --offline inference --from-run-id <run> --mini-epoch <N> --run-id inf_<x> --config <cfg>
./run_cice_pipeline.sh <step>            # check | ie-smoke | reinj-check | fm-check | pu-check | ...
bash slurm_submissions/submit_ice_era5.sh      # ice + ERA5 base (S1 -> S2)
bash slurm_submissions/submit_ice_era5_fm.sh   # FM chain on ice_era5_s2
bash slurm_submissions/submit_ice_era5_pu.sh   # partition of unity (+ FM) chain on ice_era5_s2
bash slurm_submissions/submit_ice_era5_fmpu.sh # partition of unity on the FM model ice_era5_fm2 (SMOKE=1 first)
bash slurm_submissions/submit_ice_era5_fmpuro.sh # xp_05 variant fmpuro: rollout of the FM condition on FM + PU (SMOKE=1 first)
bash slurm_submissions/submit_ocean_pu.sh      # partition of unity on d5xirkmf, surface decoder (SMOKE=1 first)
bash slurm_submissions/submit_ice_era5_rad.sh  # xp_06: ice + ERA5 + ssrd/strd from scratch (SMOKE=1 first), eval vs inf_ice_era5_base
sbatch -J ice_rad_c2long -t 04:00:00 slurm_submissions/ice_era5_rad_c2_long.sbatch  # xp_06: base at S2 chkpt 2 + eval vs rad c2, 90-day rollouts (rad c2, base c2, base)
bash slurm_submissions/submit_ice_era5_cond.sh # xp_07: train_encoder + AdaLN forcing, short S1 (8) -> S2 (3) -> post (SMOKE=1 first)
sbatch slurm_submissions/profile_ice_era5.sbatch    # xp_08: throughput profile (CASSANDRA: bsub line in its header)
VARIANT=A40dd bash slurm_submissions/submit_ice_era5_cond.sh  # xp_09 (and VARIANT=A40, its control); degree-day zarr first: scripts/make_degree_days.py
VARIANT=A40 PHASES=long STREAMS_DIR=ice_era5_rad_n40_t2p5 LONG_TAG=_t2p5 S2_ID=ice_era5_condA40_s2dbg bash slurm_submissions/submit_ice_era5_cond.sh  # xp_10
VARIANT=OS SMOKE=1 bash slurm_submissions/submit_ice_era5_cond.sh  # xp_11: one-step training + data-space rollout (then without SMOKE)
VARIANT=OSK SMOKE=1 bash slurm_submissions/submit_ice_era5_cond.sh  # xp_12: K-step data-rollout fine-tuning of the one-step model (then without SMOKE)
```

Always pass `--mini-epoch N` (`_latest` exists only every 250 batches).

## Workflow

Develop locally (VS Code + Claude Code; CPU tests in `.venv`, see `docs/seaice/runbook.md` §3) → `git push` → on JUPITER login node `git pull` → test on a
GPU node. Lint: `ruff check` / `ruff format` as configured in the repo.
