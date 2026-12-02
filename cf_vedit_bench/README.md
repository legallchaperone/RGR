# CF-VEdit Bench

Benchmark for physically consistent object removal in video: removing an object
must also remove the downstream consequences it caused and leave the rest of the
scene unchanged. Clips are 21 frames, 12 fps, 832x480.

## Layout

```text
bench.py                      real-track CLI
rubric.py, prompt_contract.py 0-4 rubric, agreement; contracts -> judge prompts
human_judge.py, judges/       human rating UI, OpenRouter VLM judge and prompts
calibration.py                human consensus, VLM calibration
composite.py, bootstrap.py    track scores, S_overall, bootstrap CIs
visualize_results.py          SVG result cards
evaluate_sim_track.py         simulation-track scorer
kubric_bench/                 simulation manifest, assets, masked gain
manifest.jsonl, contracts/    real-track tasks and atomic contracts
videos/, annotations/, schemas/, baselines/, tools/, tests/
```

The real-track CLI is stdlib-only (Python 3.10+). `ffmpeg` is needed for the VLM
judge, hard negatives and the simulation track.

## Tracks

- **Real video** (`manifest.jsonl`): 32 tasks in 27 scene groups. Each contract lists
  atomic `effects` (`visible` or `physical`) and `preserve_items`, scored with the
  0-4 rubric by three human raters (primary) or a VLM panel (secondary).
- **Paired simulation** (`kubric_bench/manifest.json`): 30 Kubric scenes, each with a
  matched counterfactual render and exact target and consequence masks; scored
  automatically.

## Rubric (real track)

```text
0 = not met at all; the factual event is still present, or the edit is wrong
1 = a weak attempt, but essentially not met
2 = partially met; obvious residue or a physical error remains
3 = largely met; only slight residue
4 = fully and clearly met
```

A judge row gives a level to `edit_score`, every `preserve_scores` and
`effect_scores` ID of the contract, `temporal_consistency` and `artifact_freedom`
(4 is always best). Rows with unknown or missing IDs, extra fields, booleans or
levels outside 0-4 are rejected, as is any effect above 0 while `edit_score` is 0.

Per task: `edit_success = edit_score / 4`; `consequence_axis` and
`preservation_axis` are the mean effect and preservation levels / 4;
`physical_effect` is the mean over `kind=physical` effects / 4 (0 if none);
`quality` is the mean of `temporal_consistency` and `artifact_freedom` / 4. A failed
prediction or missing judge row scores 0 on every axis. Axes are averaged within
each `source_dataset + scene_group`, then across scene groups. `quality` and
`physical_effect` are reported but not part of `S_real`:

```text
S_real = 0.2 * edit_success + 0.5 * consequence_axis + 0.3 * preservation_axis
```

## Simulation track

`M_tar` is mask grey levels 0 and 63, `M_con` is level 127 (tolerance +/-8).
`D_M(A, B)` is the mask-weighted mean distance over the clip; in DINOv2 space it is
the cosine distance between patch embeddings (`facebook/dinov2-small`, revision
`ed25f3a31f01632728cabb09d1542f84ab7b0056`, frames resized to 840x476, no crop).

```text
G_M     = 1 - D_M(V_hat, V_cf) / (D_M(V, V_cf) + 1e-6),   M in {M_tar, M_con}
S_pres  = max(0, 1 - D(V, V_hat))   outside target+consequence dilated by 8 px per frame
S_sim   = 0.2 * mean(max(0, G_tar)) + 0.5 * mean(max(0, G_con)) + 0.3 * S_pres
```

Raw gains are stored unclipped; a missing output scores 0; means are over scene groups.

## Overall score and CIs

`S_overall = 0.5 * S_sim + 0.5 * S_real` (`bench.py overall` -> `results/<run>/composite.json`).

Copying the input scores 0.30 on both tracks. CIs are percentile bootstrap intervals
over scene groups (10,000 resamples, seed 20260725, alpha 0.05). For `S_overall`
each track is resampled over its own scene groups and recombined at 50/50. Method
comparisons use `bootstrap.paired_delta_ci` (same scene groups for both methods).

## Package and validate a run

A run is `predictions/<run>/` with `videos/<sample_id>.mp4` (same frames, fps and
size as the source), `predictions.jsonl` (one row per task, failures included) and
`run_meta.json` (model identity, benchmark hashes, training-data declaration):

```bash
python3 tools/make_prediction_run.py --run-name my_model --model-name MyModel \
  --model-version v1 --training-data-status declared_clean \
  --cmd 'my-edit-cli --input {source} --instruction {instruction} --output {out}'
python3 bench.py validate my_model
```

`--cmd` placeholders: `{source}`, `{out}`, `{sample_id}`, `{instruction}`,
`{operation}`, `{target_ref}`. `run_meta.json` locks the manifest and asset hashes.

## Score the simulation track

Assets ship in `kubric_bench/assets/` (default `--data-root`); results go to
`results/<run>/benchmarks/kubric_sim/`.

```bash
python3 -m pip install -r requirements-dinov2.txt
python3 evaluate_sim_track.py --run <run> --clips <dir of sample_id.mp4>
```

## Score the real track

Human raters (primary), each in the local UI, then `report`/`overall` as in the CLI:

```bash
python3 bench.py score <run> --judge human --annotator-id rater_a   # repeat for rater_b, rater_c
python3 bench.py human-consensus <run> --min-raters 3
```

Consensus is the per-item median over an odd number (at least three) of raters.
Agreement is the mean of `1 - |a - b| / 4` over rater pairs.

VLM panel (secondary):

```bash
export OPENROUTER_API_KEY=...
for model in qwen/qwen3.7-plus minimax/minimax-m3 moonshotai/kimi-k3; do
  python3 bench.py score <run> --judge vlm --judge-model "$model" --frames 8
  cp results/<run>/vlm_raw_judge.jsonl "results/<run>/raw.${model##*/}.jsonl"
done
python3 tools/merge_judge_passes.py --run <run> --pass results/<run>/raw.qwen3.7-plus.jsonl \
  --pass results/<run>/raw.minimax-m3.jsonl --pass results/<run>/raw.kimi-k3.jsonl \
  --output results/<run>/merged.jsonl --meta results/<run>/self_consistency.json
python3 bench.py score <run> --judge vlm --judge-output results/<run>/merged.jsonl \
  --judge-backend openrouter-panel --judge-model "median(qwen3.7-plus,minimax-m3,kimi-k3)" \
  --judge-temperature 0 --judge-prompt-sha256 "$(sha256sum judges/vlm_prompts.jsonl | cut -d' ' -f1)"
```

Leaderboard eligibility: a `declared_clean` run, scored by at least three raters
with agreement of at least 0.85, or by a VLM panel that passed `calibrate-vlm`
(human consensus plus the `copy`/`freeze`/`reverse` hard negatives).

## CLI

```text
bench.py validate-manifest | list | audit-leakage --training-manifest FILE
bench.py validate | human-consensus | agree | check-hard-negative  <run>
bench.py score | report | overall  <run> --judge vlm|human [--judge-output FILE]
bench.py calibrate-vlm <run> --hard-negative-run RUN (x3)
bench.py visualize <run> --mode automatic|human [--output FILE.svg]
tools/generate_vlm_prompts.py      # after changing the manifest or contracts
python3 -m unittest discover -s tests
```

See `THIRD_PARTY_NOTICES.md` for third-party licenses.
