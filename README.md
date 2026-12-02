# Reason, Ground, and Render (RGR)

Code for **Reason, Ground, and Render: Consequence-Grounded Counterfactual Object Removal in Video** (AAAI 2027) and the **CF-VEdit Bench** benchmark.

## Layout

```
scripts/          entry points
env/paths.env     data root (CFV_DATA)
e2w/packages/
  localization/   reasoner and grounder (Sa2VA); Stage I
  generation/     adapter and renderer; Stage II (2a), Stage III (2b), inference, ablations
cf_vedit_bench/   benchmark and scoring
```

## Setup

1. `git clone --recursive` this repo (Sa2VA submodule).
2. Two Python environments: **train** (xtuner 0.2.0, deepspeed, `transformers==4.56.1`) and **void** (VOID / CogVideoX-Fun, Stage II). Activate one or set `PY_TRAIN` / `PY_VOID`.
3. `export CFV_DATA=/path/to/data` and place the weights as listed in [`env/paths.env`](env/paths.env): Qwen2.5-VL-7B-Instruct, Sa2VA-Qwen2.5-VL-7B, CogVideoX-Fun-V1.5-5b-InP, VOID pass-1. SAM2-hiera-large goes to `e2w/packages/localization/third_party/sa2va/pretrained/sam2/sam2_hiera_large.pt`.
4. VOID renderer code:
   ```bash
   git clone https://github.com/Netflix/void-model $CFV_DATA/void-model
   git -C $CFV_DATA/void-model checkout 3c945a31a0d6e28acc143b176fe4c4185c9c4da6
   ```
5. VLM judging: `OPENROUTER_API_KEY=...` in `~/.cfvedit_env` (or set `CFV_SECRETS`).

## Training

```bash
bash scripts/1_train_stage1.sh
bash scripts/2_train_stage2.sh
bash scripts/3_train_stage3.sh
```

Stage I details: [`run_stage1.md`](e2w/packages/localization/e2w_localization/training/run_stage1.md). Training data is not included.

## Evaluation

```bash
bash scripts/4_predict.sh <ckpt.pt> <run_name>
bash scripts/5_eval_bench.sh <run_name>
bash scripts/6_ablation.sh <ckpt.pt> <run_name>
```

Human rating and scoring details: [`cf_vedit_bench/README.md`](cf_vedit_bench/README.md).

## License

Apache-2.0 ([`LICENSE`](LICENSE)). Third-party data: [`cf_vedit_bench/THIRD_PARTY_NOTICES.md`](cf_vedit_bench/THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@inproceedings{rgr2027,
  title     = {Reason, Ground, and Render: Consequence-Grounded Counterfactual Object Removal in Video},
  author    = {TODO},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

[Sa2VA](https://github.com/bytedance/Sa2VA), [SAM 2](https://github.com/facebookresearch/sam2), [VOID](https://github.com/Netflix/void-model), [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun), [Physics-IQ](https://github.com/google-deepmind/physics-IQ-benchmark), [Kubric](https://github.com/google-research/kubric).
