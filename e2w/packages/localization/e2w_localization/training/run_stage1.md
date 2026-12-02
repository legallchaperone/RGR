# Stage I

## Environment

- Python 3.10, `torch==2.7.1` (CUDA 12.8), `flash-attn==2.8.3`, `mmengine==0.10.6`,
  `xtuner==0.2.0`, `deepspeed==0.19.2`, `peft==0.19.1`, then `pip install transformers==4.56.1`.
- `pip install -r e2w/packages/localization/requirements.txt`.
- Sa2VA submodule at `e2w/packages/localization/third_party/sa2va`.

## Weights

Paths are relative to `$CFV_DATA` (see `env/paths.env`).

```bash
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct \
  --local-dir $CFV_DATA/Qwen2.5-VL-7B-Instruct
huggingface-cli download ByteDance/Sa2VA-Qwen2_5-VL-7B \
  --local-dir $CFV_DATA/Sa2VA-Qwen2_5-VL-7B

cd e2w/packages/localization/third_party/sa2va
python tools/convert_to_pth.py $CFV_DATA/Sa2VA-Qwen2_5-VL-7B \
  --save-path $CFV_DATA/e2w-data/sa2va_ckpt/Sa2VA-Qwen2_5-VL-7B.pth --arch-type qwen
mkdir -p pretrained/sam2
huggingface-cli download facebook/sam2-hiera-large sam2_hiera_large.pt \
  --local-dir pretrained/sam2
```

## Data

Each data-engine output root contains `filtered.jsonl`, `frames/<seq>/*.jpg` and
`masks/<sample>_{direct,indirect}.npy`.

```bash
cd e2w/packages/localization
PYTHONPATH=$(pwd) python -m e2w_localization.training.data --mode cf \
  --out-root $CFV_DATA/e2w-data/davis2017_remove --dst $CFV_DATA/e2w-data/sa2va_stage1_cf
PYTHONPATH=$(pwd) python -m e2w_localization.training.data --mode cf \
  --out-root $CFV_DATA/e2w-data/mevisv2_cf --dst $CFV_DATA/e2w-data/sa2va_stage1_cf_mevis
```

## Train

```bash
bash scripts/1_train_stage1.sh
```

This runs `configs/sa2va_qwen7b_stage1_dualfork_v2_davis.py`, then
`configs/sa2va_qwen7b_stage1_dualfork_v5_fixedmevis.py`, which warm-starts from
v2's `last_checkpoint`.
