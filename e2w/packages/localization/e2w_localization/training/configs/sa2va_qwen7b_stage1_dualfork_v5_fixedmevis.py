"""Stage I dual-fork finetune config: E2WSa2VAModel on DAVIS + MeViS counterfactual clips."""
# __import__ keeps the os module out of the config namespace ("cannot pickle 'module'").
CFV_DATA = __import__("os").environ.get("CFV_DATA", "data")  # see env/paths.env
from mmengine.hooks import (CheckpointHook, DistSamplerSeedHook, IterTimerHook,
                            LoggerHook, ParamSchedulerHook)
from mmengine.optim import AmpOptimWrapper, CosineAnnealingLR, LinearLR
from torch.optim import AdamW
from transformers import AutoTokenizer, Qwen2_5_VLProcessor

from xtuner.dataset.samplers import LengthGroupedSampler
from xtuner.engine.runner import TrainLoop
from xtuner.utils import PROMPT_TEMPLATE

from third_parts.mmdet.models.losses import DiceLoss, CrossEntropyLoss
from peft import LoraConfig

from projects.sa2va.models import SAM2TrainRunner, DirectResize
from projects.sa2va.models.mllm.qwenvl import Qwen2_5_VL
from projects.sa2va.datasets.data_utils import ConcatDatasetSa2VA

from e2w_localization.model.e2w_sa2va import E2WSa2VAModel
from e2w_localization.training.dataset_cf import (
    Sa2VACounterfactualDataset, e2w_cf_collate_fn)

path = f'{CFV_DATA}/Qwen2.5-VL-7B-Instruct'
pretrained_pth = f'{CFV_DATA}/e2w-data/sa2va_ckpt/Sa2VA-Qwen2_5-VL-7B.pth'
RES_ROOT = f'{CFV_DATA}/e2w-data/sa2va_stage1_cf/'
DATA_OUT_ROOT = f'{CFV_DATA}/e2w-data/davis2017_remove/'
MEVIS_RES = f'{CFV_DATA}/e2w-data/sa2va_stage1_cf_mevis/'
MEVIS_DATA_OUT_ROOT = f'{CFV_DATA}/e2w-data/mevisv2_cf/'

template = "qwen_chat"
prompt_template = PROMPT_TEMPLATE.qwen_chat
max_length = 8192
batch_size = 1
accumulative_counts = 4
dataloader_num_workers = 8
max_epochs = 10
lr = 4e-5
betas = (0.9, 0.999)
weight_decay = 0.05
max_norm = 1
warmup_ratio = 0.05
save_steps = 50
save_total_limit = 3
edit_slots = 8
sampled_frames = 5
# Canonical order = model/tokens.py::ALL_SPECIAL_TOKENS. Reordering breaks
# checkpoint loading.
special_tokens = ['[SEG]', '<p>', '</p>', '<vp>', '</vp>', '[SEG_DIR]', '[SEG_IND]', '[EDIT]']
# ids of the 3 new rows
NEW_TOKEN_IDS = [151670, 151671, 151672]

tokenizer = dict(type=AutoTokenizer.from_pretrained, pretrained_model_name_or_path=path,
                 trust_remote_code=True, padding_side='right')
extra_image_processor = dict(type=DirectResize, target_length=1024)

model = dict(
    type=E2WSa2VAModel, training_bs=batch_size, special_tokens=special_tokens,
    pretrained_pth=pretrained_pth, loss_sample_points=True, frozen_sam2_decoder=True,
    arch_type='qwen',
    edit_token_slots=edit_slots, indirect_loss_weight=0.5,
    decoder_dir_frozen=True, guard_empty_indirect_dice=True,
    mllm=dict(type=Qwen2_5_VL, model_path=path, freeze_llm=True, freeze_visual_encoder=True,
              llm_lora=dict(type=LoraConfig, r=128, lora_alpha=256, lora_dropout=0.05,
                            bias='none', task_type='CAUSAL_LM',
                            trainable_token_indices={'embed_tokens': NEW_TOKEN_IDS,
                                                     'lm_head': NEW_TOKEN_IDS})),
    tokenizer=tokenizer,
    grounding_encoder=dict(type=SAM2TrainRunner),
    loss_mask=dict(type=CrossEntropyLoss, use_sigmoid=True, reduction='mean', loss_weight=2.0),
    loss_dice=dict(type=DiceLoss, use_sigmoid=True, activate=True, reduction='mean',
                   naive_dice=True, eps=1.0, loss_weight=0.5),
)

_cf = dict(
    type=Sa2VACounterfactualDataset,
    sampled_frames=sampled_frames, edit_slots=edit_slots,
    tokenizer=tokenizer, special_tokens=special_tokens,
    extra_image_processor=extra_image_processor, prompt_template=prompt_template,
    max_length=max_length, arch_type='qwen',
    preprocessor=dict(type=Qwen2_5_VLProcessor.from_pretrained,
                      pretrained_model_name_or_path=path, trust_remote_code=True))
train_dataset = dict(type=ConcatDatasetSa2VA, datasets=[
    dict(**_cf, cf_jsonl=RES_ROOT + 'cf_train.jsonl', image_folder=DATA_OUT_ROOT),
    dict(**_cf, cf_jsonl=MEVIS_RES + 'cf_train.jsonl', image_folder=MEVIS_DATA_OUT_ROOT),
])
train_dataloader = dict(
    batch_size=batch_size, num_workers=dataloader_num_workers, dataset=train_dataset,
    sampler=dict(type=LengthGroupedSampler, length_property='modality_length',
                 per_device_batch_size=batch_size * accumulative_counts),
    collate_fn=dict(type=e2w_cf_collate_fn))

optim_wrapper = dict(
    type=AmpOptimWrapper,
    optimizer=dict(type=AdamW, lr=lr, betas=betas, weight_decay=weight_decay),
    clip_grad=dict(max_norm=max_norm, error_if_nonfinite=False),
    accumulative_counts=accumulative_counts, loss_scale='dynamic', dtype='bfloat16')

param_scheduler = [
    dict(type=LinearLR, start_factor=1e-5, by_epoch=True, begin=0,
         end=warmup_ratio * max_epochs, convert_to_iter_based=True),
    dict(type=CosineAnnealingLR, eta_min=0.0, by_epoch=True,
         begin=warmup_ratio * max_epochs, end=max_epochs, convert_to_iter_based=True),
]
train_cfg = dict(type=TrainLoop, max_epochs=max_epochs)

custom_hooks = []
default_hooks = dict(
    timer=dict(type=IterTimerHook),
    logger=dict(type=LoggerHook, log_metric_by_epoch=False, interval=10),
    param_scheduler=dict(type=ParamSchedulerHook),
    checkpoint=dict(type=CheckpointHook, save_optimizer=False, by_epoch=False,
                    interval=save_steps, max_keep_ckpts=save_total_limit),
    sampler_seed=dict(type=DistSamplerSeedHook))
# TOP-LEVEL key: anything extra in dist_cfg goes verbatim into init_process_group.
find_unused_parameters = True
env_cfg = dict(cudnn_benchmark=False, mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
               dist_cfg=dict(backend='nccl'))
visualizer = None
log_level = 'INFO'
_v2_last = f'{CFV_DATA}/e2w-data/sa2va_stage1_runs/dualfork_v2/last_checkpoint'
load_from = open(_v2_last).read().strip() if __import__('os').path.exists(_v2_last) else None
resume = False
randomness = dict(seed=0, deterministic=False)
log_processor = dict(by_epoch=False)
