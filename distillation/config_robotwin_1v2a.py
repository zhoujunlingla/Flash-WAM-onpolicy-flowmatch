from copy import deepcopy
import os

from config import cfg as base_cfg


cfg = deepcopy(base_cfg)

cfg.__name__ = "Flash-WAM RoboTwin: video 1 step, action 2 steps"

cfg.distill_mode = os.environ.get("DISTILL_MODE", "flashwam")
cfg.distill_video = True
cfg.distill_action = True
cfg.action_aware = True

cfg.num_ddim_timesteps = 1
cfg.num_ddim_timesteps_action = 2

cfg.action_distill_mode = "x0"
cfg.action_loss_weight = 1.0
cfg.action_aware_weight = 0.01

cfg.snr_shift = 5.0
cfg.action_snr_shift = 1.0
cfg.num_train_timesteps = 1000

cfg.ema_decay = 0.995
cfg.loss_type = "huber"
cfg.huber_c = 0.001
cfg.sigma_data = 0.5
cfg.cfg_min = 2.0
cfg.cfg_max = 10.0

cfg.learning_rate = 5e-6
cfg.beta1 = 0.9
cfg.beta2 = 0.999
cfg.weight_decay = 0.0
cfg.max_grad_norm = 2.0
cfg.warmup_steps = 100
cfg.max_train_steps = int(os.environ.get("MAX_TRAIN_STEPS", "2000"))

cfg.batch_size = 1
cfg.gradient_accumulation_steps = 8
cfg.load_worker = 0
cfg.noisy_cond_prob = 0.0
cfg.cfg_prob = 0.0

# OnPolicy v2 experiment: steps 0..999 are official-only; v2 starts at step 1000.
cfg.action_fm_data_weight = 0.0
cfg.action_fm_onpolicy_weight = 0.02
cfg.action_fm_onpolicy_warmup = 1000
cfg.action_fm_onpolicy_every = 8
cfg.action_fm_onpolicy_sigma_min = 0.05
cfg.action_fm_onpolicy_sigma_max = 0.5
cfg.action_fm_onpolicy_sigma_ref = 0.25
cfg.action_fm_onpolicy_gap_low = 0.05
cfg.action_fm_onpolicy_gap_high = 0.35
cfg.action_fm_onpolicy_easy_weight = 0.25
cfg.action_fm_onpolicy_repair_weight = 1.5
cfg.action_fm_onpolicy_hard_weight = 0.0
cfg.action_fm_anchor_weight = 0.02

cfg.save_interval = int(os.environ.get("SAVE_INTERVAL", "500"))
cfg.gc_interval = 50
cfg.enable_wandb = os.environ.get("ENABLE_WANDB", "1").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
cfg.wandb_project = os.environ.get("WANDB_PROJECT", "wam-speedup")
cfg.wandb_entity = os.environ.get("WANDB_ENTITY", None)
cfg.wandb_run_name = os.environ.get("WANDB_NAME", None)
cfg.seed = 42
