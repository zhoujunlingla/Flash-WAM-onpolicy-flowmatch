"""Consistency / loss training step (StepMixin)."""
import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange

from utils import data_seq_to_patch, logger
from consistency import scalings_for_boundary_conditions
from action_flow_matching import (
    action_flow_endpoint_loss,
    gap_bucket_weights,
    masked_huber_per_sample,
    offline_anchor_element_weights,
    onpolicy_gap,
    reduce_onpolicy_velocity_loss,
    sample_scheduler_sigmas,
    weighted_masked_huber_loss,
)


class StepMixin:
    # ==================================================================
    # Extract video v-prediction from model output → [B, C, F, H, W]
    # ==================================================================
    def _extract_video_v(self, video_pred, ref_shape, batch_size):
        return data_seq_to_patch(
            self.patch_size, video_pred,
            ref_shape[-3], ref_shape[-2], ref_shape[-1],
            batch_size=batch_size,
        )

    # ==================================================================
    # Extract action v-prediction from model output → [B, C, F, N, 1]
    # ==================================================================
    def _extract_action_v(self, action_pred, num_frames):
        return rearrange(action_pred, 'b (f n) c -> b c f n 1', f=num_frames)

    # ==================================================================
    # Consistency function: f(x_t, t) = c_skip * x_t + c_out * pred_x0
    # ==================================================================
    def _consistency_function(self, v_pred, noisy_latent, sigma, sigma_data=None):
        """
        pred_x0 = x_t - sigma * v    (FlowMatch inversion)
        f(x_t, t) = c_skip * x_t + c_out * pred_x0
        """
        if sigma_data is None:
            sigma_data = self.config.sigma_data
        sigma_5d = sigma[None, None, :, None, None].to(v_pred.dtype).to(v_pred.device)
        c_skip, c_out = scalings_for_boundary_conditions(
            sigma_5d, sigma_data=sigma_data)
        pred_x0 = noisy_latent - sigma_5d * v_pred
        return c_skip * noisy_latent + c_out * pred_x0

    def _sample_action_flow_source(self, action_latent, mask):
        sigmas = self.train_scheduler_action.sigmas.to(self.device)
        timesteps_table = self.train_scheduler_action.timesteps.to(self.device)
        ids, sigma_start = sample_scheduler_sigmas(
            sigmas,
            action_latent.shape[0],
            self.config.action_fm_onpolicy_sigma_min,
            self.config.action_fm_onpolicy_sigma_max,
        )
        timesteps = timesteps_table[ids]
        sigma = sigma_start[:, None, None, None, None].to(action_latent)
        noise = torch.randn_like(action_latent)
        noisy_action = ((1 - sigma) * action_latent.detach() + sigma * noise) * mask.float()
        return noisy_action, timesteps, sigma_start

    def _replace_action_source(self, input_dict, action_latent, noisy_action, timesteps):
        action_timesteps = timesteps[:, None].repeat(1, action_latent.shape[2])
        return {
            'latent_dict': {**input_dict['latent_dict']},
            'action_dict': {
                **input_dict['action_dict'],
                'latent': action_latent,
                'noisy_latents': noisy_action,
                'timesteps': action_timesteps,
                'cond_timesteps': torch.zeros_like(action_timesteps),
            },
            'chunk_size': input_dict['chunk_size'],
            'window_size': input_dict['window_size'],
        }

    def _action_fm_onpolicy_loss(
        self,
        input_dict,
        student_x0_proposal,
        actions_mask,
        num_frames,
    ):
        with torch.no_grad():
            action_latent = student_x0_proposal.detach() * actions_mask.float()
            noisy_action, timesteps, sigma_start = self._sample_action_flow_source(
                action_latent, actions_mask)
            fm_input = self._replace_action_source(
                input_dict, action_latent, noisy_action, timesteps)
            _, teacher_action_v_seq = self.teacher(fm_input, train_mode=True)
            teacher_action_v = self._extract_action_v(teacher_action_v_seq, num_frames)

        _, student_action_v_seq = self.student(fm_input, train_mode=True)
        student_action_v = self._extract_action_v(student_action_v_seq, num_frames)
        sigma = sigma_start[:, None, None, None, None].to(student_action_v)
        student_x0 = noisy_action - sigma * student_action_v
        teacher_x0 = noisy_action - sigma * teacher_action_v.detach()
        gap = onpolicy_gap(
            student_x0,
            teacher_x0,
            actions_mask,
            sigma_start,
            self.config.action_fm_onpolicy_sigma_ref,
        )
        bucket_weights, easy_fraction, repair_fraction, hard_fraction = gap_bucket_weights(
            gap,
            self.config.action_fm_onpolicy_gap_low,
            self.config.action_fm_onpolicy_gap_high,
            self.config.action_fm_onpolicy_easy_weight,
            self.config.action_fm_onpolicy_repair_weight,
            self.config.action_fm_onpolicy_hard_weight,
        )
        per_sample_loss = masked_huber_per_sample(
            student_action_v,
            teacher_action_v,
            actions_mask,
            self.config.huber_c,
        )
        raw_loss, weighted_loss = reduce_onpolicy_velocity_loss(
            per_sample_loss,
            bucket_weights,
            self.config.action_fm_onpolicy_weight,
        )
        return {
            "raw_loss": raw_loss,
            "weighted_loss": weighted_loss,
            "gap_mean": gap.mean(),
            "easy_fraction": easy_fraction,
            "repair_fraction": repair_fraction,
            "hard_fraction": hard_fraction,
            "finite_tensors": (
                action_latent,
                noisy_action,
                sigma_start,
                teacher_action_v,
                student_action_v,
                gap,
                bucket_weights,
                raw_loss,
                weighted_loss,
            ),
        }

    def _all_ranks_finite(self, tensors):
        finite = torch.stack([torch.isfinite(tensor).all() for tensor in tensors]).all()
        finite = finite.to(device=self.device, dtype=torch.int32)
        if dist.is_initialized():
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        return bool(finite.item())

    def _offline_action_anchor_loss(
        self,
        noisy_action,
        student_action_v,
        teacher_action_v,
        sigma_start,
        clean_action,
        actions_mask,
    ):
        sigma = sigma_start[None, None, :, None, None].to(student_action_v)
        student_x0 = noisy_action - sigma * student_action_v
        teacher_x0 = noisy_action - sigma * teacher_action_v.detach()
        weights = offline_anchor_element_weights(clean_action, actions_mask)
        return weighted_masked_huber_loss(
            student_x0,
            teacher_x0,
            weights,
            self.config.huber_c,
        )

    # ==================================================================
    # One training step
    # ==================================================================
    def _train_step(self, batch, batch_idx):
        batch = self.convert_input_format(batch)

        B = batch['latents'].shape[0]
        ref_shape = batch['latents'].shape     # [B, C, F, H, W]
        num_frames = ref_shape[2]
        actions_mask = batch.get('actions_mask')

        # ---- 1. Prepare input_dict (identical to native training) ----
        input_dict = self._prepare_input_dict(batch)

        # ---- 2. Compute sigma_start and sigma_end for LCM (video) ----
        video_timesteps = input_dict['latent_dict']['timesteps'][0]  # [F]
        sched_ts = self.train_scheduler_latent.timesteps  # [1000]
        video_ts_ids = torch.argmin(
            (sched_ts[:, None] - video_timesteps.cpu()).abs(), dim=0)  # [F]

        sigma_start = self.train_scheduler_latent.sigmas[video_ts_ids].to(self.device)
        end_ids = (video_ts_ids + self.k).clamp(max=self.config.num_train_timesteps - 1)
        sigma_end = self.train_scheduler_latent.sigmas[end_ids].to(self.device)
        timesteps_end = self.train_scheduler_latent.timesteps[end_ids].to(self.device)

        # ---- 2b. Compute sigma pairs for actions ----
        if self.distill_action:
            action_timesteps = input_dict['action_dict']['timesteps'][0]  # [F]
            sched_ts_a = self.train_scheduler_action.timesteps
            action_ts_ids = torch.argmin(
                (sched_ts_a[:, None] - action_timesteps.cpu()).abs(), dim=0)

            sigma_start_action = self.train_scheduler_action.sigmas[action_ts_ids].to(self.device)
            end_ids_action = (action_ts_ids + self.k_action).clamp(
                max=self.config.num_train_timesteps - 1)
            sigma_end_action = self.train_scheduler_action.sigmas[end_ids_action].to(self.device)
            timesteps_end_action = self.train_scheduler_action.timesteps[end_ids_action].to(self.device)

        # ---- 3. Teacher CFG Euler step ----
        cfg_scale = self.config.cfg_min + torch.rand(1).item() * (
            self.config.cfg_max - self.config.cfg_min)

        with torch.no_grad():
            # Conditioned forward
            video_v_cond, action_v_cond = self.teacher(input_dict, train_mode=True)

            # Unconditioned forward (replace text_emb with empty)
            B_emb = input_dict['latent_dict']['text_emb'].shape[0]
            empty_emb = self.empty_emb.expand(B_emb, -1, -1)
            input_dict_uncond = {
                'latent_dict': {**input_dict['latent_dict'], 'text_emb': empty_emb},
                'action_dict': {**input_dict['action_dict'], 'text_emb': empty_emb},
                'chunk_size': input_dict['chunk_size'],
                'window_size': input_dict['window_size'],
            }
            video_v_uncond, _ = self.teacher(input_dict_uncond, train_mode=True)

            # CFG combination (video only — action_guidance_scale=1, no CFG)
            video_v_cfg = video_v_uncond + cfg_scale * (video_v_cond - video_v_uncond)

            # Video Euler step → x_prev
            video_v_cfg_5d = self._extract_video_v(video_v_cfg, ref_shape, B)
            sigma_s = sigma_start[None, None, :, None, None].to(video_v_cfg_5d)
            sigma_e = sigma_end[None, None, :, None, None].to(video_v_cfg_5d)
            x_prev = input_dict['latent_dict']['noisy_latents'] + \
                     video_v_cfg_5d * (sigma_e - sigma_s)

            # Action Euler step → x_prev_action
            if self.distill_action:
                action_v_5d = self._extract_action_v(action_v_cond, num_frames)
                sigma_s_a = sigma_start_action[None, None, :, None, None].to(action_v_5d)
                sigma_e_a = sigma_end_action[None, None, :, None, None].to(action_v_5d)
                x_prev_action = input_dict['action_dict']['noisy_latents'] + \
                                action_v_5d * (sigma_e_a - sigma_s_a)

        # ---- 4. Online student consistency prediction at sigma_start ----
        should_sync = (batch_idx + 1) % self.gradient_accumulation_steps == 0
        if not should_sync:
            self.student.set_requires_gradient_sync(False)
        else:
            self.student.set_requires_gradient_sync(True)

        student_video_v_seq, student_action_v_seq = self.student(input_dict, train_mode=True)

        # ---- 4a. Video consistency prediction ----
        if self.distill_video:
            student_video_v = self._extract_video_v(student_video_v_seq, ref_shape, B)
            student_video_pred = self._consistency_function(
                student_video_v,
                input_dict['latent_dict']['noisy_latents'],
                sigma_start,
            )

        # ---- 4b. Action prediction ----
        if self.distill_action:
            student_action_v = self._extract_action_v(student_action_v_seq, num_frames)
            sigma_s_a_5d = sigma_start_action[None, None, :, None, None].to(student_action_v)
            if self.action_distill_mode == "x0":
                # Action consistency function: f = x_σ - σ · v
                student_action_pred = input_dict['action_dict']['noisy_latents'] - \
                                      sigma_s_a_5d * student_action_v
            else:
                student_action_pred = self._consistency_function(
                    student_action_v,
                    input_dict['action_dict']['noisy_latents'],
                    sigma_start_action,
                )

        # ---- 5. Target student prediction at sigma_end on x_prev ----
        input_dict_end = {
            'latent_dict': {
                **input_dict['latent_dict'],
                'noisy_latents': x_prev.detach(),
                'timesteps': timesteps_end[None].repeat(B, 1),
            },
            'action_dict': {**input_dict['action_dict']},
            'chunk_size': input_dict['chunk_size'],
            'window_size': input_dict['window_size'],
        }
        if self.distill_action:
            input_dict_end['action_dict'] = {
                **input_dict['action_dict'],
                'noisy_latents': x_prev_action.detach(),
                'timesteps': timesteps_end_action[None].repeat(B, 1),
            }

        with torch.no_grad():
            target_video_v_seq, target_action_v_seq = self.target_student(
                input_dict_end, train_mode=True)

            if self.distill_video:
                target_video_v = self._extract_video_v(target_video_v_seq, ref_shape, B)
                target_video_pred = self._consistency_function(
                    target_video_v, x_prev, sigma_end,
                )

            if self.distill_action:
                target_action_v = self._extract_action_v(target_action_v_seq, num_frames)
                if self.action_distill_mode == "x0":
                    sigma_e_a_5d = sigma_end_action[None, None, :, None, None].to(target_action_v)
                    target_action_pred = x_prev_action - sigma_e_a_5d * target_action_v
                else:
                    target_action_pred = self._consistency_function(
                        target_action_v, x_prev_action, sigma_end_action,
                    )

        # ---- 6. Loss ----
        video_loss = torch.tensor(0.0, device=self.device)
        if self.distill_video:
            if self.config.loss_type == "huber":
                c = self.config.huber_c
                video_diff = student_video_pred.float() - target_video_pred.detach().float()
                video_loss = torch.mean(torch.sqrt(video_diff ** 2 + c ** 2) - c)
            else:
                video_loss = F.mse_loss(
                    student_video_pred.float(), target_video_pred.detach().float())

        action_loss = torch.tensor(0.0, device=self.device)
        if self.distill_action:
            mask = actions_mask.float()
            if self.config.loss_type == "huber":
                c = self.config.huber_c
                action_diff = (student_action_pred.float() * mask) - \
                              (target_action_pred.detach().float() * mask)
                action_loss = (torch.sqrt(action_diff ** 2 + c ** 2) - c).sum() / \
                              mask.sum().clamp(min=1)
            else:
                action_diff = (student_action_pred.float() * mask) - \
                              (target_action_pred.detach().float() * mask)
                action_loss = (action_diff ** 2).sum() / mask.sum().clamp(min=1)

        # ---- 6b. Action-aware regularizer (native flow matching MSE) ----
        action_aware_loss = torch.tensor(0.0, device=self.device)
        if self.action_aware:
            student_action_v = self._extract_action_v(student_action_v_seq, num_frames)
            action_targets = input_dict['action_dict']['targets']
            mask = actions_mask.float()
            aa_diff = (student_action_v.float() - action_targets.float().detach()) * mask
            action_aware_loss = (aa_diff ** 2).sum() / mask.sum().clamp(min=1)

        # ---- 6c. Action flow matching on data-noised sources (zero extra forward) ----
        action_fm_data_loss = torch.tensor(0.0, device=self.device)
        if self.distill_action and getattr(self.config, 'action_fm_data_weight', 0.0) > 0:
            action_fm_data_loss = action_flow_endpoint_loss(
                input_dict['action_dict']['noisy_latents'],
                student_action_v,
                action_v_5d,
                sigma_start_action,
                sigma_end_action,
                actions_mask,
                self.config.loss_type,
                self.config.huber_c,
            )

        # ---- 6d. Offline x0 manifold anchor (reuses the main forward) ----
        action_fm_anchor_loss = torch.tensor(0.0, device=self.device)
        anchor_weight = getattr(self.config, 'action_fm_anchor_weight', 0.0)
        v2_warmup = int(getattr(self.config, 'action_fm_onpolicy_warmup', 1000))
        if self.distill_action and anchor_weight > 0 and self.step >= v2_warmup:
            action_fm_anchor_loss = self._offline_action_anchor_loss(
                input_dict['action_dict']['noisy_latents'],
                student_action_v,
                action_v_5d,
                sigma_start_action,
                input_dict['action_dict']['latent'],
                actions_mask,
            )

        loss = video_loss + self.config.action_loss_weight * action_loss \
               + getattr(self.config, 'action_aware_weight', 0.0) * action_aware_loss \
               + getattr(self.config, 'action_fm_data_weight', 0.0) * action_fm_data_loss \
               + anchor_weight * action_fm_anchor_loss

        loss = loss / self.gradient_accumulation_steps
        main_loss_finite = bool(torch.isfinite(loss).item())
        if not main_loss_finite:
            if self.config.rank == 0:
                logger.warning(f"[step {self.step}] NaN/Inf loss, skipping")
            loss = torch.zeros(1, device=self.device, requires_grad=True)

        loss.backward()
        total_backward_loss = loss.detach()
        anchor_backward_loss = (
            anchor_weight * action_fm_anchor_loss.detach() /
            self.gradient_accumulation_steps
            if main_loss_finite else torch.tensor(0.0, device=self.device)
        )

        # ---- 6e. Low-frequency on-policy direct velocity matching ----
        action_fm_velocity_raw_loss = torch.tensor(0.0, device=self.device)
        action_fm_velocity_weighted_loss = torch.tensor(0.0, device=self.device)
        action_fm_gap_mean = torch.tensor(0.0, device=self.device)
        action_fm_easy_fraction = torch.tensor(0.0, device=self.device)
        action_fm_repair_fraction = torch.tensor(0.0, device=self.device)
        action_fm_hard_fraction = torch.tensor(0.0, device=self.device)
        op_weight = getattr(self.config, 'action_fm_onpolicy_weight', 0.0)
        op_every = max(int(getattr(self.config, 'action_fm_onpolicy_every', 8)), 1)
        if (
            self.distill_action
            and op_weight > 0
            and should_sync
            and self.step >= v2_warmup
            and self.step % op_every == 0
        ):
            student_x0_proposal = (
                input_dict['action_dict']['noisy_latents'] -
                sigma_s_a_5d * student_action_v.detach()
            ).detach()
            onpolicy = self._action_fm_onpolicy_loss(
                input_dict, student_x0_proposal, actions_mask, num_frames)
            if self._all_ranks_finite(onpolicy["finite_tensors"]):
                onpolicy["weighted_loss"].backward()
                action_fm_velocity_raw_loss = onpolicy["raw_loss"].detach()
                action_fm_velocity_weighted_loss = onpolicy["weighted_loss"].detach()
                action_fm_gap_mean = onpolicy["gap_mean"].detach()
                action_fm_easy_fraction = onpolicy["easy_fraction"]
                action_fm_repair_fraction = onpolicy["repair_fraction"]
                action_fm_hard_fraction = onpolicy["hard_fraction"]
                total_backward_loss = (
                    total_backward_loss + action_fm_velocity_weighted_loss)
            elif self.config.rank == 0:
                logger.warning(
                    f"[step {self.step}] non-finite on-policy state on at least one rank, "
                    "skipping on-policy backward")

        return {
            "loss": total_backward_loss,
            "video_loss": video_loss.detach(),
            "action_loss": action_loss.detach() if self.distill_action else action_loss,
            "action_aware_loss": action_aware_loss.detach() if self.action_aware else action_aware_loss,
            "action_fm_data_loss": action_fm_data_loss.detach(),
            "action_fm_anchor_loss": anchor_backward_loss,
            "action_fm_velocity_raw_loss": action_fm_velocity_raw_loss,
            "action_fm_velocity_weighted_loss": action_fm_velocity_weighted_loss,
            "action_fm_gap_mean": action_fm_gap_mean,
            "action_fm_easy_fraction": action_fm_easy_fraction,
            "action_fm_repair_fraction": action_fm_repair_fraction,
            "action_fm_hard_fraction": action_fm_hard_fraction,
            "should_sync": should_sync,
        }
