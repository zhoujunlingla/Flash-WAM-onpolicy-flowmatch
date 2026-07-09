import torch
import torch.nn.functional as F


def action_flow_endpoint(noisy_action, action_v, sigma_start, sigma_end):
    delta = (sigma_end - sigma_start)[None, None, :, None, None].to(action_v)
    return noisy_action + delta * action_v


def masked_action_flow_loss(pred, target, mask, loss_type="huber", huber_c=0.001):
    mask = mask.float().to(pred.device)
    diff = (pred.float() - target.detach().float()) * mask
    denom = mask.sum().clamp(min=1)
    if loss_type == "huber":
        return (torch.sqrt(diff ** 2 + huber_c ** 2) - huber_c).sum() / denom
    return (diff ** 2).sum() / denom


def sample_scheduler_sigmas(sigmas, batch_size, sigma_min, sigma_max, generator=None):
    valid_ids = torch.nonzero(
        (sigmas >= sigma_min) & (sigmas <= sigma_max), as_tuple=False).flatten()
    if valid_ids.numel() == 0:
        raise ValueError(f"scheduler has no sigma in [{sigma_min}, {sigma_max}]")
    sampled = torch.randint(
        valid_ids.numel(), (batch_size,), device=sigmas.device, generator=generator)
    ids = valid_ids[sampled]
    return ids, sigmas[ids]


def masked_huber_per_sample(pred, target, mask, huber_c=0.001):
    mask = mask.detach().float().to(pred.device)
    diff = pred.float() - target.detach().float()
    reduce_dims = tuple(range(1, diff.ndim))
    element_loss = torch.sqrt(diff.square() + huber_c ** 2) - huber_c
    return (element_loss * mask).sum(reduce_dims) / mask.sum(reduce_dims).clamp(min=1)


def onpolicy_gap(student_x0, teacher_x0, mask, sigma_start, sigma_ref=0.25):
    mask = mask.detach().float().to(student_x0.device)
    diff = student_x0.float() - teacher_x0.detach().float()
    reduce_dims = tuple(range(1, diff.ndim))
    rms = torch.sqrt(
        (diff.square() * mask).sum(reduce_dims) /
        mask.sum(reduce_dims).clamp(min=1))
    return (rms * sigma_ref / sigma_start.float()).detach()


def gap_bucket_weights(
    gap,
    low=0.05,
    high=0.35,
    easy_weight=0.25,
    repair_weight=1.5,
    hard_weight=0.0,
):
    gap = gap.detach()
    easy = gap < low
    hard = gap > high
    repair = ~(easy | hard)
    weights = torch.where(
        easy,
        torch.as_tensor(easy_weight, device=gap.device, dtype=gap.dtype),
        torch.where(
            repair,
            torch.as_tensor(repair_weight, device=gap.device, dtype=gap.dtype),
            torch.as_tensor(hard_weight, device=gap.device, dtype=gap.dtype),
        ),
    )
    return (
        weights.detach(),
        easy.float().mean().detach(),
        repair.float().mean().detach(),
        hard.float().mean().detach(),
    )


def reduce_onpolicy_velocity_loss(per_sample_loss, bucket_weights, loss_weight=1.0):
    raw = per_sample_loss.mean()
    weighted = loss_weight * (per_sample_loss * bucket_weights.detach()).mean()
    return raw, weighted


@torch.no_grad()
def offline_anchor_element_weights(
    clean_action,
    mask,
    gripper_channels=(28, 29),
    transition_threshold=0.5,
):
    clean = clean_action.detach().float().flatten(2)
    valid = mask.detach().bool().flatten(2)
    weights = valid.float()
    gripper_channels = tuple(channel for channel in gripper_channels
                             if channel < clean.shape[1])

    if gripper_channels:
        weights[:, gripper_channels] = torch.maximum(
            weights[:, gripper_channels],
            3.0 * valid[:, gripper_channels].float(),
        )

    time_steps = clean.shape[-1]
    tail_start = time_steps - (time_steps + 3) // 4
    weights[:, :, tail_start:] = torch.maximum(
        weights[:, :, tail_start:],
        2.0 * valid[:, :, tail_start:].float(),
    )

    if gripper_channels and time_steps > 1:
        gripper = clean[:, gripper_channels]
        gripper_valid = valid[:, gripper_channels]
        transitions = (
            (gripper[:, :, 1:] - gripper[:, :, :-1]).abs() > transition_threshold
        ) & gripper_valid[:, :, 1:] & gripper_valid[:, :, :-1]
        transition_steps = torch.zeros(
            clean.shape[0], time_steps, device=clean.device, dtype=clean.dtype)
        transition_steps[:, 1:] = transitions.any(dim=1).to(clean.dtype)
        contact_window = F.max_pool1d(
            transition_steps[:, None], kernel_size=5, stride=1, padding=2).bool()
        weights = torch.maximum(
            weights,
            2.0 * valid.float() * contact_window,
        )

    return weights.reshape_as(mask).detach()


def weighted_masked_huber_loss(pred, target, weights, huber_c=0.001):
    weights = weights.detach().float().to(pred.device)
    diff = pred.float() - target.detach().float()
    element_loss = torch.sqrt(diff.square() + huber_c ** 2) - huber_c
    return (element_loss * weights).sum() / (weights > 0).sum().clamp(min=1)


def action_flow_endpoint_loss(
    noisy_action,
    student_action_v,
    teacher_action_v,
    sigma_start,
    sigma_end,
    mask,
    loss_type="huber",
    huber_c=0.001,
):
    pred = action_flow_endpoint(noisy_action, student_action_v, sigma_start, sigma_end)
    target = action_flow_endpoint(noisy_action, teacher_action_v.detach(), sigma_start, sigma_end)
    return masked_action_flow_loss(pred, target, mask, loss_type, huber_c)
