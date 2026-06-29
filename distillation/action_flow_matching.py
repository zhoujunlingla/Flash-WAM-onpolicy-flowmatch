import torch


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
