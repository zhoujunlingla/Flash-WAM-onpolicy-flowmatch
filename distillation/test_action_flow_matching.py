import torch

from action_flow_matching import (
    action_flow_endpoint,
    gap_bucket_weights,
    masked_action_flow_loss,
    masked_huber_per_sample,
    offline_anchor_element_weights,
    onpolicy_gap,
    reduce_onpolicy_velocity_loss,
    sample_scheduler_sigmas,
)


def test_action_flow_endpoint_uses_sigma_delta():
    noisy = torch.zeros(1, 1, 2, 1, 1)
    velocity = torch.ones_like(noisy)
    sigma_start = torch.tensor([1.0, 0.5])
    sigma_end = torch.tensor([0.5, 0.0])

    endpoint = action_flow_endpoint(noisy, velocity, sigma_start, sigma_end)

    expected = torch.tensor([[[[[-0.5]], [[-0.5]]]]])
    assert torch.allclose(endpoint, expected)


def test_masked_action_flow_loss_ignores_masked_actions():
    pred = torch.tensor([[[[[2.0], [100.0]]]]])
    target = torch.tensor([[[[[1.0], [0.0]]]]])
    mask = torch.tensor([[[[[1.0], [0.0]]]]])

    loss = masked_action_flow_loss(pred, target, mask, loss_type="l2", huber_c=0.001)

    assert torch.allclose(loss, torch.tensor(1.0))


def test_onpolicy_sigmas_come_from_scheduler_range():
    sigmas = torch.tensor([0.9, 0.5, 0.25, 0.05, 0.049])
    generator = torch.Generator().manual_seed(0)

    ids, sampled = sample_scheduler_sigmas(
        sigmas, 128, sigma_min=0.05, sigma_max=0.5, generator=generator)

    assert torch.all((sampled >= 0.05) & (sampled <= 0.5))
    assert torch.equal(sampled, sigmas[ids])


def test_b1_gap_buckets_do_not_need_batch_normalization():
    cases = [
        (0.04, 0.25, (1.0, 0.0, 0.0)),
        (0.20, 1.5, (0.0, 1.0, 0.0)),
        (0.36, 0.0, (0.0, 0.0, 1.0)),
    ]

    for gap_value, expected_weight, expected_fractions in cases:
        weights, easy, repair, hard = gap_bucket_weights(torch.tensor([gap_value]))
        assert weights.item() == expected_weight
        assert (easy.item(), repair.item(), hard.item()) == expected_fractions
        assert not weights.requires_grad


def test_sigma_ref_gap_is_invariant_to_start_sigma():
    sigma_start = torch.tensor([0.1, 0.5])
    mask = torch.ones(2, 1, 1, 1, 1)
    teacher_x0 = torch.zeros_like(mask)
    student_x0 = sigma_start[:, None, None, None, None] * 0.4

    gap = onpolicy_gap(
        student_x0, teacher_x0, mask, sigma_start, sigma_ref=0.25)

    assert torch.allclose(gap, torch.tensor([0.1, 0.1]))
    assert not gap.requires_grad


def test_offline_anchor_weights_padding_gripper_tail_and_contact():
    clean = torch.zeros(1, 30, 1, 8, 1)
    mask = torch.ones_like(clean, dtype=torch.bool)
    clean[:, 28, :, 4:] = 1.0
    mask[:, 5, :, 3] = False

    weights = offline_anchor_element_weights(clean, mask)

    assert weights[0, 0, 0, 0, 0] == 1
    assert weights[0, 0, 0, 2, 0] == 2
    assert weights[0, 0, 0, 6, 0] == 2
    assert weights[0, 0, 0, 7, 0] == 2
    assert weights[0, 28, 0, 0, 0] == 3
    assert weights[0, 29, 0, 7, 0] == 3
    assert weights[0, 5, 0, 3, 0] == 0
    assert not weights.requires_grad


def test_direct_velocity_huber_is_masked_per_sample():
    student_v = torch.tensor([[[[[2.0], [100.0]]]]])
    teacher_v = torch.tensor([[[[[1.0], [0.0]]]]])
    mask = torch.tensor([[[[[1.0], [0.0]]]]])

    loss = masked_huber_per_sample(student_v, teacher_v, mask, huber_c=0.001)

    assert torch.allclose(loss, torch.sqrt(torch.tensor([1.000001])) - 0.001)


def test_weighted_onpolicy_loss_is_not_divided_by_accumulation():
    raw, weighted = reduce_onpolicy_velocity_loss(
        torch.tensor([2.0]), torch.tensor([1.5]), loss_weight=0.4)

    assert raw.item() == 2.0
    assert torch.allclose(weighted, torch.tensor(1.2))
    assert not torch.allclose(weighted, torch.tensor(1.2 / 8))
