import torch

from action_flow_matching import action_flow_endpoint, masked_action_flow_loss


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
