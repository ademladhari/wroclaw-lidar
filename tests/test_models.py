import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("kind", ["randlanet", "pointnet2"])
def test_model_training_and_evaluation(kind: str) -> None:
    from wroclaw_lidar.models.pointnet2 import PointNet2
    from wroclaw_lidar.models.randlanet import RandLANet

    torch.manual_seed(12)
    torch.set_num_threads(2)
    model = RandLANet() if kind == "randlanet" else PointNet2()
    xyz = torch.randn(2, 128, 3)
    x = torch.randn(2, 128, 7)
    pred = model(xyz, x)
    assert pred.shape == (2, 128, 5)
    assert torch.isfinite(pred).all()
    pred.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    with torch.no_grad():
        expected = model(xyz, x)
        x[1] += 12
        torch.testing.assert_close(expected[0], model(xyz, x)[0])
