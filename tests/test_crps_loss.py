"""Tests unitarios que verifican propiedades matemáticas de afCRPS y pérdida multiescala."""

import torch

from precipscaler.losses.crps import MultiscaleTrajectoryCRPSLoss, almost_fair_crps


def test_single_member_equals_mae() -> None:
    """Con M=1 miembro, el CRPS debe coincidir exactamente con el MAE."""
    ens = torch.tensor([[[1.0, 5.0]], [[3.0, 2.0]]])  # (B=2, M=1, W=2)
    target = torch.tensor([[[2.0, 1.0]], [[3.0, 6.0]]])
    loss = almost_fair_crps(ens, target, alpha=0.95)
    expected = torch.abs(ens - target).mean()
    assert torch.isclose(loss, expected, atol=1e-6)


def test_strict_propriety_two_point_example() -> None:
    """Comprueba el ejemplo numérico exacto (realidad {6, 14} mm/h con prob 0.5)."""
    torch.manual_seed(42)
    n_samples = 40_000
    # Realidad: 50% 6 mm/h, 50% 14 mm/h
    target = torch.where(torch.rand(n_samples, 1) < 0.5, 6.0, 14.0)

    # Modelo A: colapsado en la media (10, 10) -> esperado ~4.0
    ens_collapsed = torch.full((n_samples, 2), 10.0)
    # Modelo B: sobredisperso {0, 20} -> esperado ~5.0
    ens_wide = torch.where(torch.rand(n_samples, 2) < 0.5, 0.0, 20.0)
    # Modelo C: distribución verdadera {6, 14} -> mínimo esperado ~2.0
    ens_true = torch.where(torch.rand(n_samples, 2) < 0.5, 6.0, 14.0)

    score_a = almost_fair_crps(ens_collapsed, target, alpha=1.0).item()
    score_b = almost_fair_crps(ens_wide, target, alpha=1.0).item()
    score_c = almost_fair_crps(ens_true, target, alpha=1.0).item()

    assert abs(score_a - 4.0) < 0.1
    assert abs(score_b - 5.0) < 0.1
    assert abs(score_c - 2.0) < 0.1
    assert score_c < score_a < score_b


def test_fair_crps_unbiased_across_ensemble_size() -> None:
    """El Fair CRPS (alpha=1.0) no debe depender sistemáticamente de M."""
    torch.manual_seed(0)
    n_samples = 50_000
    target = torch.randn(n_samples, 1)
    ens_m2 = torch.randn(n_samples, 2)
    ens_m16 = torch.randn(n_samples, 16)

    score_m2 = almost_fair_crps(ens_m2, target, alpha=1.0).item()
    score_m16 = almost_fair_crps(ens_m16, target, alpha=1.0).item()
    assert abs(score_m2 - score_m16) < 0.02


def test_mask_ignores_nans_and_out_of_radar_pixels() -> None:
    """Celdas fuera de la máscara radar (aunque contengan NaN) no deben afectar pérdida ni gradiente."""
    ens = torch.ones((2, 4, 6, 8, 8), requires_grad=True)
    target = torch.zeros((2, 1, 6, 8, 8))
    mask = torch.ones((2, 8, 8), dtype=torch.bool)

    # Simulamos esquinas fuera del alcance de RADOLAN con NaN en el target
    mask[:, 0, 0] = False
    target[:, :, :, 0, 0] = float("nan")

    loss_fn = MultiscaleTrajectoryCRPSLoss(pool_scales=(2, 4))
    out = loss_fn(ens, target, mask=mask)
    assert torch.isfinite(out["total"])

    out["total"].backward()
    assert ens.grad is not None
    assert torch.isfinite(ens.grad).all()
    # El píxel enmascarado (0,0) no debe recibir gradiente
    assert torch.all(ens.grad[:, :, :, 0, 0] == 0.0)


def test_multiscale_trajectory_loss_backward() -> None:
    """Verifica el paso forward y backward completo sobre tensores 5D (B, M, T, H, W)."""
    torch.manual_seed(7)
    ens = torch.rand((2, 4, 6, 16, 16), requires_grad=True)
    target = torch.rand((2, 1, 6, 16, 16))

    loss_fn = MultiscaleTrajectoryCRPSLoss(pool_scales=(2, 4, 8), accum_hours=6)
    losses = loss_fn(ens, target)

    expected_keys = {"total", "pixel", "log_pixel", "multiscale", "accum", "delta_t"}
    assert set(losses.keys()) == expected_keys
    for name, val in losses.items():
        assert torch.isfinite(val), f"La componente {name} no es finita"

    losses["total"].backward()
    assert ens.grad is not None
    assert ens.grad.abs().sum() > 0.0
