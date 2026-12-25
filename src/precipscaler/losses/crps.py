"""Implementación de Almost-Fair CRPS (afCRPS) y pérdida espacio-temporal multiescala.

Referencias principales:
- Lang et al. (2024), AIFS-CRPS (arXiv:2412.15832): formulación de afCRPS.
- Ingstad et al. (2026), HourGlass (arXiv:2607.11457): CRPS en trayectorias horarias.
- Scharfmann (2026), france-precipitation-downscaler: CRPS multiescala + acumulado 6 h + Δt.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def log1p_precip(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Transformación estabilizadora de varianza log(1 + max(x, 0) / scale).

    La precipitación horaria tiene muchos ceros y una cola derecha muy larga
    (desde 0.1 mm/h hasta >50 mm/h). Comprimir los valores altos con log1p evita
    que unos pocos aguaceros extremos dominen por completo los gradientes.
    """
    return torch.log1p(torch.clamp(x, min=0.0) / scale)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Calcula la media respetando una máscara booleana o [0, 1] (útil para RADOLAN)."""
    if mask is None:
        return values.mean()
    # Expandimos la máscara al tamaño de `values` mediante broadcasting tipo NumPy.
    mask_f = mask.to(dtype=values.dtype, device=values.device)
    if mask_f.shape != values.shape:
        mask_f = mask_f.expand_as(values)
    # Reemplazamos posibles NaNs fuera de la máscara antes de multiplicar por 0.
    safe_values = torch.where(mask_f > 0, values, torch.zeros_like(values))
    denom = mask_f.sum().clamp(min=1.0)
    return (safe_values * mask_f).sum() / denom


def almost_fair_crps(
    ens: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.95,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Calcula el Almost-Fair CRPS (afCRPS) para un ensamble de M miembros.

    Fórmula en cada píxel y paso temporal:
        afCRPS = (1 / M) * sum_m |y_hat^(m) - y|
                 - [alpha / (2 * M * (M - 1)) + (1 - alpha) / (2 * M^2)]
                   * sum_m sum_k |y_hat^(m) - y_hat^(k)|

    Parámetros
    ----------
    ens : torch.Tensor
        Predicciones del ensamble con forma `(B, M, ...)` donde `B` es el tamaño
        del lote (batch) y `M` es el número de miembros generados con distinto ruido z.
    target : torch.Tensor
        Observación real con forma `(B, 1, ...)` o `(B, ...)`.
    alpha : float, por defecto 0.95
        Peso del término Fair CRPS frente al CRPS estándar:
        - `alpha = 1.0`: Fair CRPS puro (insesgado para cualquier M >= 2).
        - `alpha = 0.95`: Almost-Fair CRPS (Lang et al., 2024), más estable en GPU con M pequeño.
        - `alpha = 0.0`: CRPS empírico estándar (sesgado hacia menor dispersión si M es pequeño).
    mask : torch.Tensor | None, opcional
        Máscara de píxeles válidos (1/True dentro del alcance radar RADOLAN, 0/False fuera).
        Debe ser compatible por broadcasting con `(B, ...)` (sin el eje M).

    Retorna
    -------
    torch.Tensor
        Escalar con el afCRPS medio sobre el batch y las celdas válidas.
    """
    if ens.ndim < 2:
        raise ValueError(f"Se esperaba `ens` con al menos 2 dimensiones (B, M, ...), recibido {ens.shape}")

    if target.ndim == ens.ndim - 1:
        target = target.unsqueeze(1)
    elif target.ndim != ens.ndim or target.shape[1] != 1:
        raise ValueError(
            f"`target` debe tener forma (B, 1, ...) o (B, ...), recibido {target.shape} para ens {ens.shape}"
        )

    num_members = ens.shape[1]

    # Limpiamos posibles NaNs en `target` fuera de la máscara para que no contaminen gradientes.
    if mask is not None:
        target_mask = mask.unsqueeze(1) if mask.ndim == ens.ndim - 1 else mask
        target = torch.where(target_mask > 0, target, torch.zeros_like(target))

    # 1. Término de fidelidad (error absoluto medio de cada miembro frente a la realidad)
    # Forma resultante: (B, ...)
    mae_term = torch.abs(ens - target).mean(dim=1)

    # Si solo hay 1 miembro (baseline determinista), el CRPS se reduce exactamente a MAE.
    if num_members == 1:
        return _masked_mean(mae_term, mask)

    # 2. Término de dispersión por pares entre los M miembros: |y^(m) - y^(k)|
    # Broadcasting: (B, M, 1, ...) - (B, 1, M, ...) -> (B, M, M, ...)
    pairwise_sum = torch.abs(ens.unsqueeze(2) - ens.unsqueeze(1)).sum(dim=(1, 2))

    fair_spread = pairwise_sum / (2.0 * num_members * (num_members - 1))
    biased_spread = pairwise_sum / (2.0 * num_members * num_members)
    spread_term = alpha * fair_spread + (1.0 - alpha) * biased_spread

    crps_map = mae_term - spread_term
    return _masked_mean(crps_map, mask)


def _masked_avg_pool2d(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    kernel_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Promedia bloques espaciales `kernel_size x kernel_size` manejando máscaras RADOLAN.

    `x` tiene forma `(B, M, T, H, W)` y `mask` (opcional) `(B, 1, H, W)` o `(B, T, H, W)`.
    """
    B, M, T, H, W = x.shape
    x_2d = x.reshape(B * M * T, 1, H, W)

    if mask is None:
        pooled = F.avg_pool2d(x_2d, kernel_size=kernel_size, stride=kernel_size)
        Hp, Wp = pooled.shape[-2], pooled.shape[-1]
        return pooled.reshape(B, M, T, Hp, Wp), None

    # Expandimos máscara a (B, T, H, W) y luego a (B, M, T, H, W)
    m = mask.to(dtype=x.dtype, device=x.device)
    if m.ndim == 3:  # (B, H, W)
        m = m.unsqueeze(1)
    if m.shape[1] == 1 and T > 1:
        m = m.expand(B, T, H, W)
    m_full = m.unsqueeze(1).expand(B, M, T, H, W).reshape(B * M * T, 1, H, W)

    x_zeroed = torch.where(m_full > 0, x_2d, torch.zeros_like(x_2d))
    num = F.avg_pool2d(x_zeroed * m_full, kernel_size=kernel_size, stride=kernel_size)
    den = F.avg_pool2d(m_full, kernel_size=kernel_size, stride=kernel_size)
    pooled = num / den.clamp(min=1e-6)
    Hp, Wp = pooled.shape[-2], pooled.shape[-1]

    # Una celda agregada es válida si al menos el 50% de sus subpíxeles tenían cobertura radar.
    m_2d = m.reshape(B * T, 1, H, W)
    pooled_mask = (F.avg_pool2d(m_2d, kernel_size=kernel_size, stride=kernel_size) >= 0.5).reshape(
        B, T, Hp, Wp
    )
    return pooled.reshape(B, M, T, Hp, Wp), pooled_mask


class MultiscaleTrajectoryCRPSLoss(nn.Module):
    """Pérdida espacio-temporal compuesta para downscaling horario de precipitación.

    Combina cuatro restricciones físicas y estadísticas sobre tensores `(B, M, T, H, W)`:
    1. `pixel`: afCRPS píxel a píxel y hora a hora (calibración marginal local).
    2. `multiscale`: afCRPS tras promediar espacialmente bloques `s x s` (mitiga el doble castigo).
    3. `accum`: afCRPS sobre el acumulado total en ventanas de `accum_hours` (conservación de volumen 6 h).
    4. `delta_t`: afCRPS sobre los cambios horarios `Y[t] - Y[t-1]` (coherencia temporal).
    5. `log_pixel` (opcional): afCRPS en espacio `log(1 + y)` para equilibrar lluvias ligeras y extremas.
    """

    def __init__(
        self,
        alpha: float = 0.95,
        pool_scales: Sequence[int] = (2, 4, 8),
        w_pixel: float = 1.0,
        w_multiscale: float = 0.5,
        w_accum: float = 0.5,
        w_delta_t: float = 0.25,
        w_log_pixel: float = 0.25,
        accum_hours: int = 6,
        log_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.pool_scales = tuple(pool_scales)
        self.w_pixel = w_pixel
        self.w_multiscale = w_multiscale
        self.w_accum = w_accum
        self.w_delta_t = w_delta_t
        self.w_log_pixel = w_log_pixel
        self.accum_hours = accum_hours
        self.log_scale = log_scale

    def forward(
        self,
        ens: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Calcula la pérdida total y devuelve cada componente por separado para monitoreo.

        Parámetros
        ----------
        ens : torch.Tensor
            Forma `(B, M, T, H, W)` en mm/h.
        target : torch.Tensor
            Forma `(B, 1, T, H, W)` o `(B, T, H, W)` en mm/h.
        mask : torch.Tensor | None
            Forma `(B, H, W)`, `(B, 1, H, W)` o `(B, T, H, W)`.
        """
        if ens.ndim != 5:
            raise ValueError(f"Se esperaba `ens` 5D (B, M, T, H, W), recibido {ens.shape}")

        if target.ndim == 4:
            target = target.unsqueeze(1)
        B, M, T, H, W = ens.shape

        # Normalizamos la forma de la máscara a (B, T, H, W) para broadcast limpio con (B, T, H, W)
        mask_bthw: torch.Tensor | None = None
        if mask is not None:
            if mask.ndim == 3:
                mask_bthw = mask.unsqueeze(1).expand(B, T, H, W)
            elif mask.ndim == 4 and mask.shape[1] == 1:
                mask_bthw = mask.expand(B, T, H, W)
            elif mask.ndim == 4 and mask.shape[1] == T:
                mask_bthw = mask
            else:
                raise ValueError(f"Forma de máscara no soportada: {mask.shape}")

        # 1. Término píxel-hora en mm/h físicos
        loss_pixel = almost_fair_crps(ens, target, alpha=self.alpha, mask=mask_bthw)

        # 2. Término en espacio log(1 + y / scale) para no ignorar lluvias moderadas frente a picos
        if self.w_log_pixel > 0.0:
            loss_log_pixel = almost_fair_crps(
                log1p_precip(ens, scale=self.log_scale),
                log1p_precip(target, scale=self.log_scale),
                alpha=self.alpha,
                mask=mask_bthw,
            )
        else:
            loss_log_pixel = ens.new_zeros(())

        # 3. Término multiescala espacial (promedios sobre subcuencas de 2x2, 4x4, 8x8 celdas)
        ms_losses: list[torch.Tensor] = []
        if self.w_multiscale > 0.0:
            for s in self.pool_scales:
                if s <= min(H, W):
                    ens_s, mask_s = _masked_avg_pool2d(ens, mask_bthw, kernel_size=s)
                    tgt_s, _ = _masked_avg_pool2d(target, mask_bthw, kernel_size=s)
                    ms_losses.append(almost_fair_crps(ens_s, tgt_s, alpha=self.alpha, mask=mask_s))
        loss_multiscale = (
            torch.stack(ms_losses).mean() if ms_losses else ens.new_zeros(())
        )

        # 4. Conservación del acumulado de 6 horas (o de toda la ventana si T < accum_hours)
        if self.w_accum > 0.0:
            if T >= self.accum_hours and T % self.accum_hours == 0:
                n_blocks = T // self.accum_hours
                ens_acc = ens.reshape(B, M, n_blocks, self.accum_hours, H, W).sum(dim=3)
                tgt_acc = target.reshape(B, 1, n_blocks, self.accum_hours, H, W).sum(dim=3)
                mask_acc = (
                    mask_bthw.reshape(B, n_blocks, self.accum_hours, H, W).all(dim=2)
                    if mask_bthw is not None
                    else None
                )
            else:
                ens_acc = ens.sum(dim=2, keepdim=True)
                tgt_acc = target.sum(dim=2, keepdim=True)
                mask_acc = (
                    mask_bthw.all(dim=1, keepdim=True) if mask_bthw is not None else None
                )
            loss_accum = almost_fair_crps(ens_acc, tgt_acc, alpha=self.alpha, mask=mask_acc)
        else:
            loss_accum = ens.new_zeros(())

        # 5. Coherencia de la evolución horaria: ΔY_t = Y_t - Y_{t-1}
        if self.w_delta_t > 0.0 and T > 1:
            ens_dt = ens[:, :, 1:] - ens[:, :, :-1]
            tgt_dt = target[:, :, 1:] - target[:, :, :-1]
            mask_dt = (
                (mask_bthw[:, 1:] > 0) & (mask_bthw[:, :-1] > 0)
                if mask_bthw is not None
                else None
            )
            loss_delta_t = almost_fair_crps(ens_dt, tgt_dt, alpha=self.alpha, mask=mask_dt)
        else:
            loss_delta_t = ens.new_zeros(())

        total = (
            self.w_pixel * loss_pixel
            + self.w_log_pixel * loss_log_pixel
            + self.w_multiscale * loss_multiscale
            + self.w_accum * loss_accum
            + self.w_delta_t * loss_delta_t
        )

        return {
            "total": total,
            "pixel": loss_pixel,
            "log_pixel": loss_log_pixel,
            "multiscale": loss_multiscale,
            "accum": loss_accum,
            "delta_t": loss_delta_t,
        }
