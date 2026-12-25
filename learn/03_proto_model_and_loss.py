"""Paso 3 (prototipo procedimental — esqueleto con # TODOs): modelo y pérdida.

Objetivo didáctico:
  Implementar en un solo archivo legible los tres bloques centrales de `precipscaler`
  antes de modularizarlos en `src/precipscaler/`:
    1. `TimeMix`: mezcla temporal residual sobre el eje T (6 horas).
    2. `TrajectoryUNet`: U-Net espacio-temporal con ruido estocástico y salida en
       espacio `log1p` / `expm1` (garantizando no negatividad y estabilidad en colas).
    3. `fair_crps` y `rain_loss`: Fair CRPS multiescala + acumulado de 6 h +
       diferencias horarias (`delta_t`), siempre respetando la máscara radar.

Convención de dimensiones en todo el archivo:
  - `B`: tamaño de batch (número de ventanas de 6 h)
  - `M`: número de miembros del ensamble (distintas realizaciones de ruido z)
  - `C`: canales de entrada / características
  - `T`: pasos horarios por ventana (`T = 6`)
  - `H, W`: alto y ancho espacial de la malla RADKLIM ~5 km (`220 x 180` o recorte `64 x 64`)

Para probar tu implementación al terminar los TODOs:
  `cd precipscaler && uv run python learn/03_proto_model_and_loss.py`
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MAX_RAIN_MM_H = 300.0  # Cota física holgada para evitar desbordamiento en expm1


# ---------------------------------------------------------------------------
# 0. Bloques auxiliares ya listos (infraestructura espacial y muestreo de ruido)
# ---------------------------------------------------------------------------
class SpatialBlock(nn.Module):
    """Bloque convolucional 2D estándar: 2 x (Conv2d 3x3 + GroupNorm + SiLU).

    Recibe `[N, C_in, H, W]` y devuelve `[N, C_out, H, W]`.
    """

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        groups = min(8, c_out)
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
            nn.GroupNorm(groups, c_out),
            nn.SiLU(),
            nn.Conv2d(c_out, c_out, kernel_size=3, padding=1),
            nn.GroupNorm(groups, c_out),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def sample_spatiotemporal_noise(
    n: int,
    c_noise: int,
    t_steps: int,
    h: int,
    w: int,
    device: torch.device,
    coarse_factor: int = 8,
) -> torch.Tensor:
    """Genera ruido gaussiano `[N, C_noise, T, H, W]` combinando escala fina y gruesa.

    La mitad de los canales se muestrean en la resolución fina y la otra mitad en una
    malla gruesa (`H/coarse_factor, W/coarse_factor`) interpolada bilinealmente, para
    que los miembros del ensamble difieran tanto en celdas convectivas locales como en
    la posición de bandas de lluvia de mesoescala.
    """
    n_fine = c_noise // 2
    n_coarse = c_noise - n_fine
    parts: list[torch.Tensor] = []

    if n_fine > 0:
        parts.append(torch.randn(n, n_fine, t_steps, h, w, device=device))

    if n_coarse > 0:
        hc = math.ceil(h / coarse_factor)
        wc = math.ceil(w / coarse_factor)
        coarse = torch.randn(n * t_steps, n_coarse, hc, wc, device=device)
        up = F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False)
        parts.append(up.reshape(n, t_steps, n_coarse, h, w).permute(0, 2, 1, 3, 4))

    return torch.cat(parts, dim=1)  # [N, C_noise, T, H, W]


# ---------------------------------------------------------------------------
# 1. TODO: Bloque de mezcla temporal residual (`TimeMix`)
# ---------------------------------------------------------------------------
class TimeMix(nn.Module):
    """Mezcla información entre las T=6 horas en cada píxel (con conexión residual).

    Entrada:  x con forma `[N, C, T, H, W]`
    Salida:   y con forma `[N, C, T, H, W]`

    Diseño sugerido:
      - Convolución temporal pura `Conv3d(C, C, kernel_size=(3, 1, 1), padding=(1, 0, 0))`
        (o `Conv1d` sobre el eje `T`), seguida de `GroupNorm` + `SiLU` + segunda proyección
        `Conv3d(C, C, kernel_size=(3, 1, 1), padding=(1, 0, 0))`.
      - Inicializa en CERO los pesos y sesgos de la última capa de la rama residual para
        que al inicio del entrenamiento `TimeMix(x) == x` (identidad exacta).

    Pregunta guía:
      ¿Por qué usamos kernel `(3, 1, 1)` en lugar de `(3, 3, 3)` aquí?
      (Pista: los bloques `SpatialBlock` ya cubren el espacio `(H, W)`; factorizar
      espacio y tiempo reduce drásticamente parámetros y memoria).
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        # TODO 1a: define las capas de mezcla temporal sobre el eje T
        # e inicializa en cero la última proyección de la rama residual.
        raise NotImplementedError("TODO 1a: inicializa las capas de TimeMix")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, C, T, H, W]
        # TODO 1b: aplica la rama temporal y súmala de forma residual a `x`.
        raise NotImplementedError("TODO 1b: implementa el forward de TimeMix")


# ---------------------------------------------------------------------------
# 2. TODO: Arquitectura `TrajectoryUNet` con parametrización `log1p` / `expm1`
# ---------------------------------------------------------------------------
class TrajectoryUNet(nn.Module):
    """U-Net espacio-temporal probabilística que desagrega 6 h -> 6 mapas horarios.

    Entradas en `forward`:
      - `x`: tensor `[B, C_in, T, H, W]` con las variables de forzamiento ERA5/AIFS
        (p. ej. `log1p(tp_6h / 6)`, `t2m`, `d2m`, `u10m`, `v10m`, `msl`, fase horaria).
      - `coarse_rate`: tasa media gruesa `tp_6h / 6.0` en mm/h, forma `[B, 1, T, H, W]`
        (o `[B, 1, 1, H, W]` broadcastable a `T`).
      - `members`: número `M` de trayectorias estocásticas a generar por ventana.

    Salida:
      - `y_hat`: predicciones del ensamble en **mm/h**, forma `[B, M, T, H, W]`,
        estrictamente `>= 0`.

    Parametrización en espacio `log1p` / `expm1`:
      1. Repite `x` para los `M` miembros -> `[B*M, C_in, T, H, W]`.
      2. Concatena ruido `sample_spatiotemporal_noise(...)` -> `[B*M, C_in + C_noise, T, H, W]`.
      3. Si `H` o `W` no son múltiplos de `2**depth`, aplica padding espacial (`replicate`)
         antes del encoder y recorta al tamaño original `(H, W)` al final.
      4. En cada nivel del encoder y decoder:
         - Aplica `SpatialBlock` plegando `(N, T)` en el eje batch:
           `[N, C, T, H, W]` -> `[N*T, C, H, W]` -> `[N, C_out, T, H, W]`.
         - Aplica `TimeMix(C_out)` para comunicar las `T` horas a esa escala.
         - Baja de escala espacial con `avg_pool2d(..., 2)` (sin reducir `T`).
         - Sube de escala espacial con `Upsample(scale_factor=2, mode="bilinear")` + `Conv2d`.
      5. La capa de salida (`Conv2d(base, 1, kernel_size=1)` inicializada en CERO) produce
         un residuo `delta` en espacio `log1p` con forma `[B, M, T, H, W]`.
      6. Reconstrucción física en mm/h:
           `log_base = torch.log1p(torch.clamp(coarse_rate, min=0.0))`
           `log_pred = torch.clamp(log_base + delta, min=0.0, max=math.log1p(MAX_RAIN_MM_H))`
           `y_hat = torch.expm1(log_pred)`

    Pregunta guía:
      Si `out_conv` empieza en cero (`delta = 0`), ¿qué predice exactamente la red en la
      época 0 antes del primer paso de gradiente? ¿Por qué eso acelera la convergencia?
    """

    def __init__(
        self,
        c_in: int,
        base: int = 16,
        depth: int = 3,
        c_noise: int = 4,
    ) -> None:
        super().__init__()
        self.c_in = c_in
        self.base = base
        self.depth = depth
        self.c_noise = c_noise

        # TODO 2a: construye encoder (SpatialBlock + TimeMix por nivel),
        # capas de upsampling, decoder (SpatialBlock + TimeMix por nivel)
        # y capa de salida `out_conv` inicializada en cero.
        raise NotImplementedError("TODO 2a: inicializa las capas de TrajectoryUNet")

    def forward(
        self,
        x: torch.Tensor,
        coarse_rate: torch.Tensor,
        members: int = 4,
    ) -> torch.Tensor:
        # x: [B, C_in, T, H, W]
        # coarse_rate: [B, 1, T, H, W] o [B, 1, 1, H, W] en mm/h
        # TODO 2b: implementa el paso forward completo devolviendo `y_hat` [B, M, T, H, W] en mm/h.
        raise NotImplementedError("TODO 2b: implementa el forward de TrajectoryUNet")


# ---------------------------------------------------------------------------
# 3. TODO: Fair CRPS y pérdida espacio-temporal `rain_loss`
# ---------------------------------------------------------------------------
def fair_crps(
    ens: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    alpha: float = 0.95,
) -> torch.Tensor:
    """Calcula el (Almost-)Fair CRPS enmascarado para un ensamble de M miembros.

    Fórmula puntual:
      afCRPS = (1 / M) * sum_m |y_hat^(m) - y|
               - [alpha / (2 * M * (M - 1)) + (1 - alpha) / (2 * M^2)]
                 * sum_m sum_k |y_hat^(m) - y_hat^(k)|

    Parámetros:
      - `ens`:    `[B, M, ...]` (predicciones del ensamble)
      - `target`: `[B, 1, ...]` (verdad terreno; puede contener NaN fuera de `mask`)
      - `mask`:   opcional, booleana o float `{0, 1}` broadcastable con `[B, ...]`
      - `alpha`:  `1.0` = Fair CRPS puro; `0.95` = Almost-Fair CRPS (Lang et al., 2024)

    Cuidado con los NaNs:
      En PyTorch, `0.0 * NaN = NaN` y contamina el gradiente en `.backward()`.
      Usa `torch.where(mask_valid, target, torch.zeros_like(target))` ANTES de restar.
    """
    # TODO 3a: implementa `fair_crps` respetando `mask` y limpiando NaNs fuera de la máscara.
    raise NotImplementedError("TODO 3a: implementa fair_crps")


def _masked_pool2d(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    scale: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Promedio espacial conservativo por bloques `scale x scale` sobre `[B, M, T, H, W]`."""
    b, m, t, h, w = x.shape
    x2d = x.reshape(b * m * t, 1, h, w)
    if mask is None:
        pooled = F.avg_pool2d(x2d, kernel_size=scale, stride=scale)
        return pooled.reshape(b, m, t, pooled.shape[-2], pooled.shape[-1]), None

    # Expandimos máscara [B, H, W] -> [B*M*T, 1, H, W]
    mf = mask.to(dtype=x.dtype, device=x.device).reshape(b, 1, 1, h, w)
    mf_full = mf.expand(b, m, t, h, w).reshape(b * m * t, 1, h, w)
    x_safe = torch.where(mf_full > 0, x2d, torch.zeros_like(x2d))
    num = F.avg_pool2d(x_safe * mf_full, kernel_size=scale, stride=scale)
    den = F.avg_pool2d(mf_full, kernel_size=scale, stride=scale)
    pooled = num / den.clamp(min=1e-6)

    m_pooled = F.avg_pool2d(mf.reshape(b, 1, h, w), kernel_size=scale, stride=scale) >= 0.5
    return (
        pooled.reshape(b, m, t, pooled.shape[-2], pooled.shape[-1]),
        m_pooled.squeeze(1),  # [B, H_p, W_p]
    )


def rain_loss(
    ens: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    pool_scales: tuple[int, ...] = (2, 4, 8),
    w_pixel: float = 1.0,
    w_multiscale: float = 0.5,
    w_accum: float = 0.5,
    w_delta_t: float = 0.25,
    alpha: float = 0.95,
) -> dict[str, torch.Tensor]:
    """Pérdida compuesta para trayectorias horarias de precipitación.

    Entradas:
      - `ens`:    `[B, M, T, H, W]` en mm/h
      - `target`: `[B, 1, T, H, W]` en mm/h (puede tener NaN fuera de `mask`)
      - `mask`:   `[B, H, W]` booleana (cobertura válida de RADKLIM)

    Componentes a combinar:
      1. `pixel`:      `fair_crps(ens, target, mask)` a resolución nativa (5 km, 1 h).
      2. `multiscale`: promedio de `fair_crps` tras agregar espacialmente `ens` y `target`
                       en cada escala de `pool_scales` usando `_masked_pool2d`
                       (p. ej. 10 km, 20 km, 40 km: evita el "double penalty" espacial).
      3. `accum`:      `fair_crps` sobre el acumulado de 6 h (`sum(dim=2)` -> `[B, M, H, W]`
                       vs `[B, 1, H, W]`, dividido entre `T` para mantener la misma escala).
      4. `delta_t`:    `fair_crps` sobre las diferencias horarias consecutivas
                       (`x[:, :, 1:] - x[:, :, :-1]`, con forma `[B, M, T-1, H, W]`)
                       para penalizar saltos artificiales hora a hora.
      5. `total`:      suma ponderada `w_pixel * pixel + w_multiscale * multiscale
                       + w_accum * accum + w_delta_t * delta_t`.

    Retorna:
      Diccionario `{"total", "pixel", "multiscale", "accum", "delta_t"}`.
    """
    # TODO 3b: calcula las 4 componentes y combínalas en `total`.
    # Pista para broadcast de `mask` [B, H, W]:
    #   - Para tensores 5D [B, M, T, H, W]: `mask_5d = mask[:, None, :, :]` (shape [B, 1, H, W])
    #   - Para acumulados 4D [B, M, H, W]:  `mask` directamente (shape [B, H, W])
    raise NotImplementedError("TODO 3b: implementa rain_loss")


# ---------------------------------------------------------------------------
# 4. Smoke test local en CPU (usa datos reales si ya existen, o batch sintético)
# ---------------------------------------------------------------------------
def load_one_window_for_smoke_test(
    crop: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepara una ventana de 6 h `[B=1, ...]` recortada a `crop x crop` para probar rápido."""
    npz_path = Path(__file__).resolve().parent / "data" / "ahr_2021_07_12_16.npz"
    t_steps = 6

    if npz_path.exists():
        print(f"[Smoke] Cargando ventana real desde {npz_path.name}...")
        d = np.load(npz_path)
        radar = d["radklim_rain_mm_h"]  # [120, 220, 180]
        mask_np = d["radar_mask"]       # [220, 180]
        tp_6h = d["era5_tp_6h"]         # [20, 220, 180]
        t2m = d["era5_t2m"]             # [21, 220, 180]
        u10 = d["era5_u10m"]
        v10 = d["era5_v10m"]

        # Elegimos la ventana de 6 h con mayor pico y recortamos un bloque central `crop x crop`
        w_idx = int(np.argmax(np.nanmax(radar.reshape(-1, 6, *radar.shape[1:]).sum(axis=1), axis=(1, 2))))
        cy, cx = radar.shape[1] // 2, radar.shape[2] // 2
        sy, sx = slice(cy - crop // 2, cy + crop // 2), slice(cx - crop // 2, cx + crop // 2)

        y_win = radar[w_idx * 6 : (w_idx + 1) * 6, sy, sx]            # [6, crop, crop]
        m_win = mask_np[sy, sx]                                       # [crop, crop]
        r_coarse = np.repeat((tp_6h[w_idx, sy, sx] / 6.0)[None], 6, axis=0)

        # Interpolación lineal simple de estado entre inicio y fin de ventana 6 h
        alpha_t = np.linspace(0.0, 1.0, t_steps, dtype=np.float32)[:, None, None]
        t2m_lin = (1.0 - alpha_t) * t2m[w_idx, sy, sx] + alpha_t * t2m[w_idx + 1, sy, sx]
        u10_lin = (1.0 - alpha_t) * u10[w_idx, sy, sx] + alpha_t * u10[w_idx + 1, sy, sx]
        v10_lin = (1.0 - alpha_t) * v10[w_idx, sy, sx] + alpha_t * v10[w_idx + 1, sy, sx]
        phase = np.broadcast_to((2.0 * alpha_t - 1.0), (t_steps, crop, crop))

        x_np = np.stack(
            [
                np.log1p(np.clip(r_coarse, 0.0, None)),
                (t2m_lin - 288.0) / 10.0,
                u10_lin / 10.0,
                v10_lin / 10.0,
                phase,
            ],
            axis=0,
        ).astype(np.float32)  # [C=5, T=6, H, W]

        x = torch.from_numpy(x_np).unsqueeze(0)                              # [1, 5, 6, H, W]
        coarse_rate = torch.from_numpy(r_coarse).float().unsqueeze(0).unsqueeze(0)  # [1, 1, 6, H, W]
        target = torch.from_numpy(y_win).float().unsqueeze(0).unsqueeze(0)   # [1, 1, 6, H, W]
        mask = torch.from_numpy(m_win).bool().unsqueeze(0)                   # [1, H, W]
        return x, coarse_rate, target, mask

    print("[Smoke] Aún no existe `ahr_2021_07_12_16.npz`; usando batch sintético 64x64.")
    torch.manual_seed(42)
    x = torch.randn(1, 5, t_steps, crop, crop)
    coarse_rate = torch.rand(1, 1, t_steps, crop, crop) * 5.0
    target = torch.rand(1, 1, t_steps, crop, crop) * 8.0
    mask = torch.ones(1, crop, crop, dtype=torch.bool)
    mask[:, :4, :4] = False
    target[:, :, :, :4, :4] = float("nan")  # Probamos que los NaN fuera de máscara no rompen nada
    return x, coarse_rate, target, mask


def run_smoke_check() -> None:
    torch.manual_seed(42)
    x, coarse_rate, target, mask = load_one_window_for_smoke_test(crop=64)

    model = TrajectoryUNet(c_in=x.shape[1], base=16, depth=3, c_noise=4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Smoke] TrajectoryUNet instanciado con {n_params:,} parámetros.")

    ens = model(x, coarse_rate, members=4)  # [B=1, M=4, T=6, H=64, W=64]
    assert ens.shape == (1, 4, 6, 64, 64), f"Forma inesperada: {ens.shape}"
    assert torch.isfinite(ens).all(), "Hay NaN/Inf en la salida del modelo."
    assert (ens >= 0.0).all(), "La predicción en mm/h debe ser >= 0."

    losses = rain_loss(ens, target, mask=mask, pool_scales=(2, 4, 8))
    for k, v in losses.items():
        assert torch.isfinite(v), f"La pérdida `{k}` no es finita: {v}"
        print(f"  {k:<11}: {v.item():.4f}")

    losses["total"].backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert math.isfinite(grad_norm) and grad_norm > 0.0, "Gradientes inválidos o nulos."
    print(f"[Smoke OK] Forward + loss + backward verificados (suma normas grad = {grad_norm:.4f}).")


if __name__ == "__main__":
    run_smoke_check()
