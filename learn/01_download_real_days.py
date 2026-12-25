"""Paso 1 (prototipo procedimental): descarga de 5 días reales en Alemania.

Evento: inundación del valle del Ahr (12–16 de julio de 2021).
Fuentes:
  1. ERA5 ARCO (Google Cloud, 0.25°, horario) -> agregado a 6 h en formato AIFS-ENS:
     - `tp` (total_precipitation): suma de las 6 horas de cada ventana (mm / 6 h).
     - Variables de estado (`t2m`, `d2m`, `u10m`, `v10m`, `msl`): instantáneas en 00, 06, 12, 18 UTC.
  2. DWD RADKLIM RW v2017.002 (1 km, horario, proyección polar estereográfica 1100 x 900)
     -> agregado conservativamente por bloques exactos 5 x 5 a ~5 km (220 x 180).

Salida:
  `precipscaler/learn/data/ahr_2021_07_12_16.npz`
  Contiene el radar horario a 5 km, su máscara de cobertura, las coordenadas (lat, lon)
  y las variables ERA5 6 h interpoladas a la misma malla 220 x 180.

Dependencia opcional para abrir ERA5 ARCO desde Google Cloud:
  `uv add gcsfs` (o `aiohttp` para lectura vía HTTPS).
"""

from __future__ import annotations

import gzip
import io
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

# ---------------------------------------------------------------------------
# 1. Configuración del caso de estudio (5 días reales: 12–16 jul 2021)
# ---------------------------------------------------------------------------
START_DATE = "2021-07-12"
END_DATE = "2021-07-16"
# Incluimos 2021-07-17 00:00 UTC para cerrar la última ventana de 6 h (18 -> 00 UTC).
ERA5_END_TIME = "2021-07-17T00:00:00"

DAYS = [f"202107{d:02d}" for d in range(12, 17)]  # 5 días -> 120 horas -> 20 ventanas de 6 h

# Caja geográfica alrededor de Alemania (con margen para interpolar sobre RADKLIM)
LAT_MIN, LAT_MAX = 45.5, 56.5
LON_MIN, LON_MAX = 3.0, 16.5

# Factor de agregación espacial conservativa del radar: 5 x 5 celdas de 1 km -> 5 km
AGG_FACTOR = 5  # 1100 / 5 = 220, 900 / 5 = 180

# Rutas locales (dentro de precipscaler/learn/data/)
LEARN_DIR = Path(__file__).resolve().parent
DATA_DIR = LEARN_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
OUT_NPZ = DATA_DIR / "ahr_2021_07_12_16.npz"

# URLs públicas
ARCO_ERA5_GCS = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO_ERA5_HTTPS = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
    "full_37-1h-0p25deg-chunk-1.zarr-v3"
)
RADKLIM_MONTH_URL = (
    "https://opendata.dwd.de/climate_environment/CDC/grids_germany/hourly/"
    "radolan/reproc/2017_002/bin/2021/RW2017.002_202107.tar.gz"
)

# Variables ERA5 a extraer (mismas 6 predictoras de superficie que en AIFS-ENS)
ERA5_VARS = {
    "tp": "total_precipitation",       # m por paso horario -> convertiremos a mm / 6 h
    "t2m": "2m_temperature",           # K
    "d2m": "2m_dewpoint_temperature",  # K
    "u10m": "10m_u_component_of_wind", # m/s
    "v10m": "10m_v_component_of_wind", # m/s
    "msl": "mean_sea_level_pressure",  # Pa
}


# ---------------------------------------------------------------------------
# 2. Geometría de RADKLIM (proyección polar estereográfica DWD, 1100 x 900)
# ---------------------------------------------------------------------------
def radklim_latlon_grid(ny: int = 1100, nx: int = 900) -> tuple[np.ndarray, np.ndarray]:
    """Calcula (lat, lon) en grados para cada centro de píxel de la malla RADKLIM 1 km.

    Especificación oficial DWD RADOLAN / RADKLIM:
      - Esfera de radio R = 6370.04 km
      - Latitud verdadera phi_0 = 60° N, meridiano central lambda_0 = 10° E
      - Esquina inferior izquierda (malla extendida 1100 x 900):
        x_0 = -523.4622 km, y_0 = -4758.645 km
      - Eje y crece de sur a norte; eje x crece de oeste a este (resolución 1 km).
    """
    R = 6370.04
    phi0 = np.deg2rad(60.0)
    lam0 = np.deg2rad(10.0)

    x0, y0 = -523.4622, -4758.645
    x = x0 + (np.arange(nx, dtype=np.float64) + 0.5)  # [nx] en km
    y = y0 + (np.arange(ny, dtype=np.float64) + 0.5)  # [ny] en km
    xx, yy = np.meshgrid(x, y)                        # [ny, nx]

    K = R * (1.0 + np.sin(phi0))
    r2 = xx**2 + yy**2
    lat = np.rad2deg(np.arcsin((K**2 - r2) / (K**2 + r2)))
    lon = np.rad2deg(lam0 + np.arctan2(xx, -yy))
    return lat.astype(np.float32), lon.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Lectura y agregación conservativa de binarios DWD RADKLIM RW 2017.002
# ---------------------------------------------------------------------------
def parse_radklim_binary(raw_bytes: bytes) -> np.ndarray:
    """Decodifica un archivo binario horario DWD RADKLIM RW a float32 [H, W] en mm/h.

    Formato binario RADOLAN/RADKLIM:
      - Cabecera ASCII terminada por el byte ETX (0x03).
      - La cabecera indica dimensiones (`GP1100x 900`) y factor de precisión (`E-01` -> 0.1 mm).
      - Cuerpo: H * W enteros sin signo de 16 bits little-endian (`<u2`).
        * Bits 0–11 (`val & 0x0FFF`): cuenta entera de precipitación.
        * Bit 13 (`val & 0x2000`): bandera de dato faltante / fuera de cobertura radar.
    """
    etx_idx = raw_bytes.find(b"\x03")
    if etx_idx == -1:
        raise ValueError("No se encontró el delimitador de cabecera ETX (0x03) en RADKLIM.")

    header = raw_bytes[:etx_idx].decode("ascii", errors="replace")
    gp_match = re.search(r"GP\s*(\d+)x\s*(\d+)", header)
    prec_match = re.search(r"E([+-]\d{2})", header)
    if gp_match is None or prec_match is None:
        raise ValueError(f"Cabecera RADKLIM inesperada: {header[:120]!r}")

    ny, nx = int(gp_match.group(1)), int(gp_match.group(2))
    precision = 10.0 ** int(prec_match.group(1))  # Típicamente 0.1 mm para RW

    data = np.frombuffer(raw_bytes[etx_idx + 1 :], dtype="<u2")
    if data.size != ny * nx:
        raise ValueError(f"Tamaño de cuerpo {data.size} no coincide con {ny}x{nx}.")

    grid_raw = data.reshape(ny, nx)
    nodata = (grid_raw & 0x2000) != 0
    rain_mm = (grid_raw & 0x0FFF).astype(np.float32) * precision
    rain_mm[nodata] = np.nan
    return rain_mm


def conservative_block_aggregate(
    field_1km: np.ndarray,
    factor: int = AGG_FACTOR,
    min_valid_fraction: float = 0.5,
) -> np.ndarray:
    """Agrega conservativamente una malla [H, W] en bloques exactos `factor x factor`.

    Como la precipitación es una lámina de agua por unidad de área (mm = L/m²),
    el promedio aritmético sobre bloques regulares conserva exactamente el volumen
    total de agua caída. Si más del (1 - min_valid_fraction) de subpíxeles están
    fuera de cobertura radar (NaN), el bloque resultante se marca como NaN.
    """
    ny, nx = field_1km.shape
    if ny % factor != 0 or nx % factor != 0:
        raise ValueError(f"Dimensiones {(ny, nx)} no son divisibles por {factor}.")

    blocks = field_1km.reshape(ny // factor, factor, nx // factor, factor)
    valid = np.isfinite(blocks)
    valid_count = valid.sum(axis=(1, 3))
    block_sum = np.where(valid, blocks, 0.0).sum(axis=(1, 3))

    out = np.full((ny // factor, nx // factor), np.nan, dtype=np.float32)
    keep = valid_count >= (factor * factor * min_valid_fraction)
    out[keep] = (block_sum[keep] / valid_count[keep]).astype(np.float32)
    return out


def download_and_aggregate_radklim() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Descarga el archivo mensual RADKLIM 2021-07 y extrae las 120 horas del 12–16 jul."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    month_tar = RAW_DIR / "RW2017.002_202107.tar.gz"

    if not month_tar.exists():
        print(f"[RADKLIM] Descargando {RADKLIM_MONTH_URL} (~150 MB)...")
        urllib.request.urlretrieve(RADKLIM_MONTH_URL, month_tar)
        print(f"[RADKLIM] Guardado en {month_tar}")
    else:
        print(f"[RADKLIM] Usando archivo en caché: {month_tar}")

    # Los nombres horarios siguen el patrón `raa01-rw2017.002_10000-YYMMDDHH50-dwd---bin`
    # Nota temporal: el sello `HH:50 UTC` acumula los 60 min (HH-1:50, HH:50].
    # Lo alineamos con la hora entera `HH+1:00 UTC` (ventana (HH:00, HH+1:00], desfase fijo de 10 min).
    target_yy_mm_dd = {d[2:] for d in DAYS}  # {'210712', ..., '210716'}
    hourly_records: dict[np.datetime64, np.ndarray] = {}

    def _process_member_bytes(name: str, payload: bytes) -> None:
        m = re.search(r"-(\d{2})(\d{2})(\d{2})(\d{2})50-", name)
        if not m:
            return
        yy, mm, dd, hh = m.groups()
        if f"{yy}{mm}{dd}" not in target_yy_mm_dd:
            return
        if name.endswith(".gz"):
            payload = gzip.decompress(payload)
        rain_1km = parse_radklim_binary(payload)
        rain_5km = conservative_block_aggregate(rain_1km, factor=AGG_FACTOR)
        # Mapeamos `YY-MM-DD HH:50` -> fin de hora `YY-MM-DD HH:00 + 1 h`
        ts_start = np.datetime64(f"20{yy}-{mm}-{dd}T{hh}:00:00", "h")
        ts_end = ts_start + np.timedelta64(1, "h")
        hourly_records[ts_end] = rain_5km

    print("[RADKLIM] Extrayendo y agregando a 5 km los días 12–16 jul 2021...")
    with tarfile.open(month_tar, "r:gz") as outer_tar:
        for member in outer_tar.getmembers():
            if not member.isfile():
                continue
            fname = Path(member.name).name
            # Caso A: el tar mensual contiene tar.gz diarios (formato habitual en RADKLIM)
            if fname.endswith(".tar.gz") and any(day in fname for day in DAYS):
                fobj = outer_tar.extractfile(member)
                if fobj is None:
                    continue
                with tarfile.open(fileobj=io.BytesIO(fobj.read()), mode="r:gz") as day_tar:
                    for hmem in day_tar.getmembers():
                        if not hmem.isfile():
                            continue
                        hf = day_tar.extractfile(hmem)
                        if hf is not None:
                            _process_member_bytes(hmem.name, hf.read())
            # Caso B: el tar mensual contiene directamente los binarios horarios
            elif any(yy_dd in fname for yy_dd in target_yy_mm_dd):
                fobj = outer_tar.extractfile(member)
                if fobj is not None:
                    _process_member_bytes(member.name, fobj.read())

    if not hourly_records:
        raise RuntimeError("No se encontraron pasos horarios de RADKLIM para 2021-07-12..16.")

    times_1h = np.array(sorted(hourly_records.keys()), dtype="datetime64[h]")
    rain_stack = np.stack([hourly_records[t] for t in times_1h], axis=0)  # [T=120, H=220, W=180]
    mask = np.isfinite(rain_stack).all(axis=0)  # [H=220, W=180] cobertura válida en las 120 h

    # Coordenadas (lat, lon) de los centros de celda de 5 km
    lat_1km, lon_1km = radklim_latlon_grid(1100, 900)
    lat_5km = lat_1km.reshape(220, AGG_FACTOR, 180, AGG_FACTOR).mean(axis=(1, 3))
    lon_5km = lon_1km.reshape(220, AGG_FACTOR, 180, AGG_FACTOR).mean(axis=(1, 3))

    print(
        f"[RADKLIM] Listo: {rain_stack.shape} (T, H, W), "
        f"cobertura válida={mask.mean() * 100:.1f}%, "
        f"máx horario={np.nanmax(rain_stack):.1f} mm/h"
    )
    return times_1h, rain_stack, mask, lat_5km, lon_5km


# ---------------------------------------------------------------------------
# 4. Descarga de ERA5 ARCO y agregación a 6 h (formato AIFS-ENS)
# ---------------------------------------------------------------------------
def open_arco_era5() -> xr.Dataset:
    """Abre el almacén público ARCO-ERA5 en Zarr (anónimo, sin clave API)."""
    try:
        import gcsfs  # noqa: F401

        print("[ERA5] Abriendo ARCO-ERA5 vía GCS (gcsfs, anónimo)...")
        return xr.open_zarr(ARCO_ERA5_GCS, chunks=None, storage_options={"token": "anon"})
    except ImportError:
        pass

    try:
        import aiohttp  # noqa: F401

        print("[ERA5] Abriendo ARCO-ERA5 vía HTTPS...")
        return xr.open_zarr(ARCO_ERA5_HTTPS, chunks=None)
    except ImportError as exc:
        raise ImportError(
            "Para leer ERA5 ARCO desde Google Cloud instala `gcsfs` (recomendado) o `aiohttp`:\n"
            "  cd precipscaler && uv add gcsfs"
        ) from exc


def download_era5_6h_on_radklim_grid(
    lat_5km: np.ndarray,
    lon_5km: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Descarga ERA5 horario para 12–16 jul 2021, agrega a 6 h (AIFS-ENS) e interpola a 5 km.

    Convención temporal AIFS-ENS (pasos cada 6 h: 00, 06, 12, 18 UTC):
      - `tp` (flujo acumulado): suma de los 6 pasos horarios en (t - 6h, t], en mm.
      - `t2m, d2m, u10m, v10m, msl` (variables de estado): valor instantáneo en `t`.
    """
    ds = open_arco_era5()
    # ARCO-ERA5 tiene latitud descendente (90 -> -90) y longitud en [0, 360).
    sub = ds[list(ERA5_VARS.values())].sel(
        time=slice(f"{START_DATE}T00:00:00", ERA5_END_TIME),
        latitude=slice(LAT_MAX, LAT_MIN),
        longitude=slice(LON_MIN, LON_MAX),
    )
    print("[ERA5] Descargando recorte de Alemania (5 días, 6 variables)...")
    sub = sub.load()

    # Ordenamos latitud ascendente para RegularGridInterpolator
    sub = sub.sortby("latitude")
    era_lat = sub["latitude"].values.astype(np.float64)
    era_lon = sub["longitude"].values.astype(np.float64)

    # 1) Precipitación acumulada de 6 h: suma sobre bloques (00,06], (06,12], (12,18], (18,24]
    #    En ERA5 horario, `total_precipitation` [m] en `t` es la lluvia de la hora previa;
    #    tomamos desde 01:00 UTC hasta el final y remuestreamos con closed='right', label='right'.
    tp_1h_mm = sub["total_precipitation"].sel(time=slice(f"{START_DATE}T01:00:00", ERA5_END_TIME)) * 1000.0
    tp_6h = tp_1h_mm.resample(time="6h", closed="right", label="right").sum()

    # 2) Variables instantáneas en los nodos sinópticos 00, 06, 12, 18 UTC
    #    Conservamos todos los extremos (21 pasos: desde 12 jul 00 UTC hasta 17 jul 00 UTC).
    synoptic_times = sub["time"].values[::6]  # 00, 06, 12, 18 UTC
    times_6h = synoptic_times.astype("datetime64[h]")

    # Preparamos puntos destino (lat, lon) de la malla RADKLIM 5 km
    pts = np.stack([lat_5km.ravel(), lon_5km.ravel()], axis=-1)  # [H*W, 2]
    ny5, nx5 = lat_5km.shape

    def _interp_to_5km(da: xr.DataArray) -> np.ndarray:
        arr = da.values.astype(np.float32)  # [T_step, n_lat, n_lon]
        out = np.empty((arr.shape[0], ny5, nx5), dtype=np.float32)
        for k in range(arr.shape[0]):
            interp = RegularGridInterpolator(
                (era_lat, era_lon), arr[k], method="linear", bounds_error=False, fill_value=np.nan
            )
            out[k] = interp(pts).reshape(ny5, nx5)
        return out

    era5_on_5km: dict[str, np.ndarray] = {}
    # `tp_6h` tiene 20 intervalos (uno por cada ventana de 6 h: fin en 06, 12, 18, 00 UTC)
    era5_on_5km["tp_6h"] = _interp_to_5km(tp_6h)
    era5_on_5km["tp_6h_times"] = tp_6h["time"].values.astype("datetime64[h]")

    for short_name, arco_name in ERA5_VARS.items():
        if short_name == "tp":
            continue
        era5_on_5km[short_name] = _interp_to_5km(sub[arco_name].sel(time=synoptic_times))

    print(
        f"[ERA5] Listo: tp_6h {era5_on_5km['tp_6h'].shape}, "
        f"estados en {len(times_6h)} nodos 6 h, "
        f"máx tp_6h={np.nanmax(era5_on_5km['tp_6h']):.1f} mm/6h"
    )
    return times_6h, era5_on_5km


# ---------------------------------------------------------------------------
# 5. Flujo principal
# ---------------------------------------------------------------------------
def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    times_1h, radklim_5km, mask, lat_5km, lon_5km = download_and_aggregate_radklim()
    times_6h, era5_5km = download_era5_6h_on_radklim_grid(lat_5km, lon_5km)

    np.savez_compressed(
        OUT_NPZ,
        # Target radar horario a ~5 km
        radklim_rain_mm_h=radklim_5km,          # [T=120, H=220, W=180] mm/h
        radklim_times_1h=times_1h.astype(str),  # [120] ISO-8601 UTC (fin de hora)
        radar_mask=mask,                        # [H=220, W=180] bool
        lat_5km=lat_5km,                        # [H=220, W=180] grados N
        lon_5km=lon_5km,                        # [H=220, W=180] grados E
        # Forzamiento ERA5 6 h (formato AIFS-ENS) interpolado a 5 km
        era5_times_6h=times_6h.astype(str),     # [21] nodos sinópticos 00/06/12/18 UTC
        era5_tp_6h_times=era5_5km["tp_6h_times"].astype(str),  # [20] fin de ventana 6 h
        era5_tp_6h=era5_5km["tp_6h"],           # [20, 220, 180] mm / 6 h
        era5_t2m=era5_5km["t2m"],               # [21, 220, 180] K
        era5_d2m=era5_5km["d2m"],               # [21, 220, 180] K
        era5_u10m=era5_5km["u10m"],             # [21, 220, 180] m/s
        era5_v10m=era5_5km["v10m"],             # [21, 220, 180] m/s
        era5_msl=era5_5km["msl"],               # [21, 220, 180] Pa
    )
    size_mb = OUT_NPZ.stat().st_size / (1024 * 1024)
    print(f"\n[OK] Dataset guardado en {OUT_NPZ} ({size_mb:.1f} MB).")


if __name__ == "__main__":
    main()
