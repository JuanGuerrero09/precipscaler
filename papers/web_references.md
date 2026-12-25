# Referencias Web y Repositorios Técnicos

1. **ECMWF AIFS Blog (2026)** — *HourGlass: Filling gaps between forecasts*
   - URL: https://www.ecmwf.int/en/about/media-centre/aifs-blog/2026/hourglass-filling-gaps-between-forecasts
   - Resumen: Explica la integración operativa de HourGlass en AIFS Single y AIFS ENS para reconstruir campos horarios entre los pasos de 6 horas sin acumular error autorregresivo.

2. **Emma Scharfmann (2026)** — *Downscaling a Weather Forecasting Model* (Hugging Face Blog y checkpoint `EmmaScharfmann/france-precipitation-downscaler`)
   - URL: https://huggingface.co/blog/EmmaScharfmann/downscaling-a-weather-forecasting-model
   - Resumen: Demuestra un downscaler regional ligero (~0.62M parámetros, 3D U-Net conjunta) que toma forzamiento cada 6 h (`tp` acumulado + extremos `t2m`, `d2m`, `u10m`, `v10m`, `msl` + topografía estática) y decodifica ventanas de 12 h solapadas con mezcla de Hann usando ruido continuo y Fair CRPS multiescala con término de acumulado de 6 h y cambio horario.

3. **EGU General Assembly 2027 — Sesión HS3.3 (*Deep Learning in Hydrology*)**
   - URL: https://meetingorganizer.copernicus.org/EGU27/session/61782
   - Conveners: Riccardo Taormina, Maria-Luisa Taccari, Eduardo Acuna, Frederik Kratzert, Sanika Baste.
   - Fecha límite de envío de resúmenes: **12 de enero de 2027, 13:00 CET**.

4. **Catálogo de datos de ECMWF AIFS en dynamical.org**
   - Paquete Python: `dynamical-catalog` (datasets `ecmwf-aifs-single-forecast-virtual` y `ecmwf-aifs-ens-forecast`).
   - DWD RADOLAN / RADKLIM RW: https://opendata.dwd.de/climate_environment/CDC/grids_germany/hourly/radolan/
