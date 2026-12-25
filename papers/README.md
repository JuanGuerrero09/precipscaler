# Revisión de Literatura (`precipscaler`)

Esta carpeta contiene los artículos clave que fundamentan el diseño de **precipscaler** (downscaling probabilístico conjunto espacio-temporal de precipitación sobre Alemania a partir de salidas cada 6 h de **ECMWF AIFS / ERA5** hacia **DWD RADOLAN / RADKLIM**).

## Artículos descargados

| Archivo | Referencia | arXiv / DOI | Idea principal para `precipscaler` |
| :--- | :--- | :--- | :--- |
| `ingstad_2026_hourglass.pdf` | Ingstad et al. (2026). *HourGlass: A Probabilistic Data-Driven Temporal Downscaler for Global and Regional Weather Forecasting*. | [arXiv:2607.11457](https://arxiv.org/abs/2607.11457) | Puenteo de trayectorias entre los extremos de ventanas de 6 h ($t_0, t_0+6\text{h}$) con ruido latente y pérdida CRPS acoplado a AIFS. |
| `lang_2024_aifs_crps.pdf` | Lang et al. (2024). *AIFS-CRPS: Ensemble forecasting using a model trained with a loss function based on the Continuous Ranked Probability Score*. | [arXiv:2412.15832](https://arxiv.org/abs/2412.15832) | Derivación del *Almost-Fair CRPS* (`afCRPS`) que permite entrenar generadores probabilísticos con pocos miembros ($M=2\text{--}4$) en una sola pasada. |
| `assouline_2026_swaither_precip.pdf` | Assouline et al. (2026). *SwAIther-Precip: Lead-Time-Aware Bias Correction Enables Kilometer-Scale Downscaling of Global AI Precipitation Forecasts over Switzerland*. | [arXiv:2605.16163](https://arxiv.org/abs/2605.16163) | Corrección de sesgo condicionada al horizonte (*lead time*) de AIFS al bajar a radar de 1 km en Europa Central (en 6 h acumulados; nosotros añadimos desagregación horaria). |
| `glawion_2024_spategan_era5.pdf` | Glawion et al. (2024/2025). *Global spatio-temporal downscaling of ERA5 precipitation through generative AI (spateGAN-ERA5)*. *npj Clim. Atmos. Sci.* 8, 219. | [arXiv:2411.16098](https://arxiv.org/abs/2411.16098) | Referencia directa sobre **Alemania usando RADOLAN/RADKLIM**, métricas hidrológicas y verificación espacial/temporal. |
| `schillinger_2025_enscale.pdf` | Schillinger et al. (2025). *EnScale: Temporally-consistent multivariate generative downscaling via proper scoring rules*. | [arXiv:2509.26258](https://arxiv.org/abs/2509.26258) | Fundamento estadístico de reglas de puntuación propias (*proper scoring rules*) para downscaling generativo coherente en el tiempo. |
| `mardani_2023_corrdiff.pdf` | Mardani et al. (2023/2025). *Residual Corrective Diffusion Modeling for Km-Scale Atmospheric Downscaling (CorrDiff)*. | [arXiv:2309.15214](https://arxiv.org/abs/2309.15214) | Separación media determinista + residuo estocástico para capturar extremos convectivos a escala kilométrica. |
| `srivastava_2024_video_diffusion_precip.pdf` | Srivastava et al. (2024). *Precipitation Downscaling with Spatiotemporal Video Diffusion*. | [arXiv:2312.06071](https://arxiv.org/abs/2312.06071) | Modelado de secuencias horarias de precipitación como tensores 3D `(T, H, W)` y evaluación de colas extremas. |
| `addison_2026_hourly_precip_downscaling.pdf` | Addison, Kendon & Watson (2026). *Spatio-temporal precipitation downscaling at hourly resolution based on km-scale regional simulations*. | [arXiv:2610.26145](https://arxiv.org/abs/2610.26145) | Desagregación espacio-temporal horaria a escala kilométrica a partir de campos atmosféricos gruesos. |

## Recursos web complementarios

Ver [web_references.md](./web_references.md) para el resumen técnico de las entradas de blog de **Emma Scharfmann (2026)** y **ECMWF AIFS / HourGlass (2026)**.
