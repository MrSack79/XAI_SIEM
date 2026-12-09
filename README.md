# XAI_SIEM · Modelo XAI multicapa para la interpretabilidad de alertas SIEM

Código del estudio *"Modelo XAI multicapa para mejorar la interpretabilidad de las alertas generadas por los modelos de IA de la plataforma SIEM en el SOC"*.

El modelo tiene tres capas, que se aplican sobre las alertas de un clasificador:
1. **Motor XAI tabular:** TreeSHAP, gradientes integrados o KernelSHAP, según el modelo, más una regla verificable ANCHORS.
2. **Generador contextual LLM:** Qwen2.5‑7B, Llama‑3.1‑8B y Mistral‑7B, con narrativa en español.
3. **Verificador semántico:** BERTScore más un control determinista de cifras, unidades y técnica MITRE.

Se evalúa con un diseño pretest/postest pareado por alerta (pretest: LIME y narrativa sin contexto XAI). Las dimensiones son compactitud, estabilidad (J@K) y fidelidad semántica (BERTScore F1).

## Datos

| Dataset | Origen | Uso |
|---|---|---|
| GUIDE (Microsoft Security Incident Prediction) | Kaggle, licencia CDLA‑Permissive‑2.0. Copia en el *release* [`datos-v1`](../../releases/tag/datos-v1) | Principal (alertas reales de SOC) |
| CICIDS2017 corregido (Engelen et al., 2021) | Servidor oficial de los autores (lo descarga el notebook 01) | Referencia |

CICIDS2017 no se redistribuye en este repositorio.

## Notebooks (Google Colab, en orden)

| Notebook | Fase | Entorno |
|---|---|---|
| `00_publicar_datos_github.ipynb` | Sube los datos crudos de GUIDE al *release* (una sola vez) | CPU |
| `01_datos.ipynb` | F1: limpieza, agregación, redundancia (\|ρ\| ≥ 0,99), mapeo ECS, particiones sin fuga | CPU |
| `02_modelos.ipynb` | F2: 8 modelos, Optuna, calibración de τ, *benchmark* | T4 (LightGBM en CPU con RAM alta) |
| `03_motor_xai.ipynb` | F3–F6: LIME frente al motor XAI, ANCHORS, compactitud, J@K, texto de referencia | T4 |
| `04_narrativas_llm.ipynb` | Capa 2: narrativas pretest/postest, un LLM por sesión | T4 |
| `05_bertscore_verificacion.ipynb` | Capa 3: BERTScore, control determinista, aceptación, muestra de auditoría | T4 |
| `06_estadistica.ipynb` | F7: contraste de HE1–HE3, Friedman‑Nemenyi, κ, latencias | CPU |

Los resultados intermedios se guardan en `MyDrive/XAI_SIEM/`. Cada notebook reanuda donde se quedó si Colab corta la sesión.

## Reproducibilidad

- Semillas: 42, 2024, 999, 7 y 123 en el desempeño (5 en CICIDS2017 y 3 en GUIDE). La fase XAI y las narrativas usan la semilla 42, con 135 alertas por celda según el cálculo de potencia.
- Las versiones exactas de las librerías se registran en `versiones_*.json` en cada fase y se fijan en `requirements.txt`.
- Credenciales: solo como Secretos de Colab (`GITHUB_TOKEN`, `KAGGLE_API_TOKEN`, `HF_TOKEN`). Nunca en el código.

## Estructura

```
notebooks/      los 7 notebooks
codigo/         xai_siem_comun.py (módulo común generado por el notebook 02)
resultados/     tablas y figuras finales (CSV/PNG) del notebook 06
docs/           metodología
```

## Cita

Pendiente de publicación.
