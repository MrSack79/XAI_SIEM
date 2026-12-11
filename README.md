# XAI_SIEM · Modelo XAI multicapa para la interpretabilidad de alertas SIEM

Código y resultados del estudio *"Modelo XAI multicapa para mejorar la interpretabilidad de las alertas generadas por los modelos de IA de la plataforma SIEM en el SOC"* (Universidad Nacional de Ingeniería, FIEE).

![Arquitectura del modelo XAI multicapa](docs/figura1_modelo_xai_multicapa.png)

El modelo tiene tres capas, que se aplican sobre las alertas de un clasificador sin modificar la detección:
1. **Motor XAI tabular:** TreeSHAP, gradientes integrados o KernelSHAP, según el modelo, más una regla verificable ANCHORS.
2. **Generador contextual LLM:** Qwen2.5‑7B, Llama‑3.1‑8B y Mistral‑7B (4 bits, locales), con narrativa en español y técnica MITRE ATT&CK.
3. **Verificador semántico:** BERTScore F1 más un control determinista de cifras, unidades y atributos.

Se evalúa con un diseño pretest/postest pareado por alerta (pretest: LIME y narrativa sin contexto XAI). Las dimensiones son compactitud, estabilidad (J@10) y fidelidad semántica (BERTScore F1 reescalado).

## Resultados principales (GUIDE)

| Hipótesis | Resultado | Decisión |
|---|---|---|
| HE1 · Compactitud | 28,9 → 9,2 % (XGBoost), 31,8 → 15,3 % (FT‑Transformer), 28,7 → 7,5 % (apilamiento); nivel Alto | Se acepta (3/3) |
| HE2 · Estabilidad J@10 | Mejora en XGBoost y FT‑Transformer; no en apilamiento. Sensible a la perturbación de atributos nulos | Parcial (2/3) |
| HE3 · Fidelidad semántica | Postest > pretest en 9/9 celdas, pero nivel Bajo | No se acepta |
| **General** | | **Parcial** |

- *Benchmark* (F1 macro, test): apilamiento 0,765 en GUIDE; LightGBM 0,985 en CICIDS2017.
- Frontera de Pareto F1–latencia: XGBoost + TreeSHAP (418 ms por alerta) es la opción recomendada para operar en línea.
- Control factual de las narrativas: los fallos del postest son casi todos de unidades; no se inventan atributos.
- Análisis exploratorio: la explicación local es específica de cada alerta, pero no más fiel que el top global de atributos en la prueba de borrado (AOPC).

## Datos

| Dataset | Origen | Uso |
|---|---|---|
| GUIDE (Microsoft Security Incident Prediction) | Kaggle, licencia CDLA‑Permissive‑2.0. Copia en el *release* [`datos-v1`](../../releases/tag/datos-v1) | Principal (alertas reales de SOC): desempeño, XAI y narrativas |
| CICIDS2017 corregido (Engelen et al., 2021) | Servidor oficial de los autores (lo descarga el notebook 01) | Solo *benchmark* de desempeño |

CICIDS2017 no se redistribuye en este repositorio.

## Notebooks (Google Colab, en orden)

| Notebook | Fase | Entorno |
|---|---|---|
| `00_publicar_datos_github.ipynb` | Sube los datos crudos de GUIDE al *release* (una sola vez) | CPU |
| `01_datos.ipynb` | F1: limpieza, agregación, redundancia (\|ρ\| ≥ 0,99), mapeo ECS, particiones sin fuga | CPU |
| `02_modelos.ipynb` | F2: 8 modelos en 3 caminos (árboles, redes, híbridos), Optuna, calibración de τ, *benchmark* | T4 (LightGBM en CPU con RAM alta) |
| `03_motor_xai.ipynb` | F3–F6: LIME frente al motor XAI, ANCHORS, compactitud, J@K, texto de referencia | T4 |
| `04_narrativas_llm.ipynb` | Capa 2: narrativas pretest, pretest equitativo y postest; un LLM por sesión | T4 |
| `05_bertscore_verificacion.ipynb` | Capa 3: BERTScore, control determinista, aceptación | T4 |
| `06_estadistica.ipynb` | F7: contraste de HE1–HE3 (Wilcoxon o t, Holm), Friedman, latencias | CPU |
| `07_sensibilidad_y_errores.ipynb` | Exploratorio: J@10 con atributos activos, perturbación mixta, explicaciones de errores | T4 |
| `08_linea_base_global.ipynb` | Exploratorio: explicación local frente al top global (AOPC de borrado) | T4 |
| `09_revision_metodologica.ipynb` | Revisión: ablación de LastVerdict, duplicados de GUIDE, *bootstrap* por incidente, HE3 con pretest equitativo | CPU/T4 |
| `10_control_registro_completo.ipynb` | Revisión: control factual contra el registro completo, tasas de JSON y español | CPU |

Los resultados intermedios se guardan en `MyDrive/XAI_SIEM/`. Cada notebook reanuda donde se quedó si Colab corta la sesión.

## Reproducibilidad

- Semillas: 42, 2024, 999, 7 y 123 en el desempeño (5 en CICIDS2017 y 3 en GUIDE). La fase XAI y las narrativas usan la semilla 42, con 135 alertas por celda según el cálculo de potencia.
- Las versiones exactas de las librerías se registran en `versiones_*.json` en cada fase; `requirements.txt` fija las mínimas.
- Credenciales: solo como Secretos de Colab (`GITHUB_TOKEN`, `KAGGLE_API_TOKEN`, `HF_TOKEN`). Nunca en el código.

## Estructura

```
notebooks/      los 11 notebooks (00–10)
codigo/         xai_siem_comun.py (módulo común generado por el notebook 02)
resultados/     tablas finales (Excel) de los notebooks 06–10
figuras/        figuras del artículo (PNG) y scripts que las generan
docs/           diagrama de la arquitectura
```

| Archivo de `resultados/` | Notebook |
|---|---|
| `f7_hipotesis_3LLM.xlsx` | 06 (HE1–HE3, Friedman, latencias) |
| `f7b_sensibilidad_errores.xlsx` | 07 |
| `f8_linea_base_global.xlsx` | 08 |
| `f9_revision_metodologica.xlsx` | 09 |
| `f10_control_registro_completo.xlsx` | 10 |

## Limitaciones

Evaluación funcional, sin analistas de SOC; GUIDE proviene de un solo proveedor; la fase XAI usa una semilla; los LLM se usan en 4 bits sin ajuste fino. El detalle está en el artículo.

## Cita

Pendiente de publicación.
