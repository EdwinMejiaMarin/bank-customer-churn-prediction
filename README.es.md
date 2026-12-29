# Predicción de Churn de Clientes Bancarios

**Español** | [English](README.md)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-AA4A44)
![SHAP](https://img.shields.io/badge/SHAP-Interpretability-8CAAE6)

![ROC-AUC validado con validación cruzada por modelo](images/model_comparison.png)

Estudio de machine learning sobre **10,000 clientes de un banco minorista** que identifica quién podría abandonar la entidad, cuantifica los principales factores de churn y los traduce en acciones de retención. El proyecto compara seis clasificadores —incluyendo **XGBoost**— con validación cruzada estratificada, evalúa el mejor modelo en un conjunto de prueba y explica sus predicciones con SHAP.

---

## Problema de negocio y KPIs

El banco pierde **20.37% de sus clientes** por churn. Las campañas de retención son costosas, así que el análisis se enfoca en:

- **Ranking de riesgo:** ROC-AUC — ¿puede el modelo separar a quienes abandonan de quienes se quedan?
- **Segmentación accionable:** precision y recall en el umbral de decisión, para que el equipo de retención sepa a cuántos clientes contactar y a cuántos churners captura.
- **Explicabilidad:** qué segmentos de clientes concentran el riesgo, para diseñar ofertas específicas.

---

## Resultados principales

| Elemento | Resultado |
|---|---|
| Dataset | 10,000 clientes, 12 columnas, 20.37% churn |
| Mejor modelo (5-fold CV) | **Gradient Boosting — ROC-AUC 0.865** (std 0.010) |
| XGBoost (5-fold CV) | ROC-AUC 0.843 (std 0.013) — evaluado, no es el mejor |
| ROC-AUC en test | **0.871** |
| Accuracy en test | 0.869 |
| Precision / recall / F1 en test | 0.788 / 0.484 / 0.600 |
| Referencia baseline | La clase mayoritaria logra 79.6% de accuracy pero **0% de recall en churn**; un ranking aleatorio tiene ROC-AUC 0.50 |
| Principales variables del modelo | `age` (0.365), `products_number` (0.284), `active_member` (0.061), `balance` (0.053), `country_Germany` (0.052) |

Con el umbral por defecto de 0.5 se detecta cerca del **48% de los churners** en test con una precisión de 78.8%. Como el dataset no tiene ingresos ni costos de campaña, el modelo es una **herramienta de priorización**: bajar el umbral aumenta el recall a costa de más falsos positivos y se puede ajustar a la capacidad del equipo de retención.

---

## Qué impulsa el churn

| Segmento | Tasa de churn | Lectura |
|---|---:|---|
| 2 productos | **7.6%** | Relación más estable — protegerla |
| 1 producto | 27.7% | Oportunidad de venta cruzada |
| 3 productos | 82.7% | Grupo de mayor riesgo; revisar el modelo de producto/relación |
| 4 productos | 100% | Segmento pequeño — validar antes de actuar |
| Edad | 44.8 prom. vs 37.4 | Los clientes de mayor edad abandonan más |
| Alemania | 32.4% vs ~16% en Francia/España | Brecha de retención específica del mercado |
| Miembro inactivo | 26.9% vs 14.3% activo | La reactivación es una palanca directa |
| Mujeres | 25.1% vs 16.5% hombres | Correlación del modelo; auditar fairness antes de usar |
| Balance | 91,108 vs 72,745 | Saldos más altos tienen mayor riesgo |

![Importancia de variables](images/feature_importance.png)

![Resumen SHAP](images/shap_summary.png)

*Resumen SHAP: cada punto es un cliente; los puntos hacia la derecha empujan la predicción hacia el churn. Rojo = valor alto de la variable, azul = bajo. El modelo está dominado por la edad y el número de productos, seguido del estado activo y el balance.*

---

## Recomendaciones

1. **Priorizar clientes con 3–4 productos** para revisión de relación — es la señal más fuerte, pero validar la tasa del 100% en una muestra más grande antes de diseñar ofertas.
2. **Reactivar clientes inactivos** con una campaña de bajo costo; abandonan casi al doble de la tasa de los activos.
3. **Localizar la retención en Alemania** e investigar por qué el churn es casi el doble que en Francia/España.
4. **Vender un segundo producto** a los clientes con un producto y proteger la relación con dos productos.
5. **Ajustar el umbral de decisión** según el presupuesto del equipo de retención y monitorear precision/recall por segmento. No usar género o país como reglas únicas de decisión sin una revisión de fairness.

---

## Limitaciones y siguientes pasos

- Los datos son una **foto estática** de 10,000 clientes: sin historial de transacciones, eventos de permanencia ni respuestas a campañas. Los resultados son asociaciones, no efectos causales.
- El **recall (0.48)** en test implica que más de la mitad de los churners se escapan con el umbral por defecto; los segmentos de 3–4 productos probablemente sean pequeños, por lo que su tasa del 100% necesita validación.
- Siguientes pasos: calibración de probabilidades, selección de umbral sensible al costo, validación cruzada estratificada repetida, auditoría de fairness (género/país), monitoreo de drift, una prueba A/B de retención y una pequeña API de scoring o job batch.

---

## Dataset y método

- **Archivo:** `Customer_data.csv` (10,000 filas; sin nulos relevantes ni duplicados).
- **Target:** `churn` (1 = abandona, 0 = permanece).
- **Feature engineering:** `balance_per_product`, `salary_balance_ratio`, `age_group`, `tenure_bucket`, `high_balance`.
- **Preprocesamiento:** imputación por mediana/moda, escalado estándar y one-hot encoding dentro de un `ColumnTransformer` + `Pipeline` de scikit-learn.
- **Validación:** split estratificado 80/20 (`random_state=42`) y validación cruzada estratificada de 5 folds sobre el conjunto de entrenamiento. Modelos: Logistic Regression, Random Forest, Gradient Boosting, AdaBoost, SVC y XGBoost.

### ROC-AUC en validación cruzada

| Modelo | ROC-AUC medio | Std |
|---|---:|---:|
| Logistic Regression | 0.7878 | 0.0245 |
| Random Forest | 0.8476 | 0.0158 |
| **Gradient Boosting** | **0.8650** | **0.0096** |
| AdaBoost | 0.8432 | 0.0131 |
| XGBoost | 0.8428 | 0.0133 |
| SVC | 0.8348 | 0.0077 |

---

## Estructura del repositorio

```text
bank-customer-churn-prediction/
├── Analysis.ipynb               # EDA, feature engineering, modelos, SHAP
├── Customer_data.csv            # Dataset de 10,000 clientes
├── best_model_pipeline.pkl      # Pipeline entrenado (preprocesamiento + Gradient Boosting)
├── images/
│   ├── model_comparison.png
│   ├── feature_importance.png
│   └── shap_summary.png
├── requirements.txt
└── README.md
```

## Cómo reproducir

```bash
pip install -r requirements.txt
jupyter notebook Analysis.ipynb
```

Ejecutar el notebook desde la raíz del proyecto; las rutas son relativas. Las celdas finales reentrenan y guardan `best_model_pipeline.pkl` y puntúan un cliente nuevo.

```python
import joblib
import pandas as pd

model = joblib.load("best_model_pipeline.pkl")
# X_new debe contener las mismas columnas de entrada crudas usadas por el pipeline
# (sin customer_id ni churn)
```

## Stack

Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · XGBoost · SHAP · joblib · Jupyter Notebook

## Autor

**Edwin Mejía** — [@EdwinMejiaMarin](https://github.com/EdwinMejiaMarin) · [LinkedIn](https://www.linkedin.com/in/edwin-andres-mejia-marin-6a3646368/)
