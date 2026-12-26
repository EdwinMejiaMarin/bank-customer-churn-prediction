# Bank Customer Churn Prediction

Proyecto de machine learning para predecir la **rotación de clientes bancarios (churn)** usando Python y scikit-learn. Incluye análisis exploratorio, ingeniería de características, comparación de cinco modelos con validación cruzada, evaluación en test, importancia de variables y una tubería final guardada con `joblib` lista para predecir clientes nuevos.

## Objetivo

Construir y comparar modelos de clasificación que estimen la probabilidad de que un cliente abandone el banco, e identificar los factores que más influyen en esa decisión.

## Datos

- **Archivo:** `Customer_data.csv` (10.000 clientes, 12 columnas).
- **Variable objetivo:** `churn` (1 = abandona, 0 = permanece). El 20,37 % de los clientes abandona.
- **Variables:** `customer_id`, `credit_score`, `country`, `gender`, `age`, `tenure`, `balance`, `products_number`, `credit_card`, `active_member`, `estimated_salary` y `churn`.
- **Calidad:** sin valores nulos ni duplicados relevantes.

## Flujo del proyecto

1. **Análisis exploratorio:** distribuciones de variables numéricas por churn, pairplot, violin plot de edad, distribución de tenure, tasas de churn por género, país y otras categóricas, mapa de calor de correlaciones y churn según número de productos.
2. **Ingeniería de características:**
   - `balance_per_product`: saldo dividido entre el número de productos.
   - `salary_balance_ratio`: salario estimado dividido entre el saldo.
   - `age_group`: grupos de edad (`0-24`, `25-34`, `35-44`, `45-54`, `55-64`, `65+`).
   - `tenure_bucket`: antigüedad agrupada (`0`, `1-2`, `3-5`, `6-10`, `10+`).
   - `high_balance`: indicador de saldo superior al percentil 75.
3. **Preprocesamiento:** imputación de medianos y moda, escalado estándar para numéricas y codificación one-hot para categóricas, todo dentro de un `ColumnTransformer` y un `Pipeline` de scikit-learn.
4. **División:** 80 % entrenamiento y 20 % test, estratificada por `churn` y con `random_state=42`.
5. **Modelado:** validación cruzada estratificada de 5 pliegues con ROC-AUC para comparar regresión logística, Random Forest, Gradient Boosting, AdaBoost y SVC.
6. **Evaluación final:** se entrena el mejor modelo en todo el conjunto de entrenamiento y se evalúa en el conjunto de test.
7. **Interpretabilidad con SHAP:** al final del notebook se calculan los valores SHAP del modelo (`TreeExplainer`) sobre el conjunto de test y se dibuja un `summary_plot` con dirección e intensidad del impacto de cada variable.

## Resultados

### Comparación con validación cruzada (ROC-AUC)

| Modelo | ROC-AUC medio | Desviación estándar |
|---|---|---|
| Regresión logística | 0,7878 | 0,0245 |
| Random Forest | 0,8476 | 0,0158 |
| **Gradient Boosting** | **0,8650** | **0,0096** |
| AdaBoost | 0,8432 | 0,0131 |
| SVC | 0,8348 | 0,0077 |

### Métricas en el conjunto de test (Gradient Boosting)

| Métrica | Valor |
|---|---|
| Accuracy | 0,8685 |
| Precision | 0,7880 |
| Recall | 0,4840 |
| F1-score | 0,5997 |
| ROC-AUC | 0,8711 |

### Variables más importantes

Las variables con mayor peso en el modelo son `age` (0,365), `products_number` (0,284), `active_member` (0,061), `balance` (0,053) y `country_Germany` (0,052), seguidas de `balance_per_product` (0,049).

## Interpretación con SHAP (en sencillo)

![SHAP summary plot](images/shap_summary.png)

**Cómo leer el gráfico:** cada punto es un cliente del conjunto de test. El eje horizontal indica cuánto empuja ese cliente la predicción hacia **churn** (a la derecha, valor positivo) o hacia **permanecer** (a la izquierda, valor negativo). El color representa el valor de la variable: rojo = valor alto, azul = valor bajo. Las variables están ordenadas de mayor a menor impacto.

**Qué nos dice el modelo, en palabras simples:**

- **Número de productos (`products_number`) es lo que más pesa, y no es lineal:**
  - **2 productos** es la situación más segura: solo el **7,6 %** de esos clientes se van (puntos a la izquierda).
  - **1 producto** sube el riesgo a **27,7 %** (el grupo azul, a la derecha).
  - **3 productos** lo dispara a **82,7 %** y **4 productos** llegan al **100 %** (los puntos rojos más a la derecha).
- **Edad (`age`):** a mayor edad, mayor riesgo. Los clientes que se van tienen en promedio **44,8 años** frente a **37,4** de los que se quedan.
- **País (`country_Germany`):** ser de **Alemania** aumenta claramente la probabilidad de churn (**32,4 %** de churn) frente a Francia o España (**~16 %**).
- **Cliente activo (`active_member`):** los clientes **inactivos** se van casi el doble (**26,9 %**) que los activos (**14,3 %**).
- **Género (`gender_Female`):** las **mujeres** muestran mayor probabilidad de churn en el modelo (**25,1 %** vs **16,5 %** en hombres).
- **Saldo (`balance`, `balance_per_product`):** saldos más altos empujan ligeramente hacia el churn (saldo promedio de quien se va: **91.108** vs **72.745** de quien se queda).
- **Poco impacto:** `tenure`, `credit_card`, `country_Spain` y los grupos de edad más finos casi no mueven la predicción.

**En una frase:** las señales que más aumentan el riesgo son edad avanzada, tener 3 o 4 productos, ser de Alemania, estar inactivo, saldo alto y género femenino; lo que más protege es tener 2 productos y estar activo.

## Estructura del repositorio

```
Bank Customer Churn/
├── Analysis.ipynb            # Notebook completo: EDA, modelado, predicción y SHAP
├── Customer_data.csv         # Dataset (10.000 clientes)
├── best_model_pipeline.pkl   # Pipeline entrenado (preprocesamiento + Gradient Boosting)
├── images/
│   └── shap_summary.png      # Gráfico SHAP de interpretabilidad
├── requirements.txt          # Dependencias de Python
└── README.md
```

## Cómo reproducir

```bash
pip install -r requirements.txt
jupyter notebook Analysis.ipynb
```

El notebook usa rutas relativas, por lo que debe ejecutarse desde la raíz del proyecto. Al final se vuelve a generar `best_model_pipeline.pkl` y se muestra un ejemplo de predicción para un cliente nuevo.

Para cargar el modelo ya entrenado:

```python
import joblib
import pandas as pd

model = joblib.load("best_model_pipeline.pkl")
# X_nuevo debe incluir las mismas columnas de entrada que usa el pipeline
# (sin customer_id y sin churn, con la ingeniería de características aplicada)
```

## Tecnologías

- Python 3
- pandas, NumPy
- matplotlib, seaborn
- scikit-learn
- shap
- joblib
- Jupyter Notebook / Visual Studio Code
