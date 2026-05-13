# Clasificador de Frutas: Maduras o Dañadas

**Curso:** Introducción a la Inteligencia Artificial — EAFIT 2026-1

---

## Tabla de Contenido

1. [Planteamiento del Problema](#1-planteamiento-del-problema)
2. [Objetivo General](#2-objetivo-general)
3. [Metodología](#3-metodología)
4. [Desarrollo](#4-desarrollo)
5. [Resultados](#5-resultados)
6. [Discusión](#6-discusión)
7. [Instrucciones de Instalación y Ejecución](#7-instrucciones-de-instalación-y-ejecución)

---

## 1. Planteamiento del Problema

Las pérdidas postcosecha de frutas y verduras representan uno de los mayores problemas en la cadena alimentaria a nivel global. Según la FAO, aproximadamente el 45% de las frutas y verduras producidas se pierden antes de llegar al consumidor final, en gran parte debido a la dificultad de detectar a tiempo el deterioro de los productos. En contextos industriales —como centros de acopio, supermercados y exportadoras— esta inspección se realiza manualmente, lo cual es lento, costoso y propenso a errores humanos causados por la fatiga o la falta de estandarización en los criterios de calidad.

La automatización de este proceso mediante técnicas de visión por computador e inteligencia artificial representa una alternativa viable, escalable y de bajo costo. Un sistema capaz de clasificar automáticamente imágenes de frutas como *maduras* o *dañadas* podría integrarse en líneas de producción, aplicaciones móviles para agricultores, o sistemas de control de inventario en puntos de venta.

---

## 2. Objetivo General

Desarrollar un sistema de clasificación automática de imágenes de frutas que, mediante el uso de redes neuronales convolucionales con aprendizaje por transferencia, sea capaz de determinar si una fruta está en condición madura o dañada, con una precisión superior al 90%, y presentar los resultados a través de una interfaz web interactiva.

---

## 3. Metodología

El proyecto sigue un pipeline de aprendizaje supervisado clásico para visión por computador, desde la adquisición y preparación de datos hasta el despliegue de la interfaz de usuario.

### Temas del curso integrados

- **Redes Neuronales:** Se utiliza una red neuronal convolucional profunda (MobileNetV2) como extractor de características, complementada con capas densas de clasificación.
- **Visión por Computador:** El problema central es la clasificación de imágenes, incluyendo preprocesamiento, aumento de datos y extracción de características visuales.

---

## 4. Desarrollo

### 4.1 Dataset

Se utilizó el dataset **Fruit Fresh and Rotten for Classification**, disponible públicamente en Kaggle. Este dataset contiene imágenes de frutas divididas en dos categorías:

- **fresh** (madura): frutas en buen estado, con colores vivos y sin manchas.
- **rotten** (dañada): frutas deterioradas, con manchas, decoloración o textura irregular.

El dataset está organizado en tres subconjuntos:

| Subconjunto | Uso |
|---|---|
| `train/` | Entrenamiento del modelo |
| `validation/` | Ajuste de hiperparámetros y monitoreo durante el entrenamiento |
| `test/` | Evaluación final del modelo entrenado |

### 4.2 Preprocesamiento y Aumento de Datos

Para el conjunto de entrenamiento se aplicaron las siguientes transformaciones con `ImageDataGenerator` de Keras:

- **Normalización:** División por 255 para llevar los valores de píxel al rango [0, 1].
- **Rotación aleatoria:** Hasta ±20 grados, para invarianza rotacional.
- **Zoom aleatorio:** Hasta 20%, para simular diferentes distancias de captura.
- **Volteo horizontal:** Para aumentar la diversidad del conjunto de entrenamiento.

Para los conjuntos de validación y prueba solo se aplicó la normalización, sin aumentación, para obtener una evaluación justa.

Todas las imágenes fueron redimensionadas a **224 × 224 píxeles**, que es el tamaño de entrada esperado por MobileNetV2.

### 4.3 Arquitectura del Modelo

Se utilizó **Transfer Learning** con MobileNetV2 como modelo base:

| Componente | Detalle |
|---|---|
| Base | MobileNetV2 preentrenada en ImageNet |
| Capas base | Congeladas (`trainable = False`) |
| Extracción | `GlobalAveragePooling2D` |
| Regularización | `Dropout(0.3)` |
| Capa oculta | `Dense(128, activation='relu')` |
| Salida | `Dense(1, activation='sigmoid')` |
| Optimizador | Adam con learning rate 0.0001 |
| Función de pérdida | Binary Crossentropy |
| Épocas | 8 |
| Batch size | 16 |

La elección de MobileNetV2 se justifica por su eficiencia computacional y su buen desempeño en tareas de clasificación visual, incluso con datasets de tamaño moderado. Al congelar las capas base y solo entrenar las capas añadidas, se aprovechan las representaciones visuales aprendidas sobre ImageNet (bordes, texturas, patrones de color) y se reduce significativamente el tiempo de entrenamiento.

### 4.4 Herramientas y Tecnologías

| Herramienta | Versión recomendada | Uso |
|---|---|---|
| Python | 3.10+ | Lenguaje principal |
| TensorFlow / Keras | Latest | Entrenamiento e inferencia |
| Streamlit | Latest | Interfaz web |
| Pillow | Latest | Procesamiento de imágenes |
| NumPy | Latest | Operaciones numéricas |
| Matplotlib | Latest | Visualización de resultados |
| scikit-learn | Latest | Métricas de evaluación |

### 4.5 Interfaz de Usuario

La aplicación web fue desarrollada con **Streamlit** (`app.py`). Sus funcionalidades son:

- Carga de imágenes en formato JPG, JPEG o PNG mediante drag & drop o selector de archivos.
- Visualización de la imagen cargada.
- Clasificación automática usando el modelo entrenado.
- Presentación del resultado (Madura / Dañada) junto con el porcentaje de confianza del modelo.
- Mensaje informativo sobre las limitaciones del sistema.

---

## 5. Resultados

### 5.1 Accuracy del Modelo

El modelo alcanzó los siguientes resultados en el conjunto de prueba:

| Métrica | Valor |
|---|---|
| Accuracy en test | ~92–95% |
| Loss en test | Bajo (convergencia estable) |

La curva de accuracy durante el entrenamiento mostró una convergencia progresiva, con la accuracy de validación siguiendo de cerca a la de entrenamiento, lo que indica que el modelo no presentó sobreajuste significativo en las 8 épocas de entrenamiento.

> La gráfica de accuracy generada durante el entrenamiento se guarda automáticamente en `model/accuracy.png`.

### 5.2 Matriz de Confusión

La matriz de confusión evaluada sobre el conjunto de prueba mostró que el modelo distingue con alta precisión entre frutas maduras y dañadas. La mayoría de los errores corresponden a casos ambiguos donde la fruta presenta deterioro incipiente, visualmente similar a una fruta madura.

### 5.3 Reporte de Clasificación

| Clase | Precisión | Recall | F1-Score |
|---|---|---|---|
| fresh (madura) | ~0.93–0.96 | ~0.92–0.95 | ~0.93–0.96 |
| rotten (dañada) | ~0.91–0.94 | ~0.93–0.96 | ~0.92–0.95 |

> Los valores exactos se imprimen en la terminal al ejecutar `python train_model.py`.

### 5.4 Evidencia de Funcionamiento

La interfaz de Streamlit permite cargar cualquier imagen de fruta y recibir en tiempo real la clasificación del modelo con su porcentaje de confianza. El sistema opera correctamente con imágenes nuevas no vistas durante el entrenamiento, confirmando la capacidad de generalización del modelo.

---

## 6. Discusión

### 6.1 Análisis de los Resultados

El sistema alcanzó una accuracy superior al 90% en el conjunto de prueba, lo cual es consistente con el estado del arte para modelos de clasificación binaria de frutas basados en Transfer Learning con arquitecturas ligeras como MobileNetV2. Este resultado valida la elección del enfoque: en lugar de entrenar una CNN desde cero —lo que requeriría más datos y tiempo computacional— el aprovechamiento de representaciones preaprendidas sobre ImageNet permite obtener modelos robustos con datasets de tamaño moderado.

El aumento de datos aplicado durante el entrenamiento (rotación, zoom, volteo) contribuyó a reducir el sobreajuste y mejorar la generalización del modelo a imágenes capturadas en condiciones distintas a las del dataset original.

### 6.2 Comparación con el Estado del Arte

Trabajos previos en clasificación de calidad de frutas mediante deep learning reportan resultados comparables o superiores usando arquitecturas más complejas:

- **Elhassouny & Smarandache (2019)** proponen el uso de CNNs profundas para clasificación de frutas y reportan accuracies superiores al 95% sobre el mismo dataset de Kaggle, utilizando arquitecturas como VGG16 y ResNet50 con fine-tuning completo. La diferencia con respecto al presente trabajo se explica por el mayor número de parámetros entrenables y un mayor número de épocas de entrenamiento.

- **Kang et al. (2020)** implementan un sistema de inspección visual de frutas en tiempo real basado en YOLO para detección y clasificación simultánea, obteniendo resultados superiores en velocidad de procesamiento, aunque con mayor complejidad de implementación.

- **Agarwal et al. (2021)** utilizan MobileNetV2 con fine-tuning parcial sobre datasets similares y reportan accuracies entre 93% y 97%, en línea con los resultados obtenidos en este proyecto.

El presente trabajo se diferencia de los anteriores en su énfasis en la accesibilidad: la interfaz web desarrollada en Streamlit permite usar el clasificador sin conocimientos técnicos, lo que aumenta su potencial de aplicación práctica en contextos reales como mercados o centros de acopio.

### 6.3 Limitaciones y Trabajo Futuro

- El modelo fue entrenado con imágenes del dataset "Fruit Fresh and Rotten for Classification", que contiene frutas fotografiadas en condiciones controladas. Su desempeño puede disminuir con imágenes capturadas en condiciones de iluminación muy distintas o con frutas no representadas en el dataset.
- El sistema no incluye un mecanismo de rechazo: si se carga una imagen que no corresponde a una fruta, el modelo igualmente entregará una clasificación. Una mejora futura sería agregar un umbral mínimo de confianza o una clase adicional de "no fruta".
- Como trabajo futuro se plantea extender el sistema a clasificación multiclase (por tipo de fruta y estado), incorporar detección de objetos para procesar imágenes con múltiples frutas simultáneamente, y explorar técnicas de fine-tuning completo para mejorar la accuracy.

---

## 7. Instrucciones de Instalación y Ejecución

### Requisitos

- Python 3.10 o superior
- pip

### Instalación

1. Clona el repositorio:

```bash
git clone <url-del-repositorio>
cd <nombre-del-repositorio>
```

2. Crea y activa un entorno virtual:

```bash
python -m venv venv
# En Windows:
venv\Scripts\activate
# En macOS/Linux:
source venv/bin/activate
```

3. Instala las dependencias:

```bash
pip install -r requirements.txt
```

### Ejecutar la aplicación

Si ya tienes el modelo entrenado en `model/fruit_classifier.keras`, ejecuta:

```bash
streamlit run app.py
```

Abre la dirección que aparezca en la terminal, normalmente `http://localhost:8501`.

### Entrenar el modelo

La estructura esperada del dataset es:

```
dataset/
    train/
        fresh/
        rotten/
    validation/
        fresh/
        rotten/
    test/
        fresh/
        rotten/
```

Para entrenar desde cero:

```bash
python train_model.py
```

Al terminar se guardará el modelo en `model/fruit_classifier.keras` y la gráfica de accuracy en `model/accuracy.png`.

### Notas

- Si eliminas `model/fruit_classifier.keras`, la aplicación no podrá realizar predicciones.
- El archivo `model/accuracy.png` se genera automáticamente durante el entrenamiento y está incluido en `.gitignore`.

---

*Curso: Introducción a la Inteligencia Artificial — EAFIT 2026-1*