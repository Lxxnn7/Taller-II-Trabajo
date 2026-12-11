# MODELO DE ANÁLISIS DE SENTIMIENTO

## Integrantes: Milagros Morán, Brisa Medina, Jesús Giménez, Ximena Castillo, Lola Bergara, Leandro Levi

Modelo de clasificación de sentimiento (negativo, neutral o positivo) sobre reseñas de productos de Amazon. Se comparan cinco formas de representar el texto: Bag of Words, TF-IDF unigrama, TF-IDF bigrama, embeddings pre-entrenados (FastText) y un pipeline pre-entrenado de Hugging Face (BERT).

---

## ESTRUCTURA DEL REPOSITORIO

| Archivo | Qué hace |
|---|---|
| `dataset.py` | Descarga las 210.000 reseñas de la API y las guarda en `data/dataset.csv` |
| `limpiar.py` | Limpia el dataset y preprocesa el texto; genera `data/dataset_limpio.csv` |
| `vectorizar.py` | Vectoriza con BoW, TF-IDF unigrama y TF-IDF bigrama, entrena y evalúa los tres |
| `embeddings.py` | Vectoriza con embeddings pre-entrenados de FastText, entrena y evalúa |
| `pipeline_hf.py` | Evalúa un modelo BERT pre-entrenado de Hugging Face (sin entrenamiento propio) |
| `inferencia.py` | Motor de inferencia: recibe una reseña nueva y devuelve su sentimiento con el modelo elegido (BERT) |
| `app.py` | Aplicación web con Gradio para hacer inferencias |
| `Dockerfile`, `requirements.txt`, `.dockerignore` | Empaquetan la aplicación en un contenedor Docker |
| `graficos` | Matrices de confusión de cada enfoque |
| `dataset_limpio.csv` | Dataset limpio y preprocesado |

`data/dataset.csv` (datos crudos) no se sube al repositorio: se regenera corriendo `dataset.py`.

---

## PRIMERA PARTE - CARGA Y LIMPIEZA DEL DATASET

### Extracción

1 - Se utilizan las reseñas desde la API de Amazon (`https://amazon-reviews-api-g5ae.onrender.com/reviews`). La API entrega los datos divididos en páginas, así que se recorren todas las páginas con los parámetros `offset` y `limit` (de a 1.000 reseñas por pedido) hasta llegar al total.

2 - Se obtienen **210.000 reseñas**. Cada una tiene:
- `id`: identificador de la reseña.
- `text`: texto de la reseña, en inglés.
- `label`: puntuación de 0 a 4 (equivale a 1 a 5 estrellas).
- `label_text`: la misma puntuación, como texto.

El dataset está perfectamente balanceado: **42.000 reseñas de cada puntuación**.

### Análisis y limpieza

3 - Se detectaron y resolvieron estos problemas:

- **`label_text` es redundante:** repite exactamente el valor de `label`, así que se eliminó.
- **Nulos y textos vacíos:** se revisaron y se eliminan si existen.
- **Duplicados:** no hay filas ni ids duplicados. Sí hay **textos repetidos con distinto id**, pero son reseñas cortas y genéricas ("Absolutely beautiful!", "Better than expected") escritas por personas distintas, a veces con puntuaciones distintas. Se decidió **conservarlas** porque son reseñas legítimas. Además, la detección de duplicados es exacta: "Better than expected" y "Better than expected!" se consideran textos distintos.

### Preprocesamiento

4 - Se crea la columna `clean_text` con el texto preprocesado:
- Se pasa todo a minúsculas.
- Se eliminan números y signos de puntuación.
- Se tokeniza con `word_tokenize` de NLTK.
- Se eliminan las stopwords en inglés y los tokens de una sola letra.

**Decisión clave: se conservan las negaciones.** La lista de stopwords de NLTK incluye "not", "no", "nor" y "never". Si se eliminaran, "not good" quedaría como "good" y la reseña cambiaría de sentido. Por eso se quitaron esas palabras de la lista de stopwords.

---

## SEGUNDA PARTE - VECTORIZACIÓN

El modelo predice si una reseña es **negativa, neutral o positiva**, así que se agrupan las puntuaciones:

| label | Estrellas | Sentimiento |
|---|---|---|
| 0, 1 | 1-2 | negative |
| 2 | 3 | neutral |
| 3, 4 | 4-5 | positive |

Resultado: 84.000 negativas, 42.000 neutrales y 84.000 positivas. Las clases quedan **desbalanceadas en proporción 2 : 2 : 1**, porque neutral agrupa una sola puntuación. Por eso, además de accuracy, se usa **F1 macro**, que le da el mismo peso a las tres clases.

### Separación en entrenamiento y prueba

Se separan los datos en **entrenamiento (80%, 168.000 reseñas)** y **prueba (20%, 42.000 reseñas)** con `train_test_split`, usando:
- `stratify`: mantiene la proporción 2 : 2 : 1 en ambos grupos.
- `random_state=67`: la separación es siempre la misma, y los cinco enfoques se evalúan exactamente sobre las mismas reseñas.

La separación se hace **antes de vectorizar**: el vectorizador aprende el vocabulario solo con los datos de entrenamiento, para que el modelo no "vea" las reseñas de prueba antes de tiempo (data leakage).

### Los cinco enfoques

| Enfoque | Herramienta | Texto que usa | Vocabulario |
|---|---|---|---|
| Bag of Words | `CountVectorizer(ngram_range=(1, 1), min_df=2)` | Preprocesado | 26.662 |
| TF-IDF unigrama | `TfidfVectorizer(ngram_range=(1, 1), min_df=2)` | Preprocesado | 26.662 |
| TF-IDF bigrama | `TfidfVectorizer(ngram_range=(1, 2), min_df=2)` | Preprocesado | 321.206 |
| Embeddings | FastText pre-entrenado (`fasttext-wiki-news-subwords-300`) | Preprocesado | 999.999 |
| Pipeline HF | `nlptown/bert-base-multilingual-uncased-sentiment` | Original | 105.879 |

**Cómo leer los vocabularios:**
- **BoW y TF-IDF unigrama** tienen el mismo vocabulario porque usan las mismas palabras sueltas con el mismo `min_df`. Lo que cambia son los valores: BoW cuenta apariciones y TF-IDF asigna pesos (le baja el peso a las palabras que aparecen en casi todas las reseñas).
- **TF-IDF bigrama** tiene 12 veces más términos porque suma los pares de palabras. Así, "not good" se toma como un término propio.
- **El vocabulario de FastText no sale de las reseñas**: son las palabras que el modelo aprendió de internet. Cada palabra es un vector de 300 números, y cada reseña se representa con el promedio de los vectores de sus palabras.
- **BERT no trabaja con palabras enteras sino con fragmentos (subwords)**, por ejemplo "unhappiness" → "un", "##happi", "##ness". Como el modelo es multilingüe, el vocabulario incluye fragmentos de varios idiomas.

### Decisiones tomadas

- **`min_df=2`:** se descartan los términos que aparecen en una sola reseña, que suelen ser errores de tipeo. No se usa `max_features`, para que el tamaño de vocabulario refleje la diferencia real entre enfoques.
- **FastText en lugar de GloVe:** FastText está pensado para trabajar con fragmentos de palabras, lo que se relaciona con palabras con afijos negativos como "unhappy" o "useless". (La versión descargada con gensim guarda solo palabras completas.)
- **BERT recibe el texto original, sin preprocesar:** al ser un modelo contextual, necesita las oraciones completas, con stopwords y orden de palabras.
- **Modelo de Hugging Face:** se eligió `nlptown/bert-base-multilingual-uncased-sentiment` porque está entrenado con reseñas de productos y predice de 1 a 5 estrellas, igual que nuestra columna `label`. Sus predicciones se pasan a 3 clases con la misma regla (1-2 negativa, 3 neutral, 4-5 positiva).

---

## TERCERA PARTE - ENTRENAMIENTO Y EVALUACIÓN

### Modelo

Para los cuatro primeros enfoques se usa **el mismo clasificador**, `LogisticRegression(max_iter=1000)`, así la única diferencia entre ellos es la vectorización. El pipeline de Hugging Face no se entrena: se usa el modelo tal como viene.

### Resultados sobre el conjunto de prueba (42.000 reseñas)

Precision, recall y F1 se calculan con promedio **macro**.

| Enfoque | Vocabulario | Accuracy | Precision | Recall | F1 macro | Recall neutral |
|---|---|---|---|---|---|---|
| BoW | 26.662 | 0,697 | 0,624 | 0,619 | 0,613 | — |
| TF-IDF unigrama | 26.662 | 0,708 | 0,635 | 0,626 | 0,617 | — |
| TF-IDF bigrama | 321.206 | 0,727 | 0,660 | 0,647 | 0,641 | 0,25 |
| FastText | 999.999 | 0,672 | 0,599 | 0,578 | 0,552 | 0,10 |
| **BERT (HF)** | 105.879 | **0,761** | **0,712** | **0,709** | **0,710** | **0,45** |

### Matrices de confusión

| TF-IDF bigrama | FastText | BERT (HF) |
|---|---|---|
| ![TF-IDF bigrama](graficos/matriz_TF-IDF%20bigrama.png) | ![FastText](graficos/matriz_FastText.png) | ![BERT](graficos/matriz_BERT_HF.png) |

Las matrices de BoW y TF-IDF unigrama están en la carpeta `graficos`. Las de los enfoques clásicos están normalizadas (porcentaje por fila).

### Observaciones

1. **La clase neutral es la más difícil para todos los enfoques.** Tiene la mitad de ejemplos que las otras y normalmente es confusa: una reseña de 3 estrellas suele mezclar cosas buenas y malas ("buena calidad pero llegó tarde").

2. **La accuracy es engañosa con clases desbalanceadas.** En TF-IDF bigrama, la accuracy es 0,727 pero el F1 macro es 0,641: al modelo le va bien con positivas y negativas, pero detecta solo 1 de cada 4 neutrales.

3. **Las neutrales mal clasificadas van más hacia negativa que hacia positiva** en todos los enfoques. Una reseña de 3 estrellas casi siempre incluye alguna queja, y el modelo se basa en esas palabras.

4. **TF-IDF supera a BoW, y los bigramas mejoran a TF-IDF.** Bajar el peso de las palabras comunes ayuda, y los pares de palabras permiten capturar negaciones como "not good". Esto confirma la decisión de conservar las negaciones en el preprocesado.

5. **FastText es el peor enfoque.** Al promediar los vectores, "good" y "not good" quedan casi iguales, y el modelo pierde las negaciones: confunde casi el doble de positivas y negativas entre sí que TF-IDF bigrama. Además, el promedio diluye las palabras importantes entre las de relleno, y detecta solo el 10% de las neutrales.

6. **BERT es el mejor enfoque en todas las métricas, sin haber sido entrenado con nuestros datos.** Al ser un modelo contextual, el significado de cada palabra depende de las demás (por ejemplo, "good" cambia si tiene "not" al lado). Casi no confunde positivas con negativas y es el que mejor detecta las neutrales (45%).

### Modelo elegido: BERT (Hugging Face)

Se eligió el pipeline pre-entrenado **`nlptown/bert-base-multilingual-uncased-sentiment`** por estas razones:

- **Es el mejor en todas las métricas:** F1 macro de 0,710, contra 0,641 del segundo mejor enfoque (TF-IDF bigrama).
- **Es el mejor justo donde fallan los demás:** detecta el 45% de las reseñas neutrales (TF-IDF bigrama, 25%; FastText, 10%) y casi no confunde positivas con negativas, porque al ser contextual entiende las negaciones.
- **Su principal desventaja no afecta a la aplicación:** tarda unos 0,08 segundos por reseña, imperceptible para una app que analiza una reseña por vez.
- **Simplifica la inferencia:** recibe el texto original, así que no hace falta guardar un vectorizador ni replicar el preprocesado.

**Limitaciones:** el modelo pesa unos 670 MB (lo que agranda la imagen de Docker), es más lento que los modelos clásicos y sigue teniendo dificultades con la clase neutral. TF-IDF bigrama sería la alternativa si se necesitara una aplicación muy liviana.

---

## CUARTA PARTE - INFERENCIA Y DESPLIEGUE

### Entrenamiento vs. inferencia

En el **entrenamiento**, el modelo ajusta sus parámetros a partir de los datos. En la **inferencia**, el modelo ya entrenado ("congelado") recibe una reseña nueva y devuelve una predicción. La evaluación sobre las 42.000 reseñas de prueba fue una inferencia **batch**; la aplicación web hace inferencia **online**: una reseña, una respuesta.

### Motor de inferencia (`inferencia.py`)

La función `predecir(texto)` cumple los pasos de un motor de inferencia:

1. **Carga del modelo:** el pipeline de BERT se carga una sola vez, al arrancar.
2. **Validación:** si el texto está vacío, pide que se escriba una reseña.
3. **Preprocesamiento:** no hace falta, BERT recibe el texto original.
4. **Predicción:** el modelo devuelve una cantidad de estrellas (1 a 5).
5. **Postprocesamiento:** las estrellas se convierten en sentimiento (1-2 negativa, 3 neutral, 4-5 positiva).

### Aplicación web (`app.py`)

Usamos **Gradio** para crear una interfaz web: el usuario escribe una reseña en inglés y la aplicación muestra el sentimiento. Incluye reseñas de ejemplo para probarla con un clic. La interfaz llama a `predecir`, así el motor de inferencia queda separado de la interfaz.

### Despliegue con Docker

La aplicación se empaqueta en un **contenedor Docker**, para que funcione igual en cualquier máquina sin instalar nada más que Docker. El `Dockerfile`:

- Parte de una imagen con **Python 3.12**.
- Instala **torch en su versión solo CPU** (mucho más liviana) y las librerías de `requirements.txt` (transformers y gradio).
- **Descarga el modelo BERT al construir la imagen**, para que no se descargue cada vez que arranca el contenedor.
- Copia `inferencia.py` y `app.py` y arranca la aplicación en el puerto 7860.

El archivo `.dockerignore` evita copiar a la imagen los datos, los gráficos y otros archivos que la aplicación no necesita.

---

## CÓMO REPRODUCIRLO

### Análisis y modelos

Requiere **Python 3.12** (algunas librerías, como gensim, que se usa para FastText, todavía no tienen versión para Python 3.14 en Windows) y [Poetry](https://python-poetry.org/).

```
poetry install
poetry run python dataset.py
poetry run python limpiar.py
poetry run python vectorizar.py
poetry run python embeddings.py
poetry run python pipeline_hf.py
```

La primera vez, `embeddings.py` descarga el modelo de **FastText** (~1 GB) y `pipeline_hf.py` descarga el modelo de **BERT** (~670 MB)..

### Aplicación web

**Con Docker** (requiere [Docker Desktop](https://www.docker.com/products/docker-desktop/)):

```
docker build -t sentimiento-app .
docker run -p 7860:7860 sentimiento-app
```

La primera construcción tarda varios minutos, porque descarga Python, torch y el modelo BERT. Después, la aplicación queda disponible en `http://localhost:7860`.

**Sin Docker:**

```
poetry run python app.py
```

