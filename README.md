# MODELO DE ANÁLISIS DE SENTIMIENTO

## Integrantes: Milagros Morán, Brisa Medina, Jesús Giménez, Leandro Levi

## PRIMERA PARTE - CARGA Y LIMPIEZA DEL DATASET

1 - Se carga el API de Amazon con 210.000 reseñas con su ID, Estrellas de valoración y texto correspondiente.

2 - Analizamos la información del Dataset, y detectamos sesgos o errores.

3 - Limpiamos y preprocesamos las reseñas (text), creando una nueva columna con las reseñas tokenizadas.

## SEGUNDA PARTE - VECTORIZACIÓN CON TF-IDF

1 - Se carga el dataset limpio y se reemplazan por texto vacío las reseñas que quedaron sin palabras después del preprocesado

2 - Se separan los datos en entrenamiento (80%) y prueba (20%), manteniendo la misma proporción de cada puntuación en ambos grupos (stratify).

3 - Se vectorizan las reseñas con TF-IDF, que convierte cada texto en un vector numérico donde cada término tiene un peso según cuántas veces aparece en la reseña y qué tan raro es en todo el dataset.

### Decisiones tomadas

- **TF-IDF en lugar de Bag of Words o embeddings:** aprovecha el preprocesado que ya hicimos, es rápido con 210.000 reseñas y permite ver qué palabras influyen en cada puntuación.

- **Separar antes de vectorizar:** el vectorizador aprende el vocabulario solo con los datos de entrenamiento, para que el modelo no "vea" las reseñas de prueba antes de tiempo (data leakage).

- **Bigramas (ngram_range=(1, 2)):** se usan palabras sueltas y pares de palabras, para que expresiones como "not good" se tomen como una unidad. Esto aprovecha la decisión de conservar las negaciones en el preprocesado.

- **max_features=50000:** se conservan los 50.000 términos más frecuentes para que la memoria no explote.

- **min_df=2:** se descartan los términos que aparecen en una sola reseña, que suelen ser errores de tipeo.
