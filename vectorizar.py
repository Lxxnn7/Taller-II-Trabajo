from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

CARPETA_DATOS = Path(__file__).resolve().parent / "data"

df = pd.read_csv(CARPETA_DATOS / "dataset_limpio.csv")

# Reseñas vacias
Columna_texto = "clean_text"
df[Columna_texto] = df[Columna_texto].fillna("")
print("Reseñas vacias tras el postprocesado:", (df[Columna_texto] == "").sum())

X = df[Columna_texto]
Y = df["label"]

# Entrenamiento (train) y testeo (tesst)
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size = 0.2, random_state = 67, stratify = Y
)
print("Entrenamiento:", len(X_train), "| Test:", len(X_test))

# ---- VECTORIZAR ----
vectorizador = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, min_df=2)

X_train_vec = vectorizador.fit_transform(X_train)   # aprende el vocabulario con train
X_test_vec = vectorizador.transform(X_test)         

print("Forma train:", X_train_vec.shape)
print("Forma test:", X_test_vec.shape)

vocabulario = vectorizador.get_feature_names_out()
print("Algunos términos:", vocabulario[:20])

bigramas_negacion = [p for p in vocabulario if p.startswith("not ")]
print("Bigramas con 'not':", len(bigramas_negacion))
print(bigramas_negacion[:20])