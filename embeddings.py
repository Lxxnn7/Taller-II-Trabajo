from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import  accuracy_score, precision_score, recall_score, f1_score, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import gensim.downloader as api
import numpy as np

CARPETA_DATOS = Path(__file__).resolve().parent / "data"
df = pd.read_csv(CARPETA_DATOS / "dataset_limpio.csv")
CARPETA_GRAFICOS = Path(__file__).resolve().parent / "graficos"

# Reseñas vacias
Columna_texto = "clean_text"
df[Columna_texto] = df[Columna_texto].fillna("")
print("Reseñas vacias tras el postprocesado:", (df[Columna_texto] == "").sum())

mapa = {
    0: "negative",
    1: "negative",
    2: "neutral",
    3: "positive",
    4: "positive"
}
df["sentimiento"] = df["label"].map(mapa)
print(df["sentimiento"].value_counts())

X = df[Columna_texto]
Y = df["sentimiento"]

# Entrenamiento (train) y testeo (tesst)
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size = 0.2, random_state = 67, stratify = Y)

print("Entrenamiento:", len(X_train), "| Test:", len(X_test))

# ---- VECTORIZAR ----

FastText = api.load("fasttext-wiki-news-subwords-300")
#print("Vocabulario de FastText:", len(FastText.key_to_index))
#print(FastText.most_similar("excellent"))

def reseña_a_vec(texto):
    palabras = texto.split()
    vectores = [FastText[p] for p in palabras if p in FastText.key_to_index]
    if len(vectores) == 0:
        return np.zeros(300)
    return np.mean(vectores, axis = 0)

X_train_vec = np.array([reseña_a_vec(t) for t in X_train])
X_test_vec = np.array([reseña_a_vec(t) for t in X_test])
print(X_train_vec.shape)
print(X_test_vec.shape)

modelo = LogisticRegression(max_iter=1000)
modelo.fit(X_train_vec, Y_train)
predicciones = modelo.predict(X_test_vec)

accuracy = accuracy_score(Y_test, predicciones)
precision = precision_score(Y_test, predicciones, average="macro")
recall = recall_score(Y_test, predicciones, average="macro")
f1 = f1_score(Y_test, predicciones, average="macro")

print("Accuracy:", accuracy)
print("Precisión:", precision)
print("Recall:", recall)
print("F1 macro:", f1)
print(classification_report(Y_test, predicciones))

ConfusionMatrixDisplay.from_predictions(Y_test, predicciones, cmap="Blues")
plt.title("FastText")
plt.savefig(CARPETA_GRAFICOS / "matriz_FastText.png", dpi=150, bbox_inches="tight")
plt.close()
