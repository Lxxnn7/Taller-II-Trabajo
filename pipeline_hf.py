from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import  accuracy_score, precision_score, recall_score, f1_score, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import gensim.downloader as api
import numpy as np
from transformers import pipeline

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

textos_test = df.loc[X_test.index, "text"]

clasificador = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment",
    truncation=True,
)
print("Vocabulario:", clasificador.tokenizer.vocab_size)

resultados = clasificador(textos_test.tolist(), batch_size=16)

print(resultados[:3])

def estrellas_a_sentimiento(label):
    estrellas = int(label[0])
    if estrellas <= 2:
        return "negative"
    elif estrellas == 3:
        return "neutral"
    else:
        return "positive"

predicciones = [estrellas_a_sentimiento(r["label"]) for r in resultados]

#print(predicciones)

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
plt.title("BERT (HF)")
plt.savefig(CARPETA_GRAFICOS / "matriz_BERT_HF.png", dpi=150, bbox_inches="tight")
plt.close()