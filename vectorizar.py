from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import  accuracy_score, precision_score, recall_score, f1_score, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

CARPETA_DATOS = Path(__file__).resolve().parent / "data"
CARPETA_GRAFICOS = Path(__file__).resolve().parent / "graficos"
CARPETA_GRAFICOS.mkdir(exist_ok=True)

df = pd.read_csv(CARPETA_DATOS / "dataset_limpio.csv")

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
vectorizadores = {
    "BoW": CountVectorizer(ngram_range = (1, 1), min_df = 2),
    "TF-IDF unigrama": TfidfVectorizer(ngram_range = (1, 1), min_df= 2),
    "TF-IDF bigrama": TfidfVectorizer(ngram_range = (1, 2), min_df= 2)
}

resultados = []

for nombre, vectorizador in vectorizadores.items():
    print(nombre)
    X_train_vec = vectorizador.fit_transform(X_train)
    X_test_vec = vectorizador.transform(X_test)
    print("Vocabulario:", len(vectorizador.vocabulary_))
    print("Forma train:", X_train_vec.shape)

    modelo = LogisticRegression(max_iter=1000)
    modelo.fit(X_train_vec, Y_train)
    predicciones = modelo.predict(X_test_vec)

    accuracy = accuracy_score(Y_test, predicciones)
    precisión = precision_score(Y_test, predicciones, average = "macro")
    recall = recall_score(Y_test, predicciones, average = "macro")
    f1 = f1_score(Y_test, predicciones, average = "macro")

    resultados.append({"Enfoque":nombre, "Vocabulario":len(vectorizador.vocabulary_), "Accuracy": accuracy,
                        "Precisión": precisión, "Recall": recall, "F1 Score": f1})

    ConfusionMatrixDisplay.from_predictions(Y_test, predicciones, cmap = "Blues", normalize = "true")
    plt.title(nombre)
    plt.savefig(CARPETA_GRAFICOS / f"matriz_{nombre}.png", dpi=150, bbox_inches = "tight")
    plt.close()


tabla = pd.DataFrame(resultados)
print(tabla)
print(classification_report(Y_test, predicciones))


    