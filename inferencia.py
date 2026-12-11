from transformers import pipeline

# 1. CARGAR el modelo (una sola vez, al arrancar)
clasificador = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment",
    truncation=True,
)


def estrellas_a_sentimiento(label):
        estrellas = int(label[0])
        if estrellas <= 2:
            return "negative"
        elif estrellas == 3:
            return "neutral"
        else:
            return "positive"
    


def predecir(texto):
    # 2. VALIDAR
    if texto.strip() == "":
        return "Escribí una reseña"
    
    # 4. PREDECIR
    resultado = clasificador(texto)[0]

    # 5. POSTPROCESAR
    sentimiento = estrellas_a_sentimiento(resultado["label"])
    return sentimiento


if __name__ == "__main__":
    print(predecir("This product is amazing, I love it!"))
    print(predecir("It broke after two days. Terrible."))
    print(predecir("It's okay, nothing special."))