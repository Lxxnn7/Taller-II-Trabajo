# Partir de una imagen con Python 3.12
FROM python:3.12-slim

# Carpeta de trabajo adentro del contenedor
WORKDIR /app

# Instalar torch (solo CPU) y las demás librerías
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Descargar el modelo BERT al armar la imagen, así no se baja cada vez que arranca
RUN python -c "from transformers import pipeline; pipeline('sentiment-analysis', model='nlptown/bert-base-multilingual-uncased-sentiment')"

# Copiar el código de la app
COPY inferencia.py app.py ./

# Puerto donde escucha Gradio
EXPOSE 7860

# Comando que se ejecuta al arrancar
CMD ["python", "app.py"]

# Para acceder desde Docker
ENV PYTHONUNBUFFERED=1