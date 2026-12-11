import gradio as gr
from inferencia import predecir

app = gr.Interface(
    fn = predecir,
    inputs=gr.Textbox(lines=4, label="Escribí una reseña (en inglés)"),
    outputs=gr.Textbox(label="Sentimiento"),
    title="Análisis de sentimiento",
    description="Modelo BERT pre-entrenado de Hugging Face",
    examples=[
        "This product is amazing, I love it!",
        "It broke after two days. Terrible.",
        "It's okay, nothing special.",
    ],
)

app.launch(server_name="0.0.0.0", server_port=7860)