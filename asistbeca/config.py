"""Configuracion compartida por el notebook, los scripts y la app de Streamlit.

Reune en un solo lugar las rutas, los modelos y los parametros que antes vivian
repartidos entre las celdas 2, 3 y 7 del notebook.
"""

import os

from dotenv import load_dotenv
from llama_index.core.llms import MockLLM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
CHROMA_COLLECTION_NAME = "asistbeca_beca18"

# Corpus en espanol: el modelo de embeddings es multilingue, no uno entrenado en ingles
MODELO_EMBEDDINGS = "intfloat/multilingual-e5-small"
MODELO_LLM = "gemini-flash-latest"

# Chunking: 512 tokens cubren una seccion completa de una pagina de orientacion
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

# Umbral de corte del Flujo 1. Calibrado sobre el indice real: las consultas del
# dominio puntuan entre 0.766 y 0.868, y las ajenas al corpus entre 0.650 y 0.695.
UMBRAL_SIMILITUD = 0.72

TOP_K_FLUJO_1 = 4
TOP_K_COMPARACION = 8


def obtener_api_key() -> str:
    """Lee la API key de Gemini del entorno, de .env o de los secrets de Streamlit."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        # En Streamlit Cloud la clave se configura como secret, no como variable de entorno
        try:
            import streamlit as st

            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            pass

    if not api_key:
        raise RuntimeError(
            "Falta GEMINI_API_KEY. Definirla en .env, como variable de entorno o "
            "como secret de Streamlit."
        )
    return api_key


def configurar(api_key: str = None, requiere_llm: bool = True) -> None:
    """Deja Settings de LlamaIndex listo: embeddings, LLM y chunking.

    Con `requiere_llm` en False no se configura el modelo de lenguaje ni se exige
    la API key. La ingesta y las metricas deterministas solo necesitan el modelo de
    embeddings, que corre en local: pedir la clave para indexar obligaria a
    publicarla en entornos que no la usan, como la reindexacion automatica.

    Es idempotente: volver a llamarla no reconstruye nada si ya esta configurado.
    Importa dentro de la funcion porque cargar torch tarda varios segundos y no
    debe ocurrir por el solo hecho de importar el modulo.
    """
    from llama_index.core import Settings
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    if getattr(Settings, "_asistbeca_configurado", False):
        return

    Settings.embed_model = HuggingFaceEmbedding(
        model_name=MODELO_EMBEDDINGS,
        query_instruction="query: ",  # prefijos que exige la familia E5
        text_instruction="passage: ",
        embed_batch_size=16,
    )
    Settings.node_parser = SentenceSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    if requiere_llm:
        from llama_index.llms.google_genai import GoogleGenAI

        Settings.llm = GoogleGenAI(model=MODELO_LLM,
                                   api_key=api_key or obtener_api_key())
        Settings._asistbeca_configurado = True
    else:
        # Sin un LLM asignado, LlamaIndex recurre a su modelo por defecto y exige
        # una clave de OpenAI. Se asigna un sustituto que falla de forma explicita
        # si alguna ruta lo invoca, en lugar de devolver texto vacio en silencio.
        Settings.llm = _LLMNoDisponible()


class _LLMNoDisponible(MockLLM):
    """Ocupa el lugar del modelo de lenguaje cuando no se configuro."""

    def _fallar(self, *args, **kwargs):
        raise RuntimeError(
            "Esta ejecucion se configuro sin modelo de lenguaje "
            "(configurar(requiere_llm=False)) y algo intento invocarlo."
        )

    complete = chat = stream_complete = stream_chat = _fallar
    predict = structured_predict = _fallar
