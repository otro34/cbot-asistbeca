"""Ingesta del corpus: cargar, limpiar, enriquecer metadata e indexar en Chroma.

Corresponde a las secciones 4 a 8 del notebook. Se ejecuta fuera de linea: la app
no llama a `construir_indice`, solo a `abrir_indice`.
"""

import json
import os
import re
from collections import Counter

from . import config

# Programas cubiertos por la base de conocimiento y su tipo. "Beca Peru" aparece con
# y sin tilde porque ambas formas se usan en los textos de origen; la metadata del
# indice guarda siempre la forma sin tilde (ver ALIAS_PROGRAMAS en flujos.py).
PROGRAMAS = {
    "Beca 18": "beca",
    "Beca Peru": "beca",
    "Beca Perú": "beca",
    "Aliados que Transforman": "beca",
    "Becas de Cooperacion Internacional": "beca",
    "Credito Talento": "credito",
    "Credito Pro": "credito",
}


def limpiar_texto(texto: str):
    """Quita el encabezado y el pie repetidos de los PDF impresos desde el navegador.

    Devuelve (texto_limpio, url_fuente). En los .md la URL viene declarada en la
    cabecera ("Fuente: ..."), asi que tambien se reconoce aqui.
    """
    url_fuente = None
    lineas_limpias = []

    for linea in texto.splitlines():
        limpia = linea.strip()

        # Cabecera de los .md: "Fuente: https://www.pronabec.gob.pe/beca-peru/"
        cabecera = re.match(r"^Fuente:\s*(https?://\S+)$", limpia)
        if cabecera:
            url_fuente = url_fuente or cabecera.group(1)
            continue

        # Pie de pagina impreso: "https://www.gob.pe/474-beca-18-concurso 1/2"
        pie = re.match(r"^(https?://\S+)\s+\d+/\d+$", limpia)
        if pie:
            url_fuente = url_fuente or pie.group(1)
            continue

        # Encabezado impreso: "5/8/26, 1:12 a.m. Beca 18 - Concurso - ..."
        if re.match(r"^\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*[ap]\.m\..*$", limpia):
            continue

        lineas_limpias.append(linea)

    return "\n".join(lineas_limpias).strip(), url_fuente


def detectar_programa(texto_referencia: str):
    """Devuelve (programa, tipo) buscando el nombre de un programa conocido."""
    for nombre, tipo in PROGRAMAS.items():
        if nombre.lower() in texto_referencia.lower():
            return nombre, tipo
    return None, None


def _cargar_mapa_fuentes() -> dict:
    """Mapa nombre_de_archivo -> URL oficial para los PDF de bases.

    Un PDF no lleva su URL de origen dentro del archivo; el script de descarga deja
    este mapa para que el chatbot pueda citar la fuente tambien en esos documentos.
    """
    ruta = os.path.join(config.DATA_DIR, "bases", "fuentes.json")
    if not os.path.exists(ruta):
        return {}
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def extraer_metadata(doc) -> dict:
    """Deriva la metadata de un documento desde su ruta, su nombre y su cabecera."""
    file_path = doc.metadata.get("file_path", "")
    file_name = doc.metadata.get("file_name", "")
    categoria = os.path.basename(os.path.dirname(file_path))  # orientacion | bases | web

    titulo = re.sub(r"\.(pdf|md)$", "", file_name, flags=re.I)
    titulo = re.sub(r"\s*-\s*Orientación.*$", "", titulo).strip()

    modalidad = re.search(r"Modalidad\s+(.+?)(?:\s*-\s*|$)", titulo)  # solo Beca 18

    programa, tipo = detectar_programa(titulo)
    if programa is None:
        programa, tipo = detectar_programa(doc.text[:300])

    return {
        "titulo": titulo,
        "programa": programa,
        "tipo": tipo,
        "modalidad": modalidad.group(1).strip() if modalidad else None,
        "categoria": categoria,
    }


def cargar_documentos(verbose: bool = True) -> list:
    """Carga el corpus desde data/, lo limpia y le agrega la metadata."""
    from llama_index.core import SimpleDirectoryReader

    documentos = SimpleDirectoryReader(
        input_dir=config.DATA_DIR,
        required_exts=[".pdf", ".md"],
        recursive=True,
        exclude=["README.md"],  # documentacion del corpus, no contenido de becas
    ).load_data()

    fuentes_bases = _cargar_mapa_fuentes()

    for doc in documentos:
        texto_limpio, url_fuente = limpiar_texto(doc.text)
        doc.set_content(texto_limpio)  # doc.text es de solo lectura
        doc.metadata.update(extraer_metadata(doc))
        doc.metadata["fuente"] = url_fuente or fuentes_bases.get(
            doc.metadata.get("file_name")
        )
        # Estos campos son ruido dentro del prompt y del texto embebido
        ruido = ["file_path", "file_size", "creation_date", "last_modified_date",
                 "file_type"]
        doc.excluded_llm_metadata_keys = ruido
        doc.excluded_embed_metadata_keys = ruido

    if verbose:
        print(f"Documentos cargados: {len(documentos)}")
        for programa, n in Counter(d.metadata.get("programa") for d in documentos).most_common():
            print(f"  {str(programa):<40} {n:>3}")
        sin_fuente = {d.metadata["file_name"] for d in documentos
                      if not d.metadata.get("fuente")}
        if sin_fuente:
            print(f"Archivos sin URL de fuente: {len(sin_fuente)}")

    return documentos


def construir_indice(documentos: list = None, verbose: bool = True):
    """Reconstruye el indice desde cero: chunking, embeddings e indexado en Chroma.

    Borra la coleccion antes de reconstruirla. Sin ese paso, volver a indexar
    agregaria los mismos chunks encima de los que ya estaban.
    """
    import chromadb
    from llama_index.core import StorageContext, VectorStoreIndex
    from llama_index.vector_stores.chroma import ChromaVectorStore

    # La indexacion no invoca al modelo de lenguaje: solo necesita los embeddings
    config.configurar(requiere_llm=False)
    documentos = documentos if documentos is not None else cargar_documentos(verbose)

    cliente = chromadb.PersistentClient(path=config.CHROMA_DIR)
    try:
        cliente.delete_collection(config.CHROMA_COLLECTION_NAME)
    except Exception:
        pass  # todavia no existia

    coleccion = cliente.get_or_create_collection(config.CHROMA_COLLECTION_NAME)
    indice = VectorStoreIndex.from_documents(
        documentos,
        storage_context=StorageContext.from_defaults(
            vector_store=ChromaVectorStore(chroma_collection=coleccion)
        ),
        show_progress=verbose,
    )

    if verbose:
        print("Vectores indexados en Chroma:", coleccion.count())
    return indice


def abrir_indice(requiere_llm: bool = True):
    """Reabre el indice ya persistido, sin recalcular embeddings.

    Es lo que usan la app y el notebook a partir de la segunda ejecucion. Con
    `requiere_llm` en False se omite el modelo de lenguaje, para las metricas
    deterministas que solo consultan el indice.
    """
    import chromadb
    from llama_index.core import VectorStoreIndex
    from llama_index.vector_stores.chroma import ChromaVectorStore

    config.configurar(requiere_llm=requiere_llm)
    cliente = chromadb.PersistentClient(path=config.CHROMA_DIR)
    coleccion = cliente.get_or_create_collection(config.CHROMA_COLLECTION_NAME)

    if coleccion.count() == 0:
        raise RuntimeError(
            f"La coleccion '{config.CHROMA_COLLECTION_NAME}' esta vacia. "
            "Ejecutar antes: python scripts/reindexar.py"
        )

    return VectorStoreIndex.from_vector_store(
        ChromaVectorStore(chroma_collection=coleccion)
    )
