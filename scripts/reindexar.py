"""Reconstruye el indice vectorial desde el corpus de data/.

Ejecutar cada vez que cambie el contenido de data/: un PDF nuevo, una pagina
actualizada o una correccion de metadata. Toma cerca de un minuto en CPU.

    python scripts/reindexar.py

No entrena ningun modelo. El modelo de embeddings se descarga ya entrenado; lo
que se recalcula son los vectores de los documentos del proyecto.
"""

import argparse
import os
import shutil
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asistbeca import config, ingesta  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silencioso", action="store_true",
                        help="Omite el detalle del corpus y la barra de progreso")
    args = parser.parse_args()
    verbose = not args.silencioso

    print(f"Corpus:  {config.DATA_DIR}")
    print(f"Indice:  {config.CHROMA_DIR}  (coleccion '{config.CHROMA_COLLECTION_NAME}')")
    print(f"Modelo:  {config.MODELO_EMBEDDINGS}\n")

    inicio = time.time()

    # Se elimina el directorio completo antes de reconstruir. Borrar solo la
    # coleccion deja en disco su directorio HNSW, que Chroma no reutiliza: cada
    # reindexado sumaba unos 2 MB de archivos sin referenciar.
    if os.path.isdir(config.CHROMA_DIR):
        shutil.rmtree(config.CHROMA_DIR)

    ingesta.construir_indice(verbose=verbose)

    # Chroma no libera el espacio dentro del sqlite. Sin compactar, el archivo
    # crece en cada reindexado y el indice se versiona mas pesado de lo que es.
    ruta_sqlite = os.path.join(config.CHROMA_DIR, "chroma.sqlite3")
    antes = os.path.getsize(ruta_sqlite)
    with sqlite3.connect(ruta_sqlite) as conexion:
        conexion.execute("VACUUM")
    despues = os.path.getsize(ruta_sqlite)
    print(f"Compactado: {antes / 1e6:.0f} MB -> {despues / 1e6:.0f} MB")

    print(f"\nListo en {time.time() - inicio:.0f} s.")
    print("Recordatorio: el indice esta versionado. Si cambio, incluirlo en el commit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
