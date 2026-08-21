"""Ejecuta la evaluacion de AsistBeca e imprime los resultados por componente.

    python scripts/evaluar.py             # todo
    python scripts/evaluar.py --offline   # solo lo que no consume la API de Gemini
    python scripts/evaluar.py --json out.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asistbeca import evaluacion, flujos  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true",
                        help="Omite las evaluaciones que consumen la API")
    parser.add_argument("--json", metavar="RUTA",
                        help="Guarda los resultados en un archivo JSON")
    args = parser.parse_args()

    # Las metricas offline no invocan al modelo de lenguaje, asi que no se exige
    # la API key: permite ejecutarlas en integracion continua sin publicar la clave
    flujos.inicializar(requiere_llm=not args.offline)
    resultados = evaluacion.evaluar_todo(offline=args.offline)

    print("\n" + evaluacion.tabla_resumen(resultados) + "\n")

    for seccion, datos in resultados.items():
        fallos = datos.get("fallos")
        if fallos:
            print(f"--- {seccion}: {len(fallos)} caso(s) sin coincidir ---")
            for fallo in fallos:
                print("   ", fallo)
            print()

    if args.json:
        serializable = {k: {kk: vv for kk, vv in v.items() if kk != "detalle"}
                        for k, v in resultados.items()}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2, default=str)
        print(f"Resultados guardados en {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
