"""Imprime en Markdown el resumen de la ultima evaluacion.

Lo usa el workflow de integracion continua para publicarlo en el resumen de la
ejecucion. Toma el archivo mas completo que encuentre.
"""

import json
import os

ARCHIVOS = ["resultados-completos.json", "resultados-offline.json"]

CLAVES = [
    ("recall_topk", "programa correcto en el top-k"),
    ("tasa_rechazo", "consultas ajenas rechazadas"),
    ("exactitud_campos", "exactitud por campo"),
    ("exactitud", "exactitud"),
    ("pureza_con_filtro", "pureza con filtro"),
]


def main() -> int:
    archivo = next((a for a in ARCHIVOS if os.path.exists(a)), None)
    if archivo is None:
        print("## Evaluacion\n\nNo se generaron resultados.")
        return 0

    datos = json.load(open(archivo, encoding="utf-8"))
    print("## Resultados de la evaluacion\n")
    print(f"Archivo: `{archivo}`\n")
    print("| Componente | Metrica | Casos | Resultado |")
    print("|---|---|---|---|")

    for nombre, d in datos.items():
        n = d.get("total") or d.get("total_casos") or "—"
        for clave, etiqueta in CLAVES:
            if clave in d:
                print(f"| {nombre} | {etiqueta} | {n} | {d[clave]:.1f}% |")
                break

    fallos = {k: v["fallos"] for k, v in datos.items() if v.get("fallos")}
    if fallos:
        print("\n### Casos sin coincidir\n")
        for seccion, lista in fallos.items():
            print(f"**{seccion}** — {len(lista)} caso(s)\n")
            for f in lista:
                print(f"- `{f}`")
    else:
        print("\nTodos los casos coinciden con el resultado esperado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
