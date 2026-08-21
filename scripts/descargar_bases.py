"""Descarga las bases oficiales de concurso (PDF) de cada beca y credito.

Son los documentos normativos donde estan los requisitos formales y los
cronogramas; las páinas de orientación solo son resumenes.

Uso:  .venv/bin/python scripts/descargar_bases.py
"""

import json
import os

import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "data", "bases")

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

# (nombre de archivo destino, url)
BASES = [
    ("Beca 18 - RDE 33-2026 - Expediente tecnico y bases del concurso.pdf",
     "https://www.pronabec.gob.pe/wp-content/uploads/2026/02/7778068-rde-n-033-2026-minedu-vmgi-pronabec.pdf"),
    ("Beca 18 - RJ 2254-2026 - Bases cuarto momento.pdf",
     "https://cdn.www.gob.pe/uploads/document/file/10379297/8427540-rj-n-2254-2026-minedu-vmgi-pronabec-dibec.pdf"),
    ("Beca Peru - RDE 54-2026 - Bases del concurso.pdf",
     "https://cdn.www.gob.pe/uploads/document/file/9813806/8019697-rde-n-054-2026-minedu-vmgi-pronabec.pdf"),
    ("Credito Talento - Bases version amigable 2025.pdf",
     "https://cdn.www.gob.pe/uploads/document/file/8183014/6845027-credito-talento-bases-version-amigable-2025.pdf"),
    ("Credito Talento - RDE 54-2025 - Bases del concurso.pdf",
     "https://cdn.www.gob.pe/uploads/document/file/8118936/6803361-rde-n-054-2025-minedu-vmgi-pronabec.pdf"),
    ("Credito Pro - RDE 45-2025 - Bases de la convocatoria.pdf",
     "https://cdn.www.gob.pe/uploads/document/file/8020376/6736649-rde-n-045-2025-minedu-vmgi-pronabec.pdf"),
]


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    descargados = {}
    for nombre, url in BASES:
        destino = os.path.join(OUT_DIR, nombre)
        try:
            r = requests.get(url, headers=HEADERS, timeout=120)
            r.raise_for_status()
            with open(destino, "wb") as f:
                f.write(r.content)
            descargados[nombre] = url
            print(f"OK  {nombre}  ({len(r.content)/1024:.0f} KB)")
        except Exception as e:
            print(f"ERR {nombre}: {e}")

    # Para tracking de las fuentes
    mapa = os.path.join(OUT_DIR, "fuentes.json")
    with open(mapa, "w", encoding="utf-8") as f:
        json.dump(descargados, f, ensure_ascii=False, indent=2)
    print(f"\nMapa de fuentes escrito en {mapa}")
