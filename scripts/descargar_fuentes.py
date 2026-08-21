"""Descarga las paginas oficiales de PRONABEC y las guarda como .md en data/web/.

Uso:  .venv/bin/python scripts/descargar_fuentes.py
"""

import os
import re
import time

import requests
from bs4 import BeautifulSoup

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "data", "web")

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

# (slug, titulo, beca, tipo) — el tipo es para los flujos 2 y 4
FUENTES = [
    ("beca-18", "Beca 18", "Beca 18", "beca"),
    ("beca-peru", "Beca Peru", "Beca Peru", "beca"),
    ("aliados-que-transforman", "Aliados que Transforman", "Aliados que Transforman", "beca"),
    ("becas-de-cooperacion-internacional", "Becas de Cooperacion Internacional",
     "Becas de Cooperacion Internacional", "beca"),
    ("credito-talento", "Credito Talento", "Credito Talento", "credito"),
    ("credito-pro", "Credito Pro", "Credito Pro", "credito"),
    ("calendario-becas-pronabec", "Calendario de Becas PRONABEC", None, "calendario"),
    ("concursos-becas-creditos", "Concursos de Becas y Creditos", None, "indice"),
]


def limpiar_html(html: str) -> str:
    """Extrae el texto util de la pagina, sin menus, scripts ni pie de pagina."""
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "header", "footer", "noscript", "form", "iframe"]):
        tag.decompose()

    # El contenido de las paginas de PRONABEC (WordPress) vive en <main> o en .entry-content
    main = soup.find("main") or soup.find(class_="entry-content") or soup.body

    lineas = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th"]):
        texto = " ".join(el.get_text(" ", strip=True).split())
        if not texto or len(texto) < 3:
            continue
        if el.name.startswith("h"):
            nivel = int(el.name[1])
            lineas.append("\n" + "#" * min(nivel + 1, 6) + " " + texto)
        elif el.name == "li":
            lineas.append("- " + texto)
        else:
            lineas.append(texto)

    # Colapsamos lineas repetidas consecutivas (los menus duplicados de WordPress)
    salida, anterior = [], None
    for l in lineas:
        if l != anterior:
            salida.append(l)
        anterior = l

    return "\n".join(salida).strip()


def guardar(slug, titulo, beca, tipo):
    url = f"https://www.pronabec.gob.pe/{slug}/"
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()

    texto = limpiar_html(r.text)

    # Cabecera legible que se indexa junto al texto: asi la cita de fuente (RF05)
    # sale del propio contenido y no depende solo de la metadata.
    cabecera = [
        f"# {titulo}",
        f"Fuente: {url}",
        f"Tipo: {tipo}",
    ]
    if beca:
        cabecera.append(f"Beca o credito: {beca}")

    contenido = "\n".join(cabecera) + "\n\n" + texto + "\n"

    destino = os.path.join(OUT_DIR, f"{slug}.md")
    with open(destino, "w", encoding="utf-8") as f:
        f.write(contenido)

    print(f"OK  {slug}.md  ({len(texto):>6} chars)  {url}")
    return r.text


def buscar_pdfs(html, slug):
    """Reporta los PDF de bases enlazados en la pagina, para descargarlos aparte."""
    soup = BeautifulSoup(html, "html.parser")
    encontrados = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if re.search(r"\.pdf($|\?)", href, re.I):
            encontrados.add((a.get_text(" ", strip=True)[:80], href))
    return encontrados


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    pdfs = {}
    for slug, titulo, beca, tipo in FUENTES:
        try:
            html = guardar(slug, titulo, beca, tipo)
            for item in buscar_pdfs(html, slug):
                pdfs[item[1]] = item[0]
        except Exception as e:
            print(f"ERR {slug}: {e}")
        time.sleep(1)  # no golpeamos el servidor del Estado

    if pdfs:
        print("\nPDFs enlazados encontrados (revisar cuales son bases de concurso):")
        for href, texto in sorted(pdfs.items()):
            print(f"  - {texto} -> {href}")
