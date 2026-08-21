# Base de conocimiento de AsistBeca

Toda la informacion proviene de portales oficiales del Estado peruano
(pronabec.gob.pe y gob.pe/pronabec). Fecha de descarga: 6 de agosto de 2026.

## Estructura

### `orientacion/` — 10 PDF
Paginas de orientacion de gob.pe impresas a PDF por el equipo. Cubren el concurso
Beca 18, sus requisitos y sus 8 modalidades (Ordinaria, CNA y PA, EIB, FF.AA.,
Huallaga, Proteccion, Repared, VRAEM). Es material de resumen, en lenguaje simple.

### `bases/` — 6 PDF (420 paginas)
Bases oficiales de concurso, descargadas con `scripts/descargar_bases.py`.
Es la fuente normativa: requisitos formales, puntajes y cronogramas.

| Archivo | Documento |
|---|---|
| Beca 18 - RDE 33-2026 | Expediente tecnico y bases del concurso Beca 18-2026 |
| Beca 18 - RJ 2254-2026 | Bases del cuarto momento de Beca 18-2026 |
| Beca Peru - RDE 54-2026 | Bases del concurso Beca Peru 2026 |
| Credito Talento - RDE 54-2025 | Bases del concurso Credito Talento |
| Credito Talento - version amigable | Version resumida de las bases |
| Credito Pro - RDE 45-2025 | Bases de la convocatoria Credito Pro |

### `web/` — 8 archivos .md
Paginas de pronabec.gob.pe convertidas a texto con `scripts/descargar_fuentes.py`.
Cada archivo lleva una cabecera con su URL de origen, el tipo (beca / credito /
calendario / indice) y el nombre del programa, para alimentar la metadata.

Programas cubiertos: Beca 18, Beca Peru, Aliados que Transforman, Becas de
Cooperacion Internacional, Credito Talento, Credito Pro, mas el calendario y el
indice de concursos.

## Notas para el Flujo 3 (planificacion temporal)

La pagina `calendario-becas-pronabec` **no contiene fechas en texto**: el calendario
esta publicado como imagen. El calendario historico de convocatorias hay que
construirlo a mano a partir de las secciones "Cronograma" de las paginas de cada
beca y de las bases en `bases/`, que si traen las fechas por etapa.

## Reproducir la descarga

```bash
.venv/bin/python scripts/descargar_fuentes.py   # paginas web -> data/web/
.venv/bin/python scripts/descargar_bases.py     # bases PDF   -> data/bases/
```
