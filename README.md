# AsistBeca

Chatbot conversacional que orienta sobre las becas y créditos educativos que otorga el
Estado peruano a través de PRONABEC. El sistema se construye sobre una arquitectura RAG
(Retrieval-Augmented Generation): la información oficial publicada en gob.pe y
pronabec.gob.pe, junto con las bases de concurso en PDF, se indexa en una base vectorial
que el modelo de lenguaje consulta para generar respuestas con cita de la fuente.

**Aplicación desplegada:** https://chatbot-asistbeca-20261.streamlit.app/

Proyecto del curso Diseño de Chatbots Conversacional — Diplomatura en Desarrollo de
Aplicaciones con Inteligencia Artificial.

**Integrantes:** Juan Carlos Romaina, Edgar Córdova Silva, Jorge Ernesto La Chira,
Johan Huamán Castañeda.

## Flujos conversacionales

Cada flujo opera con un procedimiento distinto. La diferencia no está en el tema de la
consulta sino en el mecanismo que produce la respuesta.

| Flujo | Procedimiento | Requerimientos |
|---|---|---|
| 1 — Preguntas y respuestas | Recuperación vectorial sobre el índice completo, umbral de corte y síntesis con cita de la fuente | RF04, RF05 |
| 2 — Elegibilidad por perfil | Sin recuperación vectorial: extracción a un esquema Pydantic y motor de reglas determinista sobre `data/requisitos.json` | RF06, RF07 |
| 3 — Planificación temporal | Aritmética de intervalos sobre `data/calendario.json`; el modelo solo traduce la expresión temporal a un rango de fechas | RF08, RF09 |
| 4 — Comparación entre programas | Recuperación segmentada con filtro por metadata de programa y síntesis estructurada por cuatro dimensiones | RF10 |
| Fallback | Mensaje de fuera de alcance del router, con la lista de lo que el sistema sí puede hacer | RF02 |

Un router basado en el modelo de lenguaje clasifica cada mensaje en una de las cinco
categorías (RF02). Mientras un flujo repregunta, el mensaje siguiente se dirige a ese
flujo sin pasar por el clasificador: una respuesta aislada como "veinte años" o
"en octubre" no admite clasificación fuera de contexto.

## Stack

- **Orquestación RAG:** LlamaIndex
- **Vector store:** Chroma (embebido, persistente en disco)
- **Embeddings:** `intfloat/multilingual-e5-small`
- **Modelo de lenguaje:** Gemini (`gemini-flash-latest`)
- **Interfaz:** Streamlit

## Estructura del repositorio

```
asistbeca/
├── config.py             Rutas, modelos, umbral y arranque de Settings
├── ingesta.py            Cargar, limpiar, enriquecer metadata, construir y abrir el índice
├── flujos.py             Los cuatro flujos, el router y la ventana de chat
└── app.py                Interfaz de chat en Streamlit
scripts/
├── descargar_fuentes.py  Páginas de pronabec.gob.pe  → data/web/
├── descargar_bases.py    Bases de concurso en PDF    → data/bases/
└── reindexar.py          Reconstruye el índice vectorial desde data/
data/
├── orientacion/          10 páginas de orientación de gob.pe en PDF
├── bases/                6 bases oficiales de concurso en PDF (420 páginas) + fuentes.json
├── web/                  8 páginas institucionales en Markdown
├── requisitos.json       Tabla de requisitos del motor de elegibilidad (Flujo 2)
└── calendario.json       Calendario de convocatorias por etapa (Flujo 3)
chroma_db/                Índice vectorial persistido (1238 vectores)
AsistBeca_Avance.ipynb    Notebook del entregable: importa el paquete y lo documenta
docs/                     Documentos de entrega, rúbricas e inventario de fuentes
PLAN.md                   Plan de trabajo y estado frente a la rúbrica
```

El notebook no contiene una copia del código: importa `asistbeca/` y muestra cada
componente con `inspect.getsource`. Lo que se lee en el notebook es el mismo código que
ejecuta la aplicación desplegada.

El índice vectorial se versiona. La aplicación lo lee ya construido y no indexa al
arrancar.

## Ejecución local

Requiere Python 3.10 o superior y una clave de API de Gemini.

1. Crear el entorno virtual e instalar las dependencias:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Copiar `.env.example` a `.env` y colocar la clave:

   ```bash
   cp .env.example .env
   ```

3. Levantar la aplicación:

   ```bash
   streamlit run asistbeca/app.py
   ```

El notebook se abre y ejecuta en orden con el mismo entorno. Ambos reutilizan el índice
de `chroma_db/`, por lo que ninguno recalcula embeddings al arrancar.

## Ejecución en Google Colab

El notebook detecta el entorno. En Colab:

1. Definir `REPO_URL` en la celda de configuración con la URL de este repositorio.
2. Registrar la clave como Secret de Colab con el nombre `GEMINI_API_KEY`.

## Despliegue

La aplicación está desplegada en Streamlit Community Cloud desde este repositorio,
apuntando a `asistbeca/app.py`:

https://chatbot-asistbeca-20261.streamlit.app/

La clave se carga como secret con el nombre `GEMINI_API_KEY`.

El estado de los flujos que repreguntan se mantiene en la sesión de Streamlit: cada
usuario conserva su propia conversación.

## Actualización de la base de conocimiento

El proyecto no entrena ningún modelo. El modelo de embeddings se descarga ya entrenado y
el modelo de lenguaje se consume por API. Al cambiar el corpus se recalculan los vectores
de los documentos, no los pesos de un modelo.

```bash
# 1. Descargar o agregar los documentos
python scripts/descargar_fuentes.py   # páginas de pronabec.gob.pe a data/web/
python scripts/descargar_bases.py     # bases de concurso en PDF a data/bases/

# 2. Si el documento nuevo trae cronograma, registrarlo en data/calendario.json

# 3. Reconstruir el índice
python scripts/reindexar.py
```

`reindexar.py` borra la colección, la reconstruye y compacta el archivo SQLite, que
Chroma no libera al borrar. Toma cerca de un minuto en CPU. El índice está versionado:
incluirlo en el commit cuando cambie.

`descargar_bases.py` genera `data/bases/fuentes.json`, el mapa de procedencia que el
sistema consulta para citar la URL oficial de cada PDF.

## Calibración de la recuperación

El Flujo 1 combina una recuperación top-k fija con k = 4 y un umbral mínimo de score.
La calibración se hizo sobre el índice construido: las consultas del dominio puntúan
entre 0.766 y 0.868, y las ajenas al corpus entre 0.650 y 0.695. El umbral se fijó en
0.72.

La calibración identificó un límite del mecanismo. Una consulta sin correspondencia en el
corpus pero formulada con vocabulario del dominio, como "¿puedo usar Beca 18 para
estudiar en Harvard?", obtiene 0.780, por encima del piso de las consultas válidas. No
existe un umbral que separe ambos casos. El sistema aplica por ello dos capas de control:
el umbral descarta las consultas alejadas del corpus antes de invocar al modelo, y el
prompt restringe la respuesta al contexto recuperado y obliga a declarar cuando la
información no alcanza.

## Limitaciones

- La base de conocimiento se actualiza de forma manual. No hay sincronización con gob.pe.
- El calendario del Flujo 3 cubre del 12/05/2025 al 10/01/2027, con 11 convocatorias y
  51 etapas. Las convocatorias 2027 de Beca 18, Beca Perú, Crédito Talento y Crédito Pro
  no están publicadas por PRONABEC, por lo que no figuran. Ante una consulta posterior a
  esa cobertura, el sistema indica que esas fechas se publican más adelante.
- Los datos de Crédito Talento y Crédito Pro corresponden a la convocatoria 2025. El
  calendario las marca como no vigentes y el Flujo 3 lo advierte en la respuesta.
- Las fechas provienen de las bases publicadas al momento del curado. PRONABEC puede
  modificar el cronograma mediante resolución posterior.
- El sistema no conserva historial entre sesiones.

## Alcance

El chatbot es informativo, no transaccional. No se integra con los sistemas internos de
PRONABEC ni registra postulaciones. Las respuestas tienen carácter orientativo; la
elegibilidad final la determina PRONABEC.
