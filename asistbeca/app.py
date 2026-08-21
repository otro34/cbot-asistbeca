"""Interfaz de chat de AsistBeca en Streamlit.

    streamlit run asistbeca/app.py

Reutiliza el mismo codigo de flujos que el notebook. El indice se lee desde
chroma_db/, ya construido; la app no indexa nada al arrancar.
"""

import hashlib
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asistbeca import config, flujos  # noqa: E402

SUGERENCIAS = [
    "Cuales son los requisitos para postular a la modalidad Ordinaria de Beca 18?",
    "Tengo 19 anios, termine el colegio y estoy en pobreza extrema. A que puedo postular?",
    "Que becas tienen alguna etapa abierta los proximos 30 dias?",
    "Compara Beca 18 y Beca Peru",
]

st.set_page_config(page_title="AsistBeca", page_icon="🎓", layout="centered")


def huella_indice() -> str:
    """Identifica la version del indice presente en disco.

    La reindexacion automatica reemplaza el contenido de chroma_db por colecciones
    con identificadores nuevos. Sin esta huella, el cliente de Chroma cacheado
    seguiria apuntando a la coleccion anterior y cada consulta fallaria con
    "Collection [...] does not exist" hasta reiniciar la aplicacion.
    """
    partes = []
    for raiz, directorios, archivos in os.walk(config.CHROMA_DIR):
        directorios.sort()
        for nombre in sorted(archivos):
            ruta = os.path.join(raiz, nombre)
            try:
                partes.append(f"{os.path.relpath(ruta, config.CHROMA_DIR)}:"
                              f"{os.path.getsize(ruta)}")
            except OSError:
                continue
    return hashlib.md5("|".join(partes).encode()).hexdigest()


@st.cache_resource(show_spinner="Cargando la base de conocimiento...")
def cargar_bot(huella: str):
    """Abre el indice y deja los flujos listos. Se cachea entre sesiones.

    El argumento `huella` no se usa dentro: forma parte de la clave de cache, de
    modo que un indice distinto en disco produce una entrada distinta.
    """
    flujos.inicializar()
    return True


def main() -> None:
    st.title("🎓 AsistBeca")
    st.caption(
        "Orientacion sobre las becas y creditos educativos del PRONABEC. "
        "La informacion es referencial: la elegibilidad final la determina el PRONABEC."
    )

    try:
        cargar_bot(huella_indice())
    except Exception as error:
        st.error(f"No se pudo iniciar el asistente: {error}")
        st.stop()

    with st.sidebar:
        st.subheader("Que puedo hacer")
        st.markdown(
            "- **Responder preguntas** sobre requisitos, beneficios y montos\n"
            "- **Evaluar tu perfil** y decirte a que programas podrias postular\n"
            "- **Planificar** que convocatorias tienen etapas en un periodo\n"
            "- **Comparar** dos programas entre si"
        )
        st.divider()
        st.caption(
            f"Calendario: {flujos.COBERTURA_INICIO:%d/%m/%Y} a "
            f"{flujos.COBERTURA_FIN:%d/%m/%Y}"
        )
        st.caption(f"Umbral de recuperacion: {config.UMBRAL_SIMILITUD}")
        if st.button("Nueva conversacion", use_container_width=True):
            st.session_state.pop("bot", None)
            st.session_state.pop("mensajes", None)
            st.rerun()

    # El bot guarda el estado de los flujos que repreguntan, asi que vive en la sesion
    if "bot" not in st.session_state:
        st.session_state.bot = flujos.AsistBeca()
        st.session_state.mensajes = []

    for mensaje in st.session_state.mensajes:
        with st.chat_message(mensaje["rol"]):
            st.markdown(mensaje["texto"])

    if not st.session_state.mensajes:
        st.markdown("**Para empezar:**")
        for i, sugerencia in enumerate(SUGERENCIAS):
            if st.button(sugerencia, key=f"sug_{i}", use_container_width=True):
                st.session_state.pendiente = sugerencia
                st.rerun()

    entrada = st.chat_input("Escribe tu consulta...")
    if "pendiente" in st.session_state:
        entrada = st.session_state.pop("pendiente")

    if entrada:
        st.session_state.mensajes.append({"rol": "user", "texto": entrada})
        with st.chat_message("user"):
            st.markdown(entrada)

        with st.chat_message("assistant"):
            with st.spinner("Consultando las fuentes oficiales..."):
                try:
                    # responder reintenta por su cuenta los fallos transitorios del
                    # proveedor; aqui solo se atiende el caso en que se agotaron
                    respuesta = st.session_state.bot.responder(entrada)
                except Exception as error:
                    if flujos.es_transitorio(error):
                        respuesta = flujos.MENSAJE_SERVICIO_CAIDO
                    elif "does not exist" in str(error):
                        # El indice se reemplazo mientras la aplicacion corria:
                        # se descarta la cache y se reintenta con el nuevo
                        cargar_bot.clear()
                        try:
                            cargar_bot(huella_indice())
                            respuesta = st.session_state.bot.responder(entrada)
                        except Exception as segundo:
                            respuesta = ("La base de conocimiento se actualizo. "
                                         f"Vuelve a cargar la pagina. ({segundo})")
                    else:
                        respuesta = f"Ocurrio un error al procesar la consulta: {error}"
            st.markdown(respuesta)

        st.session_state.mensajes.append({"rol": "assistant", "texto": respuesta})


main()
