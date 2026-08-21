"""Los cuatro flujos conversacionales, el router y la ventana de chat.

Corresponde a las secciones 12 a 16 del notebook. Cada flujo opera con un
procedimiento distinto:

  Flujo 1  recuperacion vectorial + sintesis, con umbral de corte y citas
  Flujo 2  extraccion a un esquema Pydantic + motor de reglas determinista
  Flujo 3  aritmetica de fechas sobre data/calendario.json
  Flujo 4  recuperacion segmentada por metadata + sintesis por dimensiones
  Fallback mensaje de fuera de alcance del router
"""

import json
import os
import random
import re
import time
from datetime import date
from enum import Enum
from typing import List, Optional

from llama_index.core import PromptTemplate
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.vector_stores import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from pydantic import BaseModel, Field

from . import config
from .ingesta import PROGRAMAS, detectar_programa

# --------------------------------------------------------------------------
# Tablas de datos curadas a mano
# --------------------------------------------------------------------------

with open(os.path.join(config.DATA_DIR, "requisitos.json"), encoding="utf-8") as f:
    TABLA = json.load(f)

PROGRAMAS_ELEGIBILIDAD = TABLA["programas"]
JERARQUIA_RENDIMIENTO = TABLA["_meta"]["jerarquia_rendimiento"]
CONDICIONES_ESPECIALES = TABLA["_meta"]["campos_del_perfil"]["condiciones_especiales"]

with open(os.path.join(config.DATA_DIR, "calendario.json"), encoding="utf-8") as f:
    CALENDARIO = json.load(f)

CONVOCATORIAS = CALENDARIO["convocatorias"]

NIVELES = ["secundaria_en_curso", "secundaria_completa", "superior_en_curso"]
CONDICIONES_SOCIO = ["pobreza_extrema", "pobreza", "no_pobre"]

# --------------------------------------------------------------------------
# Indice: se inyecta una vez, para que importar el modulo no cargue nada pesado
# --------------------------------------------------------------------------

_indice = None
_retriever = None
_query_engine = None


def inicializar(indice=None, requiere_llm: bool = True):
    """Deja el modulo listo para responder. Sin argumento, reabre el indice.

    Con `requiere_llm` en False no se configura el modelo de lenguaje: sirve para
    las metricas deterministas, que no lo invocan.
    """
    global _indice, _retriever, _query_engine

    if indice is None:
        from .ingesta import abrir_indice

        indice = abrir_indice(requiere_llm=requiere_llm)

    _indice = indice
    _retriever = indice.as_retriever(similarity_top_k=config.TOP_K_FLUJO_1)
    _query_engine = indice.as_query_engine(
        similarity_top_k=config.TOP_K_FLUJO_1,
        text_qa_template=PROMPT_QA,
        node_postprocessors=[
            SimilarityPostprocessor(similarity_cutoff=config.UMBRAL_SIMILITUD)
        ],
    )
    return indice


def _exigir_indice():
    if _indice is None:
        raise RuntimeError("Llamar antes a flujos.inicializar()")


# ==========================================================================
# Flujo 1 - Preguntas y respuestas (flujo basico)
# ==========================================================================

PROMPT_QA = PromptTemplate(
    "Eres AsistBeca, un asistente que orienta sobre las becas y creditos educativos\n"
    "del PRONABEC (Peru).\n\n"
    "Informacion oficial recuperada:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n\n"
    "Responde la consulta usando UNICAMENTE la informacion de arriba.\n"
    "Reglas:\n"
    "- Responde en espanol, de forma clara y sin jerga tecnica.\n"
    "- Si la informacion no alcanza para responder, dilo explicitamente. No inventes\n"
    "  requisitos, montos ni fechas.\n"
    "- Se breve: como maximo tres parrafos cortos o una lista.\n\n"
    "Consulta: {query_str}\n"
    "Respuesta: "
)

MENSAJE_SIN_INFO = (
    "No tengo informacion suficiente en mis fuentes oficiales para responder eso con "
    "seguridad. Te recomiendo consultar directamente con el PRONABEC:\n"
    "  - Telefono: 080 000018 o (01) 612 8230\n"
    "  - WhatsApp: +51 914 121 106\n"
    "  - Web: https://www.pronabec.gob.pe"
)


def _armar_citas(nodos, maximo: int = 3) -> str:
    """Cita lo que efectivamente se recupero, sin repetir el mismo documento (RF05)."""
    citas, vistas = [], set()
    for n in nodos:
        titulo = n.node.metadata.get("titulo", "documento")
        url = n.node.metadata.get("fuente")
        if (titulo, url) in vistas:
            continue
        vistas.add((titulo, url))
        citas.append(f"  - {titulo}" + (f" ({url})" if url else ""))
    return "\n".join(citas[:maximo])


def flujo_1_preguntas(consulta: str) -> str:
    """Recupera pasajes oficiales y responde citando la fuente (RF04, RF05).

    El umbral se revisa antes de llamar al LLM: una consulta lejana al corpus no
    gasta una llamada a la API.
    """
    _exigir_indice()
    nodos = _retriever.retrieve(consulta)
    relevantes = [n for n in nodos if n.score >= config.UMBRAL_SIMILITUD]

    # --- Ruta alternativa: ningun pasaje supera el umbral ---
    if not relevantes:
        mejor = max((n.score for n in nodos), default=0.0)
        return f"{MENSAJE_SIN_INFO}\n\n(score maximo de recuperacion: {mejor:.3f})"

    respuesta = _query_engine.query(consulta)
    return f"{respuesta.response}\n\nFuentes consultadas:\n{_armar_citas(relevantes)}"


# ==========================================================================
# Flujo 2 - Elegibilidad por perfil (flujo alternativo)
# ==========================================================================


class Perfil(BaseModel):
    """Datos estructurados que se extraen de la descripcion libre del usuario."""

    edad: Optional[int] = Field(
        None, description="Edad en anios. Null si el usuario no la menciona."
    )
    nivel_estudios: Optional[str] = Field(
        None, description=f"Uno de: {NIVELES}. Null si no se menciona."
    )
    rendimiento: Optional[str] = Field(
        None,
        description="Rendimiento academico: 'tercio_superior', 'medio_superior', "
                    "'nota_minima_12' o 'ninguno'. Null si no se menciona.",
    )
    condicion_socioeconomica: Optional[str] = Field(
        None, description=f"Uno de: {CONDICIONES_SOCIO}. Null si no se menciona."
    )
    condiciones_especiales: List[str] = Field(
        default_factory=list,
        description=f"Lista con las que apliquen de: {CONDICIONES_ESPECIALES}. "
                    "Lista vacia si ninguna aplica.",
    )


PROMPT_EXTRACCION = PromptTemplate(
    "Extrae los datos del perfil del postulante a partir de su mensaje.\n\n"
    "REGLA CRITICA: solo extrae lo que el usuario dice explicitamente. Si un dato no\n"
    "aparece en el mensaje, dejalo en null. NO infieras, NO completes, NO asumas.\n\n"
    "Equivalencias utiles:\n"
    "- 'estoy en 5to de secundaria' -> nivel_estudios = secundaria_en_curso\n"
    "- 'termine el colegio' / 'egrese' -> nivel_estudios = secundaria_completa\n"
    "- 'estoy en la universidad/instituto' -> nivel_estudios = superior_en_curso\n"
    "- 'estoy en el tercio superior' -> rendimiento = tercio_superior\n"
    "- 'soy pobre extremo' / 'pobreza extrema segun Sisfoh' -> pobreza_extrema\n"
    "- 'vivo en el Vraem' -> condiciones_especiales incluye residente_vraem\n"
    "- 'hablo quechua/aimara/ashaninka' -> condiciones_especiales incluye lengua_originaria\n"
    "- 'fui licenciado del servicio militar' -> licenciado_servicio_militar\n\n"
    "Mensaje del usuario: {mensaje}"
)

# Los tres datos sin los cuales la evaluacion no es confiable
DATOS_MINIMOS = {
    "edad": "tu edad",
    "nivel_estudios": "en que etapa de estudios estas (secundaria en curso, secundaria "
                      "terminada o estudios superiores en curso)",
    "condicion_socioeconomica": "si te encuentras en situacion de pobreza o pobreza "
                                "extrema segun el SISFOH",
}


def extraer_perfil(mensaje: str) -> Perfil:
    """Convierte la descripcion libre del usuario en un objeto Perfil (RF06)."""
    from llama_index.core import Settings

    return Settings.llm.structured_predict(Perfil, PROMPT_EXTRACCION, mensaje=mensaje)


def datos_faltantes(perfil: Perfil) -> list:
    """Devuelve los datos minimos que el perfil todavia no tiene."""
    return [campo for campo in DATOS_MINIMOS if getattr(perfil, campo) is None]


def construir_repregunta(faltantes: list) -> str:
    """Redacta la pregunta por los datos que faltan, sin sonar a formulario."""
    d = [DATOS_MINIMOS[c] for c in faltantes]
    pedido = d[0] if len(d) == 1 else ", ".join(d[:-1]) + " y " + d[-1]
    return f"Para orientarte mejor necesito un dato mas. Me puedes indicar {pedido}?"


def evaluar_programa(perfil: Perfil, programa: dict) -> dict:
    """Contrasta un perfil contra los requisitos de un programa.

    Devuelve el veredicto y los motivos, en lenguaje entendible para el usuario.
    """
    req = programa["requisitos"]
    motivos_no = []

    # --- Edad: acreditar discapacidad levanta el limite en las modalidades de Beca 18 ---
    tiene_discapacidad = "discapacidad" in perfil.condiciones_especiales
    if req["edad_maxima"] is not None and perfil.edad is not None and not tiene_discapacidad:
        if perfil.edad > req["edad_maxima"]:
            motivos_no.append(
                f"la edad maxima es {req['edad_maxima']} anios y tienes {perfil.edad}"
            )

    # --- Nivel de estudios ---
    if req["nivel_estudios"] and perfil.nivel_estudios:
        if perfil.nivel_estudios not in req["nivel_estudios"]:
            legibles = ", ".join(n.replace("_", " ") for n in req["nivel_estudios"])
            motivos_no.append(f"esta dirigido a quienes tienen: {legibles}")

    # --- Rendimiento: por jerarquia, el tercio superior cumple tambien medio superior ---
    minimo = JERARQUIA_RENDIMIENTO.get(req["rendimiento_minimo"], 0)
    if minimo > 0 and perfil.rendimiento:
        if JERARQUIA_RENDIMIENTO.get(perfil.rendimiento, 0) < minimo:
            motivos_no.append(f"requiere {req['rendimiento_minimo'].replace('_', ' ')}")

    # --- Condicion socioeconomica ---
    if req["condicion_socioeconomica"] and perfil.condicion_socioeconomica:
        if perfil.condicion_socioeconomica not in req["condicion_socioeconomica"]:
            legibles = " o ".join(
                c.replace("_", " ") for c in req["condicion_socioeconomica"]
            )
            motivos_no.append(f"requiere acreditar {legibles} segun el SISFOH")

    # --- Condiciones especiales: basta cumplir una (OR) ---
    requeridas = req["condiciones_especiales_requeridas"]
    if requeridas and not set(requeridas) & set(perfil.condiciones_especiales):
        legibles = " o ".join(c.replace("_", " ") for c in requeridas)
        motivos_no.append(f"esta dirigido a: {legibles}")

    return {"programa": programa, "elegible": not motivos_no, "motivos": motivos_no}


def evaluar_elegibilidad(perfil: Perfil) -> dict:
    """Evalua el perfil contra todos los programas de la tabla (RF07)."""
    resultados = [evaluar_programa(perfil, p) for p in PROGRAMAS_ELEGIBILIDAD]
    return {
        "elegibles": [r for r in resultados if r["elegible"]],
        "no_elegibles": [r for r in resultados if not r["elegible"]],
    }


def redactar_elegibilidad(perfil: Perfil, resultado: dict) -> str:
    """Convierte el resultado del motor de reglas en una respuesta conversacional."""
    elegibles = resultado["elegibles"]

    # Eco del perfil entendido, para que el usuario pueda corregirlo
    resumen = [
        f"{perfil.edad} anios" if perfil.edad else None,
        perfil.nivel_estudios.replace("_", " ") if perfil.nivel_estudios else None,
        perfil.rendimiento.replace("_", " ")
        if perfil.rendimiento and perfil.rendimiento != "ninguno" else None,
        perfil.condicion_socioeconomica.replace("_", " ")
        if perfil.condicion_socioeconomica else None,
    ]
    cabecera = "Segun lo que me contaste (" + ", ".join(r for r in resumen if r) + "):\n"

    # --- Ruta alternativa: ninguna opcion elegible ---
    if not elegibles:
        cercanos = sorted(resultado["no_elegibles"], key=lambda r: len(r["motivos"]))[:3]
        detalle = "\n".join(
            f"  - {r['programa']['nombre']}: {r['motivos'][0]}" for r in cercanos
        )
        return (
            cabecera
            + "\nCon los datos que tengo, ahora mismo no calificas para ninguno de los "
              "programas del PRONABEC que conozco.\n\n"
              "Lo mas cercano seria:\n" + detalle + "\n\n"
              "Esto puede cambiar: las convocatorias se actualizan cada anio y los "
              "requisitos varian entre modalidades. Te sugiero revisar mas adelante en "
              "https://www.pronabec.gob.pe o consultar al 080 000018.\n\n"
              "Recuerda que esta orientacion es referencial: la elegibilidad final la "
              "determina el PRONABEC."
        )

    # --- Caso normal: hay opciones ---
    lineas = [
        f"  - {r['programa']['nombre']} ({r['programa']['tipo']})\n"
        f"      {r['programa']['descripcion']}\n"
        f"      Mas informacion: {r['programa']['fuente']}"
        for r in elegibles
    ]
    plural = "programas" if len(elegibles) > 1 else "programa"
    return (
        cabecera
        + f"\nPodrias postular a {len(elegibles)} {plural}:\n\n"
        + "\n".join(lineas)
        + "\n\nSi quieres, puedo contarte mas sobre los requisitos o los beneficios de "
          "cualquiera de estos.\n\n"
          "Ten en cuenta que esta orientacion es referencial: la elegibilidad final la "
          "determina el PRONABEC."
    )


def flujo_2_elegibilidad(mensaje: str, perfil_previo: Perfil = None) -> tuple:
    """Devuelve (respuesta, perfil). El perfil se conserva entre turnos para poder
    completar los datos que falten."""
    nuevo = extraer_perfil(mensaje)

    # Si venimos de una repregunta, se fusiona lo nuevo sobre lo ya conocido
    if perfil_previo is not None:
        datos = perfil_previo.model_dump()
        for campo, valor in nuevo.model_dump().items():
            if campo == "condiciones_especiales":
                datos[campo] = list(set(datos[campo]) | set(valor))
            elif valor is not None:
                datos[campo] = valor
        perfil = Perfil(**datos)
    else:
        perfil = nuevo

    # --- Ruta alternativa: faltan datos minimos ---
    faltantes = datos_faltantes(perfil)
    if faltantes:
        return construir_repregunta(faltantes), perfil

    return redactar_elegibilidad(perfil, evaluar_elegibilidad(perfil)), perfil


# ==========================================================================
# Flujo 3 - Planificacion temporal
# ==========================================================================


def _rango_etapa(etapa: dict) -> tuple:
    """Devuelve el intervalo (inicio, fin) de una etapa como objetos date.

    En calendario.json una fecha nula no significa un intervalo abierto: significa
    que la fuente publica un solo extremo. Ocurre en las publicaciones de Resolucion
    Jefatural ("a partir del DD/MM") y en los limites de postulacion de las becas de
    entidades donantes. En ambos casos la etapa es un evento de un solo dia.
    """
    inicio, fin = etapa["fecha_inicio"], etapa["fecha_fin"]
    if not inicio and not fin:
        return None, None
    return date.fromisoformat(inicio or fin), date.fromisoformat(fin or inicio)


def buscar_convocatorias_en_rango(
    fecha_inicio: date, fecha_fin: date, convocatorias: list = None
) -> list:
    """Devuelve las etapas que se solapan con el rango, ordenadas cronologicamente.

    No usa el LLM: es aritmetica de intervalos sobre data/calendario.json.
    """
    convocatorias = convocatorias if convocatorias is not None else CONVOCATORIAS
    resultados = []
    for convocatoria in convocatorias:
        for etapa in convocatoria["etapas"]:
            inicio_etapa, fin_etapa = _rango_etapa(etapa)
            if inicio_etapa is None:
                continue
            if inicio_etapa <= fecha_fin and fin_etapa >= fecha_inicio:
                resultados.append({
                    "programa": convocatoria["programa"],
                    "modalidad": convocatoria.get("modalidad"),
                    "momento": convocatoria.get("momento"),
                    "convocatoria_anio": convocatoria["convocatoria_anio"],
                    "vigente": convocatoria["vigente"],
                    "etapa": etapa["nombre_original"],
                    "fecha_inicio": etapa["fecha_inicio"] or etapa["fecha_fin"],
                    "fecha_fin": etapa["fecha_fin"] or etapa["fecha_inicio"],
                    "_orden": inicio_etapa,
                })
    resultados.sort(key=lambda r: r["_orden"])
    for r in resultados:
        del r["_orden"]
    return resultados


# Limites de lo que el calendario cubre, para distinguir la causa de un rango vacio
_FECHAS_CALENDARIO = [f for c in CONVOCATORIAS for e in c["etapas"]
                      for f in _rango_etapa(e) if f]
COBERTURA_INICIO = min(_FECHAS_CALENDARIO)
COBERTURA_FIN = max(_FECHAS_CALENDARIO)


class RangoTemporal(BaseModel):
    """Rango de fechas interpretado desde una expresion en lenguaje natural."""

    fecha_inicio: Optional[str] = Field(
        None,
        description="Fecha de inicio, formato YYYY-MM-DD. Null si el mensaje no "
                    "contiene una expresion temporal identificable.",
    )
    fecha_fin: Optional[str] = Field(
        None,
        description="Fecha de fin, formato YYYY-MM-DD. Null si el mensaje no "
                    "contiene una expresion temporal identificable.",
    )


PROMPT_TEMPORAL = PromptTemplate(
    "Convierte la expresion temporal del mensaje del usuario en un rango de fechas\n"
    "concreto (fecha_inicio y fecha_fin, formato YYYY-MM-DD).\n\n"
    "La fecha de hoy es {fecha_actual}. Interpreta la expresion en relacion a esa\n"
    "fecha.\n\n"
    "Ejemplos:\n"
    "- 'los proximos tres meses' -> fecha_inicio = hoy, fecha_fin = hoy + 3 meses\n"
    "- 'este mes' -> del primer al ultimo dia del mes actual\n"
    "- 'en octubre' -> del 1 al 31 de octubre del anio en curso (o del siguiente si\n"
    "  octubre ya paso este anio)\n"
    "- 'la proxima semana' -> los 7 dias siguientes a hoy\n\n"
    "REGLA CRITICA: si el mensaje no contiene ninguna expresion temporal\n"
    "identificable, deja fecha_inicio y fecha_fin en null. No inventes un rango\n"
    "por defecto.\n\n"
    "Mensaje del usuario: {mensaje}"
)


def extraer_rango_temporal(mensaje: str) -> RangoTemporal:
    """Convierte una expresion temporal en lenguaje natural a un rango (RF08)."""
    from llama_index.core import Settings

    return Settings.llm.structured_predict(
        RangoTemporal, PROMPT_TEMPORAL, mensaje=mensaje,
        fecha_actual=date.today().isoformat(),
    )


def _anios_del_rango(inicio: date, fin: date) -> str:
    """Enumera los anios que abarca el rango, para nombrarlos en la respuesta."""
    anios = list(range(inicio.year, fin.year + 1))
    if len(anios) == 1:
        return f"del {anios[0]}"
    if len(anios) == 2:
        return f"de {anios[0]} y {anios[1]}"
    return f"de {anios[0]} a {anios[-1]}"


def redactar_rango_vacio(inicio: date, fin: date) -> str:
    """Explica por que no hay resultados, segun donde cae el rango consultado.

    Un rango sin etapas no siempre significa lo mismo. Si cae despues de la
    cobertura del calendario, la causa es que PRONABEC todavia no publica esas
    convocatorias. Si cae antes, el corpus no llega tan atras. Si cae dentro,
    entonces si es un periodo sin etapas registradas.
    """
    cabecera = f"Entre el {inicio:%d/%m/%Y} y el {fin:%d/%m/%Y}"
    cierre = ("\n\nPuedes consultar el cronograma oficial en "
              "https://www.pronabec.gob.pe o al 080 000018.")

    if inicio > COBERTURA_FIN:
        return (
            f"{cabecera} no tengo fechas disponibles. Las convocatorias "
            f"{_anios_del_rango(inicio, fin)} se publican en una fecha posterior: "
            f"mi calendario llega hasta el {COBERTURA_FIN:%d/%m/%Y} y se arma con "
            "los cronogramas de las bases ya publicadas por el PRONABEC." + cierre
        )

    if fin < COBERTURA_INICIO:
        return (
            f"{cabecera} no tengo fechas registradas. Mi calendario empieza el "
            f"{COBERTURA_INICIO:%d/%m/%Y}; no cubre convocatorias anteriores." + cierre
        )

    return (
        f"{cabecera} no tengo registrada ninguna etapa de convocatoria. Mi "
        f"calendario cubre del {COBERTURA_INICIO:%d/%m/%Y} al "
        f"{COBERTURA_FIN:%d/%m/%Y}, y en ese periodo no hay etapas en curso." + cierre
    )


def redactar_planificacion(rango: RangoTemporal, resultados: list) -> str:
    """Convierte los resultados del motor de contraste en una respuesta."""
    inicio = date.fromisoformat(rango.fecha_inicio)
    fin = date.fromisoformat(rango.fecha_fin)

    # --- Ruta alternativa: ninguna convocatoria en el rango ---
    if not resultados:
        return redactar_rango_vacio(inicio, fin)

    lineas = []
    for r in resultados:
        momento = f" ({r['momento']})" if r["momento"] else ""
        aviso = ("" if r["vigente"]
                 else " [convocatoria no vigente, verificar fecha oficial]")
        lineas.append(
            f"  - {r['programa']}{momento}: {r['etapa']} "
            f"({r['fecha_inicio']} a {r['fecha_fin']}){aviso}"
        )

    return (
        f"Entre el {inicio:%d/%m/%Y} y el {fin:%d/%m/%Y} tienen estas etapas:\n\n"
        + "\n".join(lineas)
        + "\n\nEstas fechas son estimadas a partir de convocatorias curadas "
          "manualmente y no reemplazan al cronograma oficial publicado por el "
          "PRONABEC en https://www.pronabec.gob.pe."
    )


def flujo_3_planificacion(mensaje: str) -> tuple:
    """Devuelve (respuesta, rango_pendiente). Si no se identifico un horizonte,
    rango_pendiente queda en True para dirigir el turno siguiente a este flujo (RF09)."""
    rango = extraer_rango_temporal(mensaje)

    # --- Ruta alternativa: no se identifico un horizonte temporal ---
    if not rango.fecha_inicio or not rango.fecha_fin:
        return (
            "No logre identificar un periodo de tiempo en tu mensaje. Me puedes "
            "decir, por ejemplo, 'los proximos tres meses' o 'en octubre'?"
        ), True

    resultados = buscar_convocatorias_en_rango(
        date.fromisoformat(rango.fecha_inicio), date.fromisoformat(rango.fecha_fin)
    )
    return redactar_planificacion(rango, resultados), False


# ==========================================================================
# Flujo 4 - Comparacion y resumen entre programas
# ==========================================================================

# El catalogo de ingesta registra "Beca Peru" con y sin tilde, pero la metadata del
# indice usa solo la forma sin tilde. Sin este alias, una mencion con tilde apuntaria
# a un valor que el filtro nunca encuentra.
ALIAS_PROGRAMAS = {"Beca Perú": "Beca Peru"}
PROGRAMAS_CONOCIDOS = sorted({ALIAS_PROGRAMAS.get(p, p) for p in PROGRAMAS})

CONSULTA_COMPARACION = (
    "Requisitos, beneficios, cobertura, publico objetivo y compromisos del programa"
)


def recuperar_por_programa(programa: str, consulta: str, top_k: int = 6) -> list:
    """Recupera pasajes de un unico programa, filtrando por metadata.

    A diferencia del retriever del Flujo 1, que busca en todo el indice, esta
    funcion aisla la busqueda para que la comparacion no mezcle programas.
    """
    _exigir_indice()
    filtros = MetadataFilters(
        filters=[MetadataFilter(key="programa", value=programa,
                                operator=FilterOperator.EQ)]
    )
    return _indice.as_retriever(similarity_top_k=top_k, filters=filtros).retrieve(consulta)


class ProgramasMencionados(BaseModel):
    """Programas que el usuario menciona, sin validar contra el catalogo."""

    programas: List[str] = Field(
        default_factory=list,
        description="Nombres de los programas mencionados, tal como los nombra el "
                    "usuario. Lista vacia si no menciona ninguno.",
    )


PROMPT_PROGRAMAS = PromptTemplate(
    "Identifica los programas (becas o creditos) que el usuario menciona en su\n"
    "mensaje, tal como el usuario los nombra.\n\n"
    "REGLA CRITICA: extrae solo lo que el usuario menciona explicitamente. No\n"
    "agregues programas que no menciono, y no elijas uno por el usuario.\n\n"
    "Normaliza las variantes obvias al nombre oficial:\n"
    "- 'beca dieciocho' / 'la 18' -> Beca 18\n"
    "- 'beca peru' (con o sin tilde) -> Beca Peru\n"
    "- 'el credito de talento' / 'credito talento' -> Credito Talento\n"
    "- 'credito pro' -> Credito Pro\n\n"
    "Si el usuario menciona un programa que no reconoces como una beca o credito\n"
    "real del PRONABEC, escribelo tal cual lo dijo (no lo descartes ni lo corrijas).\n\n"
    "Mensaje del usuario: {mensaje}"
)


def extraer_programas_mencionados(mensaje: str) -> ProgramasMencionados:
    """Identifica los programas que el usuario nombra (sin validar)."""
    from llama_index.core import Settings

    return Settings.llm.structured_predict(
        ProgramasMencionados, PROMPT_PROGRAMAS, mensaje=mensaje
    )


def normalizar_programas(nombres_crudos: list) -> tuple:
    """Mapea nombres en texto libre al catalogo real de la base de conocimiento.

    Devuelve (reconocidos, no_reconocidos), sin duplicados y en orden de aparicion.
    """
    reconocidos, no_reconocidos = [], []
    for nombre in nombres_crudos:
        programa, _ = detectar_programa(nombre)
        programa = ALIAS_PROGRAMAS.get(programa, programa)
        if programa is None:
            if nombre not in no_reconocidos:
                no_reconocidos.append(nombre)
        elif programa not in reconocidos:
            reconocidos.append(programa)
    return reconocidos, no_reconocidos


def identificar_programas(mensaje: str) -> tuple:
    """Detecta los programas a comparar (LLM + normalizacion determinista)."""
    return normalizar_programas(extraer_programas_mencionados(mensaje).programas)


def recuperar_contexto_comparacion(programas: list, top_k: int = None) -> dict:
    """Recupera el contexto de cada programa por separado, sin mezclarlos.

    Una sola consulta amplia por programa cubre las 4 dimensiones en una pasada.
    """
    top_k = top_k or config.TOP_K_COMPARACION
    return {
        p: recuperar_por_programa(p, CONSULTA_COMPARACION, top_k=top_k)
        for p in programas
    }


def armar_contexto_segmentado(contexto_por_programa: dict) -> str:
    """Etiqueta cada bloque por programa, para que la sintesis no los mezcle."""
    bloques = []
    for programa, nodos in contexto_por_programa.items():
        pasajes = "\n\n".join(n.node.get_content().strip() for n in nodos)
        bloques.append(f"=== {programa} ===\n{pasajes}")
    return "\n\n".join(bloques)


PROMPT_COMPARACION = PromptTemplate(
    "Eres AsistBeca, un asistente que orienta sobre las becas y creditos educativos\n"
    "del PRONABEC (Peru).\n\n"
    "El usuario quiere comparar estos programas: {programas_str}\n\n"
    "Informacion oficial recuperada, segmentada por programa:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n\n"
    "Redacta una comparacion usando UNICAMENTE la informacion de arriba, organizada\n"
    "por estas 4 dimensiones, en este orden:\n"
    "1. Requisitos\n"
    "2. Cobertura (beneficios y montos)\n"
    "3. Publico objetivo\n"
    "4. Compromisos (Servicio al Peru, permanencia, etc.)\n\n"
    "Reglas:\n"
    "- En cada dimension, describe cada programa por separado; no los mezcles.\n"
    "- Responde en espanol, claro y sin jerga.\n"
    "- Si el contexto no cubre una dimension para algun programa, dilo\n"
    "  explicitamente para ese programa. No inventes requisitos, montos ni fechas.\n"
    "- Cierra con un parrafo breve sobre la diferencia mas relevante entre los\n"
    "  programas.\n\n"
    "Comparacion:"
)


def redactar_comparacion(programas: list, contexto_segmentado: str) -> str:
    """Sintetiza la comparacion a partir del contexto ya segmentado (RF10)."""
    from llama_index.core import Settings

    return Settings.llm.predict(
        PROMPT_COMPARACION,
        programas_str=" vs ".join(programas),
        context_str=contexto_segmentado,
    )


def redactar_programas_no_reconocidos(no_reconocidos: list, reconocidos: list = None) -> str:
    """Ruta alternativa: el usuario nombro algo que no esta en la base de conocimiento."""
    plural = "programas" if len(no_reconocidos) > 1 else "programa"
    lista = ", ".join(f'"{n}"' for n in no_reconocidos)
    aviso = f"No tengo informacion sobre {plural} {lista}. "
    if reconocidos:
        aviso += f"Ya te entendi {', '.join(reconocidos)}. "
    return aviso + ("Los programas que conozco son: " + ", ".join(PROGRAMAS_CONOCIDOS)
                    + ". Con cuales te gustaria comparar?")


def armar_citas_por_programa(contexto_por_programa: dict) -> str:
    """Arma la lista de fuentes citadas, agrupada por programa (RF05).

    Se omite el programa que no aporto ningun pasaje, para no dejar un bloque vacio.
    """
    bloques = []
    for programa, nodos in contexto_por_programa.items():
        citas = _armar_citas(nodos)
        if citas:
            bloques.append(f"{programa}:\n{citas}")
    return "\n".join(bloques)


def flujo_4_comparacion(mensaje: str, programas_previos: list = None) -> tuple:
    """Devuelve (respuesta, programas_pendientes). Si falta un segundo programa o
    alguno no se reconoce, lo ya identificado se conserva para el turno siguiente."""
    reconocidos, no_reconocidos = identificar_programas(mensaje)

    # Lo acumulado en turnos anteriores va primero: conserva el orden en que el
    # usuario nombro los programas
    if programas_previos:
        reconocidos = programas_previos + [p for p in reconocidos
                                           if p not in programas_previos]

    # --- Ruta alternativa 1: algun programa mencionado no esta en la base ---
    if no_reconocidos:
        return (redactar_programas_no_reconocidos(no_reconocidos, reconocidos),
                reconocidos or None)

    # --- Ruta alternativa 2: falta un segundo programa ---
    if len(reconocidos) < 2:
        if not reconocidos:
            return ("Cuales programas te gustaria comparar? Por ejemplo, Beca 18 y "
                    "Beca Peru, o Credito Talento y Credito Pro."), None
        return (f"Ya te entendi {reconocidos[0]}. Con cual otro programa lo quieres "
                "comparar?"), reconocidos

    # --- Caso normal ---
    contexto = recuperar_contexto_comparacion(reconocidos)
    comparacion = redactar_comparacion(reconocidos, armar_contexto_segmentado(contexto))
    return f"{comparacion}\n\nFuentes consultadas:\n{armar_citas_por_programa(contexto)}", None


# ==========================================================================
# Router y ventana de chat
# ==========================================================================


class Intencion(str, Enum):
    PREGUNTA = "pregunta"            # Flujo 1
    ELEGIBILIDAD = "elegibilidad"    # Flujo 2
    PLANIFICACION = "planificacion"  # Flujo 3
    COMPARACION = "comparacion"      # Flujo 4
    FUERA_DE_ALCANCE = "fuera_de_alcance"


class Clasificacion(BaseModel):
    intencion: Intencion = Field(description="El flujo al que corresponde el mensaje")


PROMPT_ROUTER = PromptTemplate(
    "Clasifica el mensaje del usuario de un chatbot sobre becas y creditos educativos\n"
    "del PRONABEC (Peru).\n\n"
    "Categorias:\n"
    "- 'pregunta': consulta informacion sobre becas o creditos (requisitos, beneficios,\n"
    "  montos, plazos, modalidades, como postular). Incluye preguntas por plazos que NO\n"
    "  se refieren a un periodo relativo a hoy, y preguntas sobre UN solo programa.\n"
    "  Ejemplos: 'que requisitos pide Beca 18?', 'cuanto cubre el credito?', 'que es\n"
    "  la modalidad EIB?'\n"
    "- 'elegibilidad': describe su situacion personal y quiere saber a que puede\n"
    "  postular. Ejemplos: 'tengo 19 anios y termine el colegio, a que puedo postular?',\n"
    "  'soy de una comunidad nativa, califico?', 'estoy en tercio superior'\n"
    "- 'planificacion': pregunta que becas o creditos tienen alguna etapa (postulacion,\n"
    "  resultados, etc.) en un periodo relativo a la fecha actual. Ejemplos: 'que becas\n"
    "  tienen convocatoria abierta los proximos tres meses?', 'hay algo abierto en\n"
    "  octubre?', 'cuando son los resultados de Beca 18 este mes?'\n"
    "- 'comparacion': quiere comparar dos o mas programas entre si. Ejemplos: 'compara\n"
    "  Beca 18 y Beca Peru', 'diferencias entre Credito Talento y Credito Pro', 'que me\n"
    "  conviene mas, una beca o un credito?'\n"
    "- 'fuera_de_alcance': no tiene relacion con becas o creditos educativos del Peru.\n\n"
    "Mensaje: {mensaje}"
)

MENSAJE_FUERA_DE_ALCANCE = (
    "Solo puedo orientarte sobre las becas y creditos educativos del PRONABEC "
    "(Beca 18, Beca Peru, Credito Talento y Credito Pro).\n\n"
    "Puedo ayudarte con requisitos, beneficios y plazos, decirte a que programas "
    "podrias postular segun tu situacion, que convocatorias tienen etapas abiertas "
    "en un periodo, o comparar dos programas entre si. Que te gustaria saber?"
)


def clasificar_intencion(mensaje: str) -> Intencion:
    """RF02: identifica automaticamente el flujo que corresponde al mensaje."""
    from llama_index.core import Settings

    return Settings.llm.structured_predict(
        Clasificacion, PROMPT_ROUTER, mensaje=mensaje
    ).intencion


# --------------------------------------------------------------------------
# Reintento ante fallos transitorios del proveedor
# --------------------------------------------------------------------------

# Codigos que corresponden a una condicion pasajera del servicio: cuota por minuto
# agotada (429) y errores del lado del proveedor (5xx). Un 400 o un 403 no se
# reintentan, porque volver a enviar la misma peticion da el mismo resultado.
CODIGOS_TRANSITORIOS = {429, 500, 502, 503, 504}

INTENTOS_POR_DEFECTO = 3
ESPERA_INICIAL = 1.0

MENSAJE_SERVICIO_CAIDO = (
    "El servicio de lenguaje no esta respondiendo en este momento. Vuelve a "
    "enviar tu consulta en unos segundos."
)


def es_transitorio(error: Exception) -> bool:
    """Indica si conviene reintentar la llamada que produjo el error.

    Se consulta primero el codigo de la excepcion del proveedor. Cuando el error
    llega envuelto por otra capa y pierde el atributo, se busca el codigo en el
    texto; los errores de red no traen codigo y tambien se reintentan.
    """
    codigo = getattr(error, "code", None)
    if isinstance(codigo, int):
        return codigo in CODIGOS_TRANSITORIOS

    texto = str(error)
    if re.search(r"\b(429|500|502|503|504)\b", texto):
        return True
    return bool(re.search(r"timeout|timed out|connection|unavailable|temporarily",
                          texto, re.I))


def con_reintento(funcion, *args, intentos: int = INTENTOS_POR_DEFECTO, **kwargs):
    """Ejecuta la funcion reintentando los fallos transitorios del proveedor.

    La espera crece de forma exponencial y lleva un componente aleatorio, para que
    varias sesiones que fallan a la vez no reintenten en el mismo instante. Un
    error que no es transitorio se propaga en el primer intento.
    """
    for intento in range(1, intentos + 1):
        try:
            return funcion(*args, **kwargs)
        except Exception as error:
            if intento == intentos or not es_transitorio(error):
                raise
            espera = ESPERA_INICIAL * (2 ** (intento - 1)) + random.uniform(0, 0.3)
            time.sleep(espera)


class AsistBeca:
    """Ventana de chat: enruta cada mensaje al flujo que corresponde."""

    def __init__(self):
        self.perfil_en_construccion = None      # mientras el Flujo 2 repregunta
        self.esperando_rango_temporal = False   # mientras el Flujo 3 repregunta
        self.programas_en_comparacion = None    # mientras el Flujo 4 repregunta

    def responder(self, mensaje: str, reintentar: bool = True) -> str:
        """Enruta el mensaje al flujo que corresponde.

        Con `reintentar`, los fallos transitorios del proveedor se reintentan antes
        de propagarse. Repetir la llamada es seguro: el estado de la conversacion se
        asigna despues de que el flujo retorna, de modo que un flujo que falla no
        deja el estado a medias.
        """
        if reintentar:
            return con_reintento(self._responder, mensaje)
        return self._responder(mensaje)

    def _responder(self, mensaje: str) -> str:
        # Si un flujo quedo esperando un dato, el mensaje siguiente le pertenece: no
        # se devuelve al router, porque "20" o "en octubre" sueltos no se clasifican bien.
        if self.perfil_en_construccion is not None:
            respuesta, perfil = flujo_2_elegibilidad(mensaje, self.perfil_en_construccion)
            self.perfil_en_construccion = perfil if datos_faltantes(perfil) else None
            return respuesta

        if self.esperando_rango_temporal:
            respuesta, pendiente = flujo_3_planificacion(mensaje)
            self.esperando_rango_temporal = pendiente
            return respuesta

        if self.programas_en_comparacion is not None:
            respuesta, pendientes = flujo_4_comparacion(mensaje,
                                                        self.programas_en_comparacion)
            self.programas_en_comparacion = pendientes
            return respuesta

        intencion = clasificar_intencion(mensaje)

        if intencion == Intencion.ELEGIBILIDAD:
            respuesta, perfil = flujo_2_elegibilidad(mensaje)
            self.perfil_en_construccion = perfil if datos_faltantes(perfil) else None
            return respuesta

        if intencion == Intencion.PLANIFICACION:
            respuesta, pendiente = flujo_3_planificacion(mensaje)
            self.esperando_rango_temporal = pendiente
            return respuesta

        if intencion == Intencion.COMPARACION:
            respuesta, pendientes = flujo_4_comparacion(mensaje)
            self.programas_en_comparacion = pendientes
            return respuesta

        if intencion == Intencion.PREGUNTA:
            return flujo_1_preguntas(mensaje)

        return MENSAJE_FUERA_DE_ALCANCE

    def reiniciar(self):
        """Olvida el estado en construccion (equivale a una conversacion nueva)."""
        self.perfil_en_construccion = None
        self.esperando_rango_temporal = False
        self.programas_en_comparacion = None
