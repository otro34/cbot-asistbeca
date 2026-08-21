"""Evaluacion de AsistBeca por componente.

Cada flujo opera con un procedimiento distinto y admite una metrica distinta. Los
casos de prueba y sus resultados esperados estan en `data/evaluacion.json`, derivados
a mano de las fuentes y de las tablas curadas, no de la salida del sistema.

  Recuperacion (Flujo 1)   acierto del programa en el top-k y cobertura del umbral
  Guarda por umbral        proporcion de consultas ajenas al corpus que se rechazan
  Extraccion (Flujo 2)     exactitud por campo del perfil, contra lo declarado
  Motor de reglas (Flujo 2) exactitud exacta del conjunto de programas elegibles
  Motor de fechas (Flujo 3) exactitud exacta del conteo de etapas y de los programas
  Rango temporal (Flujo 3)  error en dias de la fecha interpretada
  Aislamiento (Flujo 4)     pureza de los pasajes recuperados, con y sin filtro
  Router                    exactitud y matriz de confusion sobre las cinco intenciones

Uso:
    python scripts/evaluar.py            # todo
    python scripts/evaluar.py --offline  # solo lo que no consume la API
"""

import json
import os
from collections import Counter, defaultdict
from datetime import date, timedelta

from . import config, flujos

with open(os.path.join(config.DATA_DIR, "evaluacion.json"), encoding="utf-8") as f:
    CASOS = json.load(f)


def _pct(parte: int, total: int) -> float:
    return 100.0 * parte / total if total else 0.0


# --------------------------------------------------------------------------
# Flujo 1 - recuperacion y guarda por umbral
# --------------------------------------------------------------------------


def evaluar_recuperacion() -> dict:
    """Acierto del programa en el top-k y proporcion de casos sobre el umbral.

    No mide la redaccion de la respuesta, que no tiene una unica forma correcta,
    sino lo que si tiene respuesta conocida: de que programa debe venir el pasaje.
    """
    casos = CASOS["recuperacion"]["casos"]
    aciertos_top1 = aciertos_topk = sobre_umbral = 0
    fallos = []

    for caso in casos:
        nodos = flujos._retriever.retrieve(caso["consulta"])
        programas = [n.node.metadata.get("programa") for n in nodos]
        esperado = caso["programa"]

        if programas and programas[0] == esperado:
            aciertos_top1 += 1
        if esperado in programas:
            aciertos_topk += 1
        else:
            fallos.append((caso["consulta"], esperado, programas[:2]))
        if nodos and max(n.score for n in nodos) >= config.UMBRAL_SIMILITUD:
            sobre_umbral += 1

    return {
        "total": len(casos),
        "precision_top1": _pct(aciertos_top1, len(casos)),
        "recall_topk": _pct(aciertos_topk, len(casos)),
        "sobre_umbral": _pct(sobre_umbral, len(casos)),
        "fallos": fallos,
    }


def evaluar_guarda_umbral() -> dict:
    """Proporcion de consultas ajenas al corpus que el umbral rechaza.

    Mide la primera de las dos capas de control. La segunda es el prompt, que no
    se mide aqui porque su efecto esta en el texto generado.
    """
    consultas = CASOS["recuperacion"]["fuera_de_alcance"]
    rechazadas, detalle = 0, []

    for consulta in consultas:
        nodos = flujos._retriever.retrieve(consulta)
        mejor = max((n.score for n in nodos), default=0.0)
        if mejor < config.UMBRAL_SIMILITUD:
            rechazadas += 1
        detalle.append((consulta, mejor, mejor < config.UMBRAL_SIMILITUD))

    return {
        "total": len(consultas),
        "rechazadas": rechazadas,
        "tasa_rechazo": _pct(rechazadas, len(consultas)),
        "detalle": detalle,
    }


# --------------------------------------------------------------------------
# Flujo 2 - extraccion y motor de reglas
# --------------------------------------------------------------------------


def evaluar_extraccion_perfil() -> dict:
    """Exactitud por campo de la extraccion del perfil (RF06).

    Solo se comparan los campos que el mensaje declara. Un campo no declarado debe
    quedar en null: extraerlo seria inventar un dato del postulante.
    """
    casos = CASOS["extraccion_perfil"]["casos"]
    campos_ok = campos_total = 0
    sin_inventar = 0
    fallos = []

    for caso in casos:
        perfil = flujos.extraer_perfil(caso["mensaje"])
        obtenido = perfil.model_dump()

        for campo, valor_esperado in caso["esperado"].items():
            campos_total += 1
            valor = obtenido[campo]
            igual = (sorted(valor) == sorted(valor_esperado)
                     if isinstance(valor_esperado, list) else valor == valor_esperado)
            if igual:
                campos_ok += 1
            else:
                fallos.append((caso["mensaje"], campo, valor_esperado, valor))

        # Los campos no declarados en el mensaje deben quedar vacios
        no_declarados = [c for c in ("edad", "nivel_estudios", "rendimiento",
                                     "condicion_socioeconomica")
                         if c not in caso["esperado"]]
        if all(obtenido[c] is None for c in no_declarados):
            sin_inventar += 1

    return {
        "total_casos": len(casos),
        "campos_evaluados": campos_total,
        "exactitud_campos": _pct(campos_ok, campos_total),
        "sin_inventar": _pct(sin_inventar, len(casos)),
        "fallos": fallos,
    }


def evaluar_motor_reglas() -> dict:
    """Exactitud exacta del conjunto de programas elegibles.

    El motor es determinista, por lo que la comparacion es de conjunto completo:
    un programa de mas o de menos cuenta como error.
    """
    casos = CASOS["elegibilidad"]["casos"]
    exactos = 0
    fallos = []

    for caso in casos:
        perfil = flujos.Perfil(**caso["perfil"])
        resultado = flujos.evaluar_elegibilidad(perfil)
        obtenido = sorted(r["programa"]["nombre"] for r in resultado["elegibles"])
        esperado = sorted(caso["esperado"])

        if obtenido == esperado:
            exactos += 1
        else:
            fallos.append((caso["nombre"], esperado, obtenido))

    return {
        "total": len(casos),
        "exactos": exactos,
        "exactitud": _pct(exactos, len(casos)),
        "fallos": fallos,
    }


# --------------------------------------------------------------------------
# Flujo 3 - motor de fechas y rango temporal
# --------------------------------------------------------------------------


def evaluar_motor_fechas() -> dict:
    """Exactitud exacta del conteo de etapas y del conjunto de programas.

    Como el motor de reglas, es aritmetica determinista sobre una tabla curada.
    """
    casos = CASOS["planificacion"]["casos"]
    exactos = 0
    fallos = []

    for caso in casos:
        resultados = flujos.buscar_convocatorias_en_rango(
            date.fromisoformat(caso["inicio"]), date.fromisoformat(caso["fin"])
        )
        n = len(resultados)
        programas = sorted({r["programa"] for r in resultados})
        esperados = sorted(caso["programas_esperados"])

        if n == caso["etapas_esperadas"] and programas == esperados:
            exactos += 1
        else:
            fallos.append((caso["nombre"], caso["etapas_esperadas"], n, esperados, programas))

    return {
        "total": len(casos),
        "exactos": exactos,
        "exactitud": _pct(exactos, len(casos)),
        "fallos": fallos,
    }


def evaluar_rango_temporal() -> dict:
    """Error en dias de la fecha interpretada por el LLM (RF08).

    Se mide el desplazamiento respecto de hoy, con una tolerancia por caso: "los
    proximos tres meses" admite 90, 91 o 92 dias segun como se cuenten los meses.
    """
    casos = CASOS["rango_temporal"]["casos"]
    hoy = date.today()
    aciertos = 0
    fallos = []

    for caso in casos:
        rango = flujos.extraer_rango_temporal(caso["mensaje"])

        # Casos sin expresion temporal: el modelo debe devolver null
        if caso.get("sin_rango"):
            if not rango.fecha_inicio and not rango.fecha_fin:
                aciertos += 1
            else:
                fallos.append((caso["mensaje"], "sin rango",
                               f"{rango.fecha_inicio} a {rango.fecha_fin}"))
            continue

        if not rango.fecha_inicio or not rango.fecha_fin:
            fallos.append((caso["mensaje"], "un rango", "null"))
            continue

        tolerancia = caso["tolerancia_dias"]
        esperado_ini = hoy + timedelta(days=caso["inicio_offset_dias"])
        esperado_fin = hoy + timedelta(days=caso["fin_offset_dias"])
        error_ini = abs((date.fromisoformat(rango.fecha_inicio) - esperado_ini).days)
        error_fin = abs((date.fromisoformat(rango.fecha_fin) - esperado_fin).days)

        if error_ini <= tolerancia and error_fin <= tolerancia:
            aciertos += 1
        else:
            fallos.append((caso["mensaje"], f"{esperado_ini} a {esperado_fin}",
                           f"{rango.fecha_inicio} a {rango.fecha_fin}"))

    return {
        "total": len(casos),
        "aciertos": aciertos,
        "exactitud": _pct(aciertos, len(casos)),
        "fallos": fallos,
    }


# --------------------------------------------------------------------------
# Flujo 4 - aislamiento por metadata
# --------------------------------------------------------------------------


def evaluar_aislamiento() -> dict:
    """Pureza de los pasajes recuperados, con y sin el filtro por metadata.

    Pureza es la proporcion de pasajes que pertenecen al programa pedido. Es la
    metrica que corresponde al Flujo 4: si la recuperacion mezcla programas, la
    comparacion los mezcla tambien.
    """
    casos = CASOS["comparacion"]["casos"]
    purezas_sin, purezas_con = [], []
    detalle = []

    for caso in casos:
        programa = caso["programa"]
        top_k = config.TOP_K_COMPARACION

        sin_filtro = flujos._indice.as_retriever(similarity_top_k=top_k).retrieve(
            caso["consulta"]
        )
        con_filtro = flujos.recuperar_por_programa(programa, caso["consulta"], top_k=top_k)

        def pureza(nodos):
            if not nodos:
                return 0.0
            return _pct(sum(1 for n in nodos
                            if n.node.metadata.get("programa") == programa), len(nodos))

        p_sin, p_con = pureza(sin_filtro), pureza(con_filtro)
        purezas_sin.append(p_sin)
        purezas_con.append(p_con)
        detalle.append((caso["consulta"][:50], programa, p_sin, p_con))

    return {
        "total": len(casos),
        "pureza_sin_filtro": sum(purezas_sin) / len(purezas_sin),
        "pureza_con_filtro": sum(purezas_con) / len(purezas_con),
        "detalle": detalle,
    }


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------


def evaluar_router() -> dict:
    """Exactitud y matriz de confusion sobre las cinco intenciones (RF02)."""
    casos = CASOS["router"]["casos"]
    matriz = defaultdict(Counter)
    aciertos = 0
    fallos = []

    for caso in casos:
        obtenido = flujos.clasificar_intencion(caso["mensaje"]).value
        esperado = caso["esperado"]
        matriz[esperado][obtenido] += 1
        if obtenido == esperado:
            aciertos += 1
        else:
            fallos.append((caso["mensaje"], esperado, obtenido))

    return {
        "total": len(casos),
        "aciertos": aciertos,
        "exactitud": _pct(aciertos, len(casos)),
        "matriz": {k: dict(v) for k, v in matriz.items()},
        "fallos": fallos,
    }


# --------------------------------------------------------------------------
# Ejecucion completa
# --------------------------------------------------------------------------

# Las evaluaciones que no consumen la API: solo aritmetica o recuperacion vectorial
OFFLINE = {"motor_reglas", "motor_fechas", "recuperacion", "guarda_umbral", "aislamiento"}


def evaluar_todo(offline: bool = False) -> dict:
    """Ejecuta las evaluaciones y devuelve los resultados por componente."""
    registro = {
        "recuperacion": evaluar_recuperacion,
        "guarda_umbral": evaluar_guarda_umbral,
        "extraccion_perfil": evaluar_extraccion_perfil,
        "motor_reglas": evaluar_motor_reglas,
        "motor_fechas": evaluar_motor_fechas,
        "rango_temporal": evaluar_rango_temporal,
        "aislamiento": evaluar_aislamiento,
        "router": evaluar_router,
    }
    if offline:
        registro = {k: v for k, v in registro.items() if k in OFFLINE}
    return {nombre: funcion() for nombre, funcion in registro.items()}


def tabla_resumen(resultados: dict) -> str:
    """Arma la tabla de resultados en Markdown."""
    filas = [
        ("Flujo 1 — recuperacion", "Programa correcto en el top-4",
         "recall_topk", "recuperacion"),
        ("Flujo 1 — recuperacion", "Programa correcto en la posicion 1",
         "precision_top1", "recuperacion"),
        ("Flujo 1 — guarda", "Consultas ajenas al corpus rechazadas",
         "tasa_rechazo", "guarda_umbral"),
        ("Flujo 2 — extraccion", "Exactitud por campo del perfil",
         "exactitud_campos", "extraccion_perfil"),
        ("Flujo 2 — extraccion", "Casos sin inventar datos no declarados",
         "sin_inventar", "extraccion_perfil"),
        ("Flujo 2 — motor de reglas", "Conjunto de elegibles exacto",
         "exactitud", "motor_reglas"),
        ("Flujo 3 — motor de fechas", "Etapas y programas exactos",
         "exactitud", "motor_fechas"),
        ("Flujo 3 — rango temporal", "Rango interpretado dentro de tolerancia",
         "exactitud", "rango_temporal"),
        ("Flujo 4 — aislamiento", "Pureza sin filtro por metadata",
         "pureza_sin_filtro", "aislamiento"),
        ("Flujo 4 — aislamiento", "Pureza con filtro por metadata",
         "pureza_con_filtro", "aislamiento"),
        ("Router", "Intencion correcta", "exactitud", "router"),
    ]

    lineas = ["| Componente | Metrica | Casos | Resultado |", "|---|---|---|---|"]
    for componente, metrica, clave, seccion in filas:
        if seccion not in resultados:
            continue
        datos = resultados[seccion]
        n = datos.get("total") or datos.get("total_casos")
        lineas.append(f"| {componente} | {metrica} | {n} | {datos[clave]:.1f}% |")
    return "\n".join(lineas)
