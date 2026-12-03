"""
Interfaz del Vendaje Inteligente (Streamlit).

Ejecutar:   streamlit run app.py

Fuentes de datos:
  * Demo (sin ESP32): genera lecturas simuladas para probar la interfaz.
  * MQTT: recibe las lecturas que publica el ESP32 (Wokwi o placa real) y le
    devuelve el estado calculado por la IA para encender sus LED.
"""
import json
import queue
import random
import time

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import export_text

from procesamiento import (COLORES, ESTADOS, FEATURES, Procesador,
                           entrenar_modelo)

st.set_page_config(page_title="Vendaje inteligente", page_icon="🩹",
                   layout="wide")

DEMO = "Demo (sin ESP32)"
MQTT = "MQTT (Wokwi / ESP32)"
ESCENARIOS = {"Normal": (34.4, 66.0),
              "Subida térmica": (38.0, 66.0),
              "Humedad alta": (34.4, 86.0)}


# --------------------------------------------------------------------------
# Modelo (se entrena una sola vez) y receptor MQTT (un hilo por configuración)
# --------------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    return entrenar_modelo()


class Receptor:
    """Cliente MQTT en segundo plano: deja las lecturas en una cola."""

    def __init__(self, broker, puerto, id_disp):
        import paho.mqtt.client as mqtt

        self.cola = queue.Queue()
        self.conectado = False
        self.ultimo_rx = None
        self.t_lectura = f"vendaje/{id_disp}/lectura"
        self.t_estado = f"vendaje/{id_disp}/estado"
        cid = f"streamlit-{id_disp}-{random.randint(0, 0xFFFF):04x}"
        self.cliente = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                   client_id=cid)
        self.cliente.on_connect = self._on_connect
        self.cliente.on_disconnect = self._on_disconnect
        self.cliente.on_message = self._on_message
        self.cliente.connect_async(broker, int(puerto), keepalive=30)
        self.cliente.loop_start()

    def _on_connect(self, cliente, userdata, flags, rc, props=None):
        self.conectado = not rc.is_failure
        cliente.subscribe(self.t_lectura)

    def _on_disconnect(self, cliente, userdata, flags, rc, props=None):
        self.conectado = False

    def _on_message(self, cliente, userdata, msg):
        try:
            datos = json.loads(msg.payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return
        self.ultimo_rx = time.time()
        self.cola.put(datos)

    def publicar_estado(self, codigo):
        self.cliente.publish(self.t_estado, str(int(codigo)))


@st.cache_resource
def obtener_receptor(broker, puerto, id_disp):
    return Receptor(broker, puerto, id_disp)


# --------------------------------------------------------------------------
# Estado de la sesión
# --------------------------------------------------------------------------
modelo, metricas = cargar_modelo()
ss = st.session_state
ss.setdefault("proc", Procesador(modelo))
ss.setdefault("t_demo", 0)
ss.setdefault("niv_t", 34.4)
ss.setdefault("niv_h", 66.0)
ss.setdefault("pico", False)

# --------------------------------------------------------------------------
# Barra lateral
# --------------------------------------------------------------------------
st.sidebar.header("Fuente de datos")
modo = st.sidebar.radio("Modo", [DEMO, MQTT], label_visibility="collapsed")
receptor = None

if modo == MQTT:
    broker = st.sidebar.text_input("Broker MQTT", "broker.hivemq.com")
    puerto = st.sidebar.number_input("Puerto", 1, 65535, 1883)
    id_disp = st.sidebar.text_input(
        "ID del dispositivo", "vendaje-demo-CAMBIAR",
        help="Debe ser IDÉNTICO al ID_DISP del firmware. Usa uno único: el "
             "broker público lo comparte todo el mundo.")
    receptor = obtener_receptor(broker, puerto, id_disp.strip())
    st.sidebar.caption(f"Escucha: `{receptor.t_lectura}`  \n"
                       f"Responde en: `{receptor.t_estado}`")
else:
    st.sidebar.selectbox("Escenario", list(ESCENARIOS), key="escenario")
    if st.sidebar.button("Inyectar pico anómalo (85 °C)"):
        ss.pico = True
    st.sidebar.toggle("Pausar", key="pausa")

if st.sidebar.button("Reiniciar sesión"):
    ss.proc.reiniciar()
    ss.t_demo, ss.niv_t, ss.niv_h = 0, 34.4, 66.0

st.sidebar.divider()
st.sidebar.caption("Prototipo académico. Los estados NO son un diagnóstico "
                   "clínico ni detectan infección.")


# --------------------------------------------------------------------------
# Lectura de datos nuevos
# --------------------------------------------------------------------------
def lecturas_demo():
    if ss.get("pausa"):
        return []
    obj_t, obj_h = ESCENARIOS[ss.get("escenario", "Normal")]
    ss.niv_t += float(np.clip(obj_t - ss.niv_t, -0.8, 0.8))
    ss.niv_h += float(np.clip(obj_h - ss.niv_h, -4.0, 4.0))
    temp = ss.niv_t + np.random.normal(0, 0.1)
    hum = ss.niv_h + np.random.normal(0, 0.4)
    if ss.pico:
        temp, ss.pico = 85.0, False
    ss.t_demo += 5                     # 1 lectura/s = 5 s de tiempo simulado
    return [{"t": ss.t_demo, "temp": round(temp, 2), "hum": round(hum, 2),
             "ok": 1}]


def lecturas_mqtt(rec):
    salida = []
    while True:
        try:
            salida.append(rec.cola.get_nowait())
        except queue.Empty:
            return salida


# --------------------------------------------------------------------------
# Monitor (se refresca solo cada segundo)
# --------------------------------------------------------------------------
@st.fragment(run_every=1.0)
def monitor(modo, rec):
    proc = ss.proc
    nuevas = lecturas_demo() if modo == DEMO else lecturas_mqtt(rec)
    for m in nuevas:
        ok = m.get("ok", 1) == 1
        temp = m.get("temp") if ok else None
        hum = m.get("hum") if ok else None
        origen = "Simulado (demo)" if modo == DEMO else "ESP32 / Wokwi"
        reg = proc.agregar(m.get("t", len(proc.registros) * 5), temp, hum,
                           origen)
        if rec is not None:                    # devuelve el estado al ESP32
            rec.publicar_estado(reg["Estado"])

    df = proc.tabla()
    if df.empty:
        if modo == MQTT:
            conn = "conectado al broker" if rec.conectado else "conectando…"
            st.info(f"Esperando lecturas del ESP32 ({conn}). Inicia la "
                    "simulación en Wokwi con el mismo ID de dispositivo.")
        else:
            st.info("Generando lecturas…")
        return

    ult = df.iloc[-1]
    estado = int(ult["Estado"])
    st.markdown(
        f"<div style='padding:14px 18px;border-radius:12px;"
        f"background:{COLORES[estado]};color:white;font-size:1.5rem;"
        f"font-weight:700'>Estado actual: {ESTADOS[estado]}</div>",
        unsafe_allow_html=True)
    st.write("")

    if modo == DEMO:
        conexion = "Pausado" if ss.get("pausa") else "Demo"
    else:
        reciente = rec.ultimo_rx and time.time() - rec.ultimo_rx < 15
        conexion = "Recibiendo" if reciente else (
            "Sin datos" if rec.conectado else "Sin broker")

    def fmt(v, formato, unidad):
        """Evita el error cuando aún no hay valor filtrado (None/NaN)."""
        return "—" if v is None or pd.isna(v) else f"{v:{formato}} {unidad}"

    tf, hf = ult["Temperatura filtrada"], ult["Humedad filtrada"]
    sin_dato = pd.isna(tf) or pd.isna(hf)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Temperatura filtrada", fmt(tf, ".2f", "°C"),
              None if sin_dato else f"{ult['Variacion temperatura']:+.2f} °C",
              delta_color="off")
    c2.metric("Humedad filtrada", fmt(hf, ".1f", "%HR"),
              None if sin_dato else f"{ult['Variacion humedad']:+.2f} %HR",
              delta_color="off")
    c3.metric("Lecturas", len(df))
    c4.metric("Anomalías", int((df["Anomalia temperatura"]
                                | df["Anomalia humedad"]).sum()))
    c5.metric("Enlace", conexion)

    cuadros = "".join(
        f"<span title='{r.Estado_txt}' style='display:inline-block;width:14px;"
        f"height:14px;margin:1px;border-radius:3px;"
        f"background:{COLORES[r.Estado]}'></span>"
        for r in df.tail(60).rename(columns={"Estado detectado": "Estado_txt"})
        .itertuples())
    st.caption("Historial de estados (últimas 60 lecturas): "
               "verde estable · ámbar térmica · azul humedad · rojo anómala")
    st.markdown(cuadros, unsafe_allow_html=True)

    g1, g2 = st.columns(2)
    vista = df.tail(120).set_index("Tiempo (s)")
    g1.subheader("Temperatura (°C)")
    g1.line_chart(vista[["Temperatura (°C)", "Temperatura filtrada"]],
                  height=260)
    g2.subheader("Humedad relativa (%HR)")
    g2.line_chart(vista[["Humedad (%)", "Humedad filtrada"]], height=260)

    st.subheader("Últimas mediciones")
    cols = ["ID", "Tiempo (s)", "Temperatura (°C)", "Humedad (%)",
            "Temperatura filtrada", "Humedad filtrada",
            "Anomalia temperatura", "Anomalia humedad",
            "Estado detectado", "Origen"]
    st.dataframe(df[cols].tail(10).iloc[::-1].round(2), hide_index=True)
    st.download_button("Descargar base de datos (CSV)",
                       df.to_csv(index=False).encode("utf-8"),
                       "base_datos_vendaje.csv", "text/csv", key="descarga")


# --------------------------------------------------------------------------
# Pestañas
# --------------------------------------------------------------------------
st.title("🩹 Vendaje inteligente — Interfaz de monitoreo")
tab_mon, tab_ia, tab_arq = st.tabs(["Monitor", "Resultados de IA",
                                    "Arquitectura"])

with tab_mon:
    monitor(modo, receptor)

with tab_ia:
    st.subheader("Clasificador: árbol de decisión")
    st.caption("Entrenado con 300 registros sintéticos (240 entrenamiento / "
               "60 prueba). Clasifica patrones ambientales; no es un "
               "diagnóstico.")
    a, b = st.columns([1, 2])
    a.metric("Exactitud en prueba (sintética)",
             f"{metricas['exactitud'] * 100:.1f} %")
    nombres = ["Estable", "Térmica", "Humedad"]
    b.write("Matriz de confusión (filas = real, columnas = predicho)")
    b.dataframe(pd.DataFrame(metricas["matriz"],
                             index=[f"real: {n}" for n in nombres],
                             columns=[f"pred: {n}" for n in nombres]))
    st.write("**Reglas aprendidas por el árbol**")
    st.code(export_text(modelo, feature_names=FEATURES))
    st.write("**Importancia de cada variable**")
    st.bar_chart(pd.Series(modelo.feature_importances_, index=FEATURES))
    st.warning("El 100 % se obtiene sobre datos generados por el propio "
               "equipo, con clases bien separadas. No demuestra desempeño con "
               "mediciones reales: hay que reentrenar y evaluar con datos "
               "del SHT40 bajo el parche.")

with tab_arq:
    st.subheader("Diagrama general de bloques")
    st.graphviz_chart("""
    digraph G {
      rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb"];
      SHT40 [label="Sensor SHT40\\n(T y HR, I²C)\\n[Wokwi: DHT22]"];
      ESP [label="XIAO ESP32-C3\\nadquisición + JSON\\nLED de estado"];
      MQTT [label="Wi-Fi + MQTT\\n(broker)", fillcolor="#fff4d6"];
      subgraph cluster_py { label="Python (PC) — Streamlit"; style=dashed;
        P [label="Anomalías +\\npromedio móvil"];
        IA [label="Árbol de\\ndecisión"];
        UI [label="Interfaz:\\ngráficas, estado,\\nCSV"];
        P -> IA -> UI;
      }
      SHT40 -> ESP [label="I²C"];
      ESP -> MQTT [label="lectura"];
      MQTT -> P;
      IA -> MQTT [label="estado", style=dashed];
      MQTT -> ESP [label="estado (0-3)", style=dashed];
    }
    """)
    st.markdown(
        "- **Lectura:** el ESP32 publica `{t, temp, hum, ok}` cada 5 s en "
        "`vendaje/<id>/lectura`.\n"
        "- **Procesamiento e IA:** se ejecutan en Python (`procesamiento.py`).\n"
        "- **Retorno:** la interfaz publica el estado (0 estable, 1 térmica, "
        "2 humedad, 3 anómala) en `vendaje/<id>/estado` y el ESP32 enciende "
        "el LED correspondiente.")
