"""
Procesamiento + IA del Vendaje Inteligente (versión en flujo continuo).

Es el mismo pipeline del código de Angelina (anomalías -> promedio móvil ->
variaciones -> árbol de decisión), pero lectura por lectura, como llegan
desde el ESP32, en lugar de sobre una tabla completa.
"""
from collections import deque

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# ---- Parámetros (los mismos del código original) --------------------------
UMBRAL_TEMP = 5.0          # °C, ilustrativo (no clínico)
UMBRAL_HUM = 15.0          # %HR, ilustrativo (no clínico)
VENTANA_PROMEDIO = 3       # lecturas del promedio móvil
VENTANA_MEDIANA = 5        # lecturas de referencia para detectar picos
RANGO_TEMP = (10.0, 50.0)  # plausibilidad física bajo un parche
RANGO_HUM = (0.0, 100.0)

FEATURES = ["Temperatura filtrada", "Humedad filtrada",
            "Variacion temperatura", "Variacion humedad"]

ESTADOS = {0: "Condición estable", 1: "Variación térmica",
           2: "Variación de humedad", 3: "Lectura anómala"}
COLORES = {0: "#2e9e5b", 1: "#d99a00", 2: "#2b7fd4", 3: "#d64545"}


def entrenar_modelo():
    """Réplica de las etapas 6-7 del código original (mismos parámetros)."""
    rng = np.random.RandomState(42)   # equivale a np.random.seed(42)
    n = 100

    def clase(tm, ts, hm, hs, dtm, dts, dhm, dhs, y):
        return pd.DataFrame({
            "Temperatura filtrada": rng.normal(tm, ts, n),
            "Humedad filtrada": rng.normal(hm, hs, n),
            "Variacion temperatura": rng.normal(dtm, dts, n),
            "Variacion humedad": rng.normal(dhm, dhs, n),
            "Estado": y})

    datos = pd.concat([
        clase(34.5, 0.3, 65, 2, 0, 0.05, 0, 0.5, 0),
        clase(36.0, 0.5, 65, 2, 0.8, 0.2, 0, 0.5, 1),
        clase(34.5, 0.3, 80, 3, 0, 0.05, 5, 1.0, 2),
    ], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

    X, y = datos[FEATURES], datos["Estado"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    modelo = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_tr, y_tr)
    pred = modelo.predict(X_te)
    metricas = {
        "exactitud": accuracy_score(y_te, pred),
        "matriz": confusion_matrix(y_te, pred, labels=[0, 1, 2]),
        "n_train": len(X_tr), "n_test": len(X_te),
    }
    return modelo, metricas


def _anomala(valor, historial, umbral, rango):
    """Pico respecto a la mediana de las últimas lecturas, o fuera de rango."""
    if valor is None or not np.isfinite(valor):
        return True
    if not (rango[0] <= valor <= rango[1]):
        return True
    if len(historial) >= 3 and abs(valor - np.median(historial)) > umbral:
        return True
    return False


class Procesador:
    def __init__(self, modelo):
        self.modelo = modelo
        self.reiniciar()

    def reiniciar(self):
        self.ref_t = deque(maxlen=VENTANA_MEDIANA)
        self.ref_h = deque(maxlen=VENTANA_MEDIANA)
        self.lim_t = deque(maxlen=VENTANA_PROMEDIO)
        self.lim_h = deque(maxlen=VENTANA_PROMEDIO)
        self.prev_tf = self.prev_hf = None
        self.registros = []

    def agregar(self, tiempo_s, temp, hum, origen):
        """Procesa una lectura y devuelve el registro (dict) con el estado."""
        a_t = _anomala(temp, self.ref_t, UMBRAL_TEMP, RANGO_TEMP)
        a_h = _anomala(hum, self.ref_h, UMBRAL_HUM, RANGO_HUM)

        # La referencia usa TODAS las lecturas finitas: si el cambio es real y
        # sostenido, la mediana lo alcanza y deja de marcarse como anomalía.
        if temp is not None and np.isfinite(temp):
            self.ref_t.append(temp)
        if hum is not None and np.isfinite(hum):
            self.ref_h.append(hum)

        self.lim_t.append(np.nan if a_t else temp)
        self.lim_h.append(np.nan if a_h else hum)
        tf = self._media(self.lim_t, self.prev_tf)
        hf = self._media(self.lim_h, self.prev_hf)

        d_t = 0.0 if (tf is None or self.prev_tf is None) else tf - self.prev_tf
        d_h = 0.0 if (hf is None or self.prev_hf is None) else hf - self.prev_hf
        self.prev_tf, self.prev_hf = tf, hf

        if a_t or a_h or tf is None or hf is None:
            estado = 3                      # no se clasifica una lectura dudosa
        else:
            x = pd.DataFrame([[tf, hf, d_t, d_h]], columns=FEATURES)
            estado = int(self.modelo.predict(x)[0])

        reg = {
            "ID": len(self.registros) + 1,
            "Tiempo (s)": tiempo_s,
            "Temperatura (°C)": temp, "Humedad (%)": hum,
            "Temperatura filtrada": tf, "Humedad filtrada": hf,
            "Variacion temperatura": d_t, "Variacion humedad": d_h,
            "Anomalia temperatura": bool(a_t), "Anomalia humedad": bool(a_h),
            "Estado": estado, "Estado detectado": ESTADOS[estado],
            "Origen": origen,
        }
        self.registros.append(reg)
        return reg

    @staticmethod
    def _media(ventana, anterior):
        validos = [v for v in ventana if v == v]      # descarta NaN
        return float(np.mean(validos)) if validos else anterior

    def tabla(self):
        return pd.DataFrame(self.registros)
