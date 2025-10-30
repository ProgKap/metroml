# -*- coding: utf-8 -*-
import os
import datetime
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.colors as pc
import traceback
from typing import List, Tuple, Optional

# Archivos locales
from metro_ml_system import MetroMLSystem, NodeType
from metro_geo_utils import (
    load_geojson_communes,
    polygons_to_scatter3d_traces,
    commune_mesh_traces,
    point_to_xy,
)

# --- Configuración ---
RUTA_GEOJSON_COMUNAS = os.path.join(os.path.dirname(__file__), "comunas_rm.geojson")
RUTA_MODELO_PKL = "metro_ml_model.pkl"

# --- INICIO CAMBIOS VISUALES ---
BG_SCENE = "rgba(10,14,23,0.95)"; FONT_COLOR = "#DCE7F3"; ZOOM = 1.65
Z_JITTER = 0.08; LINE_WIDTH = 6; LINE_OPACITY_DEFAULT = 1.0

# 1. Opacidad de líneas no usadas (casi invisible)
LINE_OPACITY_DIMMED = 0.08 

# 2. Visibilidad de Comunas (más brillantes)
COMMUNE_LINE = "rgba(255, 255, 255, 0.7)"
COMMUNE_FILL = "rgba(200, 200, 255, 0.20)"

# 3. Parámetros de Ruta (más gruesa y elevada)
RUTA_ELEVACION = 0.3 # 'z' de la ruta
RUTA_GROSOR = 12    # 'width' de la ruta
# --- FIN CAMBIOS VISUALES ---


def densificar_linea(xs, ys, factor=8):
    xs = np.asarray(xs, dtype=float); ys = np.asarray(ys, dtype=float)
    if len(xs) < 2: return xs.tolist(), ys.tolist()
    Xd, Yd = [xs[0]], [ys[0]]
    for i in range(1, len(xs)):
        for t in np.linspace(0, 1, factor, endpoint=False)[1:]:
            Xd.append(xs[i - 1] * (1 - t) + xs[i] * t)
            Yd.append(ys[i - 1] * (1 - t) + ys[i] * t)
        Xd.append(xs[i]); Yd.append(ys[i])
    return Xd, Yd

def etiqueta_linea(id_linea: int) -> str:
    if id_linea == 99: return "L4A"
    if id_linea == 100: return "MetroTren"
    return f"L{id_linea}"

def obtener_direccion_linea(id_linea: int, estacion_actual: str, estacion_siguiente: str, sistema_metro: MetroMLSystem) -> str:
    try:
        estaciones_linea = sistema_metro.lineas[id_linea]["stations"]
        idx_actual = estaciones_linea.index(estacion_actual)
        idx_siguiente = estaciones_linea.index(estacion_siguiente)
        return estaciones_linea[-1] if idx_siguiente > idx_actual else estaciones_linea[0]
    except (KeyError, ValueError, IndexError):
        return "Destino"

class MetroDashboard:
    def __init__(self):
        st.set_page_config(page_title="Metro Santiago 3D", page_icon="🚇", layout="wide")
        st.markdown("<h1 style='text-align:center;font-size:40px;'>🚇 Metro de Santiago — Mapa 3D</h1>", unsafe_allow_html=True)
        
        # Cargar el sistema en el estado de Streamlit para persistencia
        if "sistema_metro" not in st.session_state:
            st.session_state.sistema_metro = MetroMLSystem()
            
            if not os.path.exists(RUTA_MODELO_PKL):
                st.warning(f"⚠️ No se encontró {RUTA_MODELO_PKL}, entrenando modelo nuevo...")
                try:
                    # *** USA LOS NUEVOS PARÁMETROS DE ML ***
                    with st.spinner(f"Generando 20,000 muestras sintéticas..."):
                        st.session_state.sistema_metro.generar_datos_sinteticos(20000)
                    with st.spinner("Preprocesando datos..."):
                        st.session_state.sistema_metro.preprocesar_datos()
                    with st.spinner("Entrenando modelo (n_estimators=400, max_depth=30)..."):
                        st.session_state.sistema_metro.entrenar_modelo()
                    with st.spinner("Guardando modelo..."):
                        st.session_state.sistema_metro.guardar_modelo(RUTA_MODELO_PKL)
                    st.success("✅ Nuevo modelo entrenado y guardado.")
                except Exception as e:
                    st.error(f" fatal: Falló entrenamiento: {e}\n{traceback.format_exc()}")
                    st.stop()
            else:
                try:
                    with st.spinner("Cargando modelo ML..."):
                        st.session_state.sistema_metro.cargar_modelo(RUTA_MODELO_PKL)
                    st.success("✅ Modelo ML cargado.")
                except Exception as e:
                    st.error(f" fatal: No se pudo cargar '{RUTA_MODELO_PKL}'. {e}\n{traceback.format_exc()}")
                    st.stop()

        # Asignar a self para acceso fácil
        self.sistema_metro = st.session_state.sistema_metro

        # Cargar geodata de comunas
        if "comunas" not in st.session_state:
            st.session_state.comunas = load_geojson_communes(RUTA_GEOJSON_COMUNAS)
            if not st.session_state.comunas:
                st.warning(f"No se pudo cargar {RUTA_GEOJSON_COMUNAS}")
        self.comunas = st.session_state.comunas


    def ejecutar(self):
        # --- Controles del Sidebar ---
        with st.sidebar:
            st.header("🧭 Controles")
            tipo_dia = st.selectbox("Tipo de día", ["laborable", "fin_semana", "festivo"])
            hora_default = 7 if tipo_dia == "laborable" else 14
            hora = st.slider("Hora", 5, 23, hora_default)
            minuto = st.slider("Minutos", 0, 59, 0)
            fecha_hora_inicio = datetime.datetime.now().replace(hour=hora, minute=minuto, second=0, microsecond=0)
            hora_float = hora + minuto / 60.0
            tipo_horario_detectado = self.sistema_metro.obtener_tipo_horario(hora_float, tipo_dia)
            es_punta = self.sistema_metro.es_hora_punta(hora, tipo_dia)
            estado_punta = "(Punta/Expreso Activo)" if es_punta else ""
            st.info(f"Hora Salida: {fecha_hora_inicio.strftime('%H:%M')} ({tipo_dia.capitalize()}) {estado_punta}\nHorario Tarifa: **{tipo_horario_detectado.capitalize()}**")

            opciones_estacion = sorted([f"{stn} ({etiqueta_linea(lid)})"
                                        for lid, info in self.sistema_metro.lineas.items()
                                        for stn in info["stations"]
                                        if (stn, lid) in self.sistema_metro.grafo])

            default_origin = "San José de la Estrella (L4)" if "San José de la Estrella (L4)" in opciones_estacion else opciones_estacion[0]
            default_dest = "Zapadores (L2)" if "Zapadores (L2)" in opciones_estacion else opciones_estacion[10] # Para probar la ruta de tu foto

            opcion_origen = st.selectbox("Estación origen", opciones_estacion, index=opciones_estacion.index(default_origin))
            opcion_destino = st.selectbox("Estación destino", opciones_estacion, index=opciones_estacion.index(default_dest))

            def parsear_estacion(texto_opcion: str) -> Tuple[str, Optional[int]]:
                try:
                    nombre, parentesis = texto_opcion.split(" (")
                    texto_linea = parentesis.strip(")")
                    if texto_linea == "L4A": id_linea = 99
                    elif texto_linea == "MetroTren": id_linea = 100
                    else: id_linea = int(texto_linea.replace("L", ""))
                    return nombre.strip(), id_linea
                except Exception:
                    return "", None

            estacion_origen, linea_origen = parsear_estacion(opcion_origen)
            estacion_destino, linea_destino = parsear_estacion(opcion_destino)

            velocidad_ms = st.slider("🎞️ Velocidad animación (ms/frame)", 20, 200, 60, step=10)
            calcular = st.button("🎯 Calcular ruta")

            # Req. 6: Mostrar MAE
            st.markdown("---")
            st.subheader("🤖 Info del Modelo")
            if self.sistema_metro.mae_entrenamiento:
                st.metric("Error Medio (MAE)", f"{self.sistema_metro.mae_entrenamiento:.2f} min",
                          help="Error Medio Absoluto del modelo de ML (en minutos) en el set de validación.")
            else:
                st.info("MAE no disponible (modelo antiguo o sin entrenar).")
            st.markdown("---")

        # --- Cálculo de Ruta ---
        info_ruta = None
        error_calculo = None
        if calcular and estacion_origen and estacion_destino and linea_origen is not None and linea_destino is not None:
            with st.spinner("Calculando ruta..."):
                try:
                    info_ruta = self.sistema_metro.encontrar_ruta_optima(
                        estacion_origen, linea_origen, estacion_destino, linea_destino, fecha_hora_inicio, tipo_dia
                    )
                    if not info_ruta or info_ruta.get("total_time", 999) >= 999:
                        error_calculo = info_ruta.get("message", "No se pudo encontrar ruta.")
                        info_ruta = None
                except Exception as e:
                    error_calculo = f"Error al calcular ruta: {e}"
                    st.error(traceback.format_exc())
                    info_ruta = None

        if error_calculo:
            st.error(error_calculo)

        # --- Renderizar Mapa 3D ---
        self.renderizar_mapa_3d(estacion_origen, linea_origen, estacion_destino, linea_destino, hora, tipo_dia, info_ruta, velocidad_ms)

        # --- Resultados y métricas ---
        if info_ruta:
            try:
                pred = self.sistema_metro.predecir_tiempo_viaje(
                    estacion_origen, linea_origen, estacion_destino, linea_destino, fecha_hora_inicio, tipo_dia
                )
                if pred >= 999:
                    raise ValueError("Predicción inválida.")
                tiempo_predicho_minutos = pred
                st.sidebar.subheader("📋 Resultado (Predicción ML)")
                st.sidebar.metric("⏱️ Tiempo estimado (IA)", f"{tiempo_predicho_minutos:.1f} min")
                fecha_hora_llegada = fecha_hora_inicio + datetime.timedelta(minutes=tiempo_predicho_minutos)
                st.sidebar.metric("🏁 Hora Llegada (aprox.)", fecha_hora_llegada.strftime('%H:%M'))
            except Exception as e:
                st.sidebar.warning(f"⚠️ Predicción ML falló: {e}")
                tiempo_base = info_ruta.get("total_time", 0.0)
                st.sidebar.subheader("📋 Resultado (Ruta base)")
                st.sidebar.metric("⏱️ Tiempo base (Dijkstra)", f"{tiempo_base:.1f} min")
                fecha_hora_llegada = fecha_hora_inicio + datetime.timedelta(minutes=tiempo_base)
                st.sidebar.metric("🏁 Hora Llegada (base)", fecha_hora_llegada.strftime('%H:%M'))

            # Desglose de tiempos (ahora usa la lógica v5 de parada)
            if "totals" in info_ruta:
                tot = info_ruta["totals"]
                st.sidebar.markdown("### ⏳ Desglose de tiempos")
                st.sidebar.metric("🚆 En movimiento", f"{tot['viaje']:.1f} min")
                st.sidebar.metric("⏸️ Paradas (dwell)", f"{tot['paradas']:.1f} min")
                st.sidebar.metric("🔁 Transbordos", f"{tot['transbordos']:.1f} min")
                st.sidebar.metric("🎨 Espera cambio de color", f"{tot['espera_color']:.1f} min")
                st.sidebar.metric("🧮 Total ruta", f"{tot['total']:.1f} min")

            st.sidebar.metric("Nº Transbordos", info_ruta["transfers"])
            st.sidebar.metric("🚇 Líneas", " · ".join([etiqueta_linea(l) for l in info_ruta["lines"]]))
            recomendacion = self.sistema_metro.recomendar_vagon(estacion_origen, linea_origen)
            st.sidebar.info(f"🧭 Recomendación vagón:\n**{recomendacion}**")

        # --- Detalle de Ruta (incluye stations tachadas con leyenda) ---
        if info_ruta and info_ruta.get("stations"):
            st.markdown("---")
            st.subheader("🗺️ Detalle de la ruta")

        if info_ruta and info_ruta.get("segments"):
            st.markdown("#### ⏱️ Desglose por tramo")
            
            mensaje_ruta = info_ruta.get("message", "")
            if mensaje_ruta:
                st.info(f"💡 **{mensaje_ruta}**")
                
            for seg in info_ruta["segments"]:
                if seg["tipo"] == "tramo":
                    de, a = seg["de"], seg["a"]
                    linea = seg["linea"]
                    color = seg["color"]
                    t_v = seg["tiempo_viaje"]
                    t_p = seg["tiempo_parada_destino"] # Esto será 0.0 en la v5
                    
                    etiqueta_color = 'Roja' if color == 'roja' else ('Verde' if color == 'verde' else 'Normal')

                    # El tiempo de parada (t_p) ya no se muestra por segmento,
                    # se totaliza en el sidebar para evitar confusiones.
                    st.markdown(
                        f"- **{de} → {a}** ({etiqueta_linea(linea)} · {etiqueta_color}): "
                        f"{t_v:.1f} min viaje"
                    )

                    # *** AQUÍ SE MUESTRAN LAS ESTACIONES TACHADAS ***
                    inter = seg.get("estaciones_intermedias", [])
                    if inter:
                        st.markdown("&nbsp;&nbsp;&nbsp;&nbsp;🧭 **Estaciones intermedias (saltadas):**", unsafe_allow_html=True)
                        for it in inter:
                            nota = it.get("motivo", "Sin detención")
                            st.markdown(
                                f"&nbsp;&nbsp;&nbsp;&nbsp;· ❌ ~~{it['estacion']}~~ "
                                f"<span style='color:#aaa;'>({nota})</span>", unsafe_allow_html=True
                            )

                elif seg["tipo"] == "transbordo":
                    st.success(
                        f"**🔁 Transbordo en {seg['estacion']}** "
                        f"({etiqueta_linea(seg['de_linea'])} → {etiqueta_linea(seg['a_linea'])}) · {seg['tiempo']:.1f} min"
                    )

                elif seg["tipo"] == "espera_color":
                    nice = "Roja" if seg["color_a"] == "roja" else "Verde"
                    st.info(
                        f"🎨 Cambio de color en **{seg['estacion']}** → **{nice}** · {seg['tiempo']:.1f} min (estación COMÚN)"
                    )

            estaciones_ruta: List[NodeType] = info_ruta["stations"]
            if estaciones_ruta:
                st.markdown(f"**📍 Inicio:** {estaciones_ruta[0][0]} ({etiqueta_linea(estaciones_ruta[0][1])})")
                st.markdown(f"**🏁 Llegada:** {estaciones_ruta[-1][0]} ({etiqueta_linea(estaciones_ruta[-1][1])})")

        # --- Botón "Mejor Hora" ---
        st.markdown("---")
        if info_ruta:
            if st.button("🕒 Simular mejor hora (06–22 h)"):
                self.renderizar_grafico_mejor_hora(estacion_origen, linea_origen, estacion_destino, linea_destino, tipo_dia)

    # --- Renderizado Mapa 3D (CON CAMBIOS VISUALES) ---
    def renderizar_mapa_3d(self, estacion_origen, linea_origen, estacion_destino, linea_destino, hora, tipo_dia, info_ruta, velocidad_ms):
        fig = go.Figure()
        
        # 1) Comunas (Ahora más visibles)
        if self.comunas:
            for c in self.comunas:
                for mesh in commune_mesh_traces(c["rings"], z_level=-20.0, fill_color=COMMUNE_FILL, opacity=0.10):
                    fig.add_trace(mesh)
            for tr in polygons_to_scatter3d_traces([ring for c in self.comunas for ring in c["rings"]],
                                                    z_level=-15.0, line_color=COMMUNE_LINE, line_width=1):
                fig.add_trace(tr)
                
        # *** INICIO CAMBIO VISUAL: 2.5) Nombres de Comunas ***
        nombres_comunas_x = []
        nombres_comunas_y = []
        nombres_comunas_z = []
        nombres_comunas_text = []
        if self.sistema_metro.coords_geo_comunas:
            for comuna, (lat, lon) in self.sistema_metro.coords_geo_comunas.items():
                x, y = point_to_xy(lat, lon)
                nombres_comunas_x.append(x * ZOOM)
                nombres_comunas_y.append(y * ZOOM)
                nombres_comunas_z.append(-10.0) # Ligeramente por encima del plano de la comuna
                nombres_comunas_text.append(comuna.upper())
        
        fig.add_trace(go.Scatter3d(
            x=nombres_comunas_x, y=nombres_comunas_y, z=nombres_comunas_z,
            mode="text",
            text=nombres_comunas_text,
            textfont=dict(color="rgba(255,255,255,0.4)", size=9),
            hoverinfo="skip", showlegend=False
        ))
        # *** FIN CAMBIO VISUAL ***
                
        # 2) Red Metro
        lineas_activas = set(info_ruta["lines"]) if info_ruta else set()
        
        for lid, info in self.sistema_metro.lineas.items():
            color = info["color"]
            
            # *** INICIO CAMBIO VISUAL: Opacidad ***
            # Si hay ruta, y esta línea NO está en la ruta, usar opacidad DIMMED
            opacidad = LINE_OPACITY_DEFAULT
            if lineas_activas and lid not in lineas_activas:
                opacidad = LINE_OPACITY_DIMMED
            # *** FIN CAMBIO VISUAL ***

            xs, ys, zs, nombres = [], [], [], []
            puntos_validos = True
            for stn in info["stations"]:
                nodo = (stn, lid)
                if nodo not in self.sistema_metro.coords_geo_estaciones:
                    puntos_validos = False
                    continue
                lat, lon = self.sistema_metro.coords_geo_estaciones[nodo]
                x, y = point_to_xy(lat, lon)
                xs.append(x * ZOOM); ys.append(y * ZOOM); zs.append(np.random.normal(0, Z_JITTER))
                nombres.append(f"{stn} ({etiqueta_linea(lid)})")
                
            if puntos_validos and len(xs) >= 2:
                Xs, Ys = densificar_linea(xs, ys)
                Zs = np.interp(np.linspace(0, len(zs) - 1, len(Xs)), np.arange(len(zs)), zs)
                fig.add_trace(go.Scatter3d(
                    x=Xs, y=Ys, z=Zs, mode="lines",
                    line=dict(color=color, width=LINE_WIDTH),
                    opacity=opacidad, hoverinfo="skip", showlegend=False)) # Opacidad aplicada
            if xs:
                fig.add_trace(go.Scatter3d(
                    x=xs, y=ys, z=zs, mode="markers",
                    marker=dict(size=6, color=color, line=dict(width=1.1, color="rgba(255,255,255,0.7)")),
                    text=nombres, hovertemplate="<b>%{text}</b><extra></extra>",
                    opacity=opacidad, showlegend=False)) # Opacidad aplicada

        # 3) Ruta Animada
        if info_ruta and info_ruta.get("stations") and len(info_ruta["stations"]) >= 2:
            xs_r, ys_r, zs_r = [], [], []
            puntos_ruta_validos = True
            for stn, lid in info_ruta["stations"]:
                nodo = (stn, lid)
                if nodo not in self.sistema_metro.coords_geo_estaciones:
                    puntos_ruta_validos = False
                    break
                lat, lon = self.sistema_metro.coords_geo_estaciones[nodo]
                x, y = point_to_xy(lat, lon)
                
                # *** INICIO CAMBIO VISUAL: Elevación ***
                xs_r.append(x * ZOOM); ys_r.append(y * ZOOM); zs_r.append(RUTA_ELEVACION) # Elevada
                # *** FIN CAMBIO VISUAL ***
                
            if puntos_ruta_validos and len(xs_r) >= 2:
                n_seg = len(xs_r) - 1
                colores_base = pc.sample_colorscale("rainbow", np.linspace(0, 1, n_seg, endpoint=False))
                
                for i in range(n_seg):
                    fig.add_trace(go.Scatter3d(
                        x=[xs_r[i], xs_r[i + 1]], y=[ys_r[i], ys_r[i + 1]], z=[zs_r[i], zs_r[i + 1]],
                        mode="lines", line=dict(color=colores_base[i], width=RUTA_GROSOR), # Grosor aplicado
                        hoverinfo="skip", showlegend=False, name=f"seg{i}"
                    ))
                frames = []
                n_frames = 40
                for k in range(n_frames):
                    shift = k % n_seg
                    colores_k = colores_base[shift:] + colores_base[:shift]
                    data_k = [
                        go.Scatter3d(x=[xs_r[i], xs_r[i + 1]], y=[ys_r[i], ys_r[i + 1]], z=[zs_r[i], zs_r[i + 1]],
                                     mode="lines", line=dict(color=colores_k[i], width=RUTA_GROSOR), # Grosor aplicado
                                     hoverinfo="skip", showlegend=False, name=f"seg{i}")
                        for i in range(n_seg)
                    ]
                    frames.append(go.Frame(data=data_k, name=f"frame{k}"))
                fig.frames = frames
                fig.update_layout(updatemenus=[{
                    "type": "buttons", "showactive": False, "x": 0.05, "y": 0.05,
                    "buttons": [
                        {"label": "▶️ Play", "method": "animate",
                         "args": [None, {"frame": {"duration": velocidad_ms, "redraw": True},
                                         "fromcurrent": True, "transition": {"duration": 0}}]},
                        {"label": "⏸️ Pause", "method": "animate",
                         "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False},
                                           "transition": {"duration": 0}}]}
                    ]
                }])

        # 4) Marcadores Origen/Destino
        for etiqueta, stn, lid in [("Origen", estacion_origen, linea_origen), ("Destino", estacion_destino, linea_destino)]:
            if stn and lid is not None:
                nodo = (stn, lid)
                if nodo in self.sistema_metro.coords_geo_estaciones:
                    lat, lon = self.sistema_metro.coords_geo_estaciones[nodo]
                    x, y = point_to_xy(lat, lon)
                    fig.add_trace(go.Scatter3d(
                        x=[x * ZOOM], y=[y * ZOOM], z=[RUTA_ELEVACION + 0.1], mode="markers+text", # Elevado
                        marker=dict(size=14, color="#00FFE1", symbol="diamond"),
                        text=[f"<b>{etiqueta}</b>—{stn} ({etiqueta_linea(lid)})"],
                        textposition="bottom center", hoverinfo="skip", showlegend=False,
                        textfont=dict(color="#FFFFFF", size=12)
                    ))

        # 5) Layout Final
        fig.update_layout(
            scene=dict(
                xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                bgcolor=BG_SCENE, camera=dict(eye=dict(x=2.1, y=2.1, z=1.35))
            ),
            paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=0, b=0), showlegend=False, height=800,
            font=dict(color=FONT_COLOR, family="Segoe UI")
        )
        st.plotly_chart(fig, use_container_width=True)


    # --- Gráfico Mejor Hora (sin cambios) ---
    def renderizar_grafico_mejor_hora(self, stn_o, lin_o, stn_d, lin_d, tipo_dia):
        import plotly.graph_objects as go
        if not stn_o or not stn_d:
            return
        try:
            with st.spinner("Simulando tiempos..."):
                horas = list(range(6, 23))
                preds = []
                for h in horas:
                    dt = datetime.datetime.now().replace(hour=h, minute=0)
                    prediccion_tiempo = self.sistema_metro.predecir_tiempo_viaje(stn_o, lin_o, stn_d, lin_d, dt, tipo_dia)
                    preds.append(prediccion_tiempo if prediccion_tiempo < 999 else np.nan)
            predicciones_validas = [(h, p) for h, p in zip(horas, preds) if not np.isnan(p)]
            if not predicciones_validas:
                st.error("No se pudieron obtener predicciones.")
                return
            mejor_hora, mejor_tiempo = min(predicciones_validas, key=lambda item: item[1])
            st.subheader("🕒 Simulación de tiempo (06:00–22:00)")
            fig = go.Figure()
            horas_validas = [h for h, p in predicciones_validas]
            tiempos_validos = [p for h, p in predicciones_validas]
            fig.add_trace(go.Scatter(x=horas_validas, y=tiempos_validos, mode="lines+markers", name="Tiempo (min)"))
            fig.add_trace(go.Scatter(x=[mejor_hora], y=[mejor_tiempo], mode="markers",
                                     marker=dict(size=12, symbol="star"), name=f"Mejor: {mejor_hora}:00"))
            fig.add_hline(y=mejor_tiempo, line_dash="dot",
                          annotation_text=f"Mejor: {mejor_hora}:00 ≈ {mejor_tiempo:.1f} min",
                          annotation_position="top left")
            fig.update_layout(xaxis_title="Hora", yaxis_title="Tiempo (min)",
                                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(30,30,40,0.5)",
                                font=dict(color=FONT_COLOR, family="Segoe UI"),
                                height=350, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.success(f"🏆 Mejor hora (*{tipo_dia}*): **{mejor_hora}:00** (≈ {mejor_tiempo:.1f} min)")
        except Exception as e:
            st.error(f"No se pudo generar gráfico: {e}")
            st.error(traceback.format_exc())


# --- Punto de Entrada ---
if __name__ == "__main__":
    dashboard = MetroDashboard()
    dashboard.ejecutar()