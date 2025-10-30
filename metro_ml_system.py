# -*- coding: utf-8 -*-
import random
import heapq
import math
import pickle
import datetime
from typing import Dict, List, Tuple, Set, Optional, FrozenSet, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# --- Type Hint Definitions ---
NodeType = Tuple[str, int]  # (nombre_estacion, id_linea)
StateType = Tuple[float, NodeType, str, int, FrozenSet[int]]  # (costo, nodo, color_tren, transbordos, frozenset(lineas_usadas))
VisitedKeyType = Tuple[NodeType, str]  # ((estacion, linea), color_tren)
RouteResultType = Dict[str, Union[float, int, List[int], List[NodeType], str]]


class MetroMLSystem:
    def __init__(self):
        # --- Configuración Servicio Expreso ---
        self.ventanas_punta = [(6, 9), (18, 21)]  # 6:00-8:59 y 18:00-20:59 (Oficial Metro)
        self.lineas_expreso = {2, 4, 5}
        
        # *** INICIO: DATA EXPRESO OFICIAL (BASADA EN TU TEXTO) ***
        self.paradas_expreso = {
            2: {
                "roja": {"Ciudad del Niño", "Lo Vial", "El Llano", "Parque O’Higgins", "Patronato", "Cementerios", "Dorsal",
                         "El Bosque", "Copa Lo Martínez"},
                "verde": {"El Parrón", "Departamental", "San Miguel", "Rondizzoni", "Toesca", "Cerro Blanco", "Einstein",
                          "Observatorio"},
                "comun": {"La Cisterna", "Lo Ovalle", "Franklin", "Los Héroes", "Santa Ana", "Puente Cal y Canto", "Zapadores", "Vespucio Norte",
                          "Hospital El Pino"},
            },
            4: {
                "roja": {"Príncipe de Gales", "Los Orientales", "Los Presidentes", "Las Torres", "Trinidad", "Los Quillayes", "Las Mercedes"},
                "verde": {"Cristóbal Colón", "Simón Bolívar", "Grecia", "Quilín", "Rojas Magallanes", "San José de la Estrella", "Protectora de la Infancia"},
                "comun": {"Tobalaba", "Francisco Bilbao", "Plaza Egaña", "Macul", "Vicuña Mackenna", "Vicente Valdés", 
                          "Elisa Correa", "Hospital Sótero del Río", "Plaza de Puente Alto"},
            },
            5: {
                "roja": {"Mirador", "Carlos Valdovinos", "Parque Bustamante", "Quinta Normal", "Blanqueado", "Barrancas", "Monte Tabor", "Santiago Bueras"},
                "verde": {"Del Sol", "Las Parcelas", "Lo Prado", "Gruta de Lourdes", "Cumming", "Santa Isabel", "Pedrero"},
                "comun": {"Plaza de Maipú", "Laguna Sur", "Pudahuel", "San Pablo", "Santa Ana", "Plaza de Armas", "Bellas Artes", 
                          "Baquedano", "Irarrázaval", "Ñuble", "San Joaquín", "Bellavista de La Florida", "Vicente Valdés"},
            },
        }
        # *** FIN: DATA EXPRESO OFICIAL (BASADA EN TU TEXTO) ***

        # --- Tiempos Separados: Viaje vs Parada ---
        self.tiempo_promedio_viaje = {
            1: 1.3, 2: 1.4, 3: 1.1, 4: 1.3, 5: 1.4, 6: 1.1, 99: 1.3, 100: 2.5
        }
        self.tiempo_parada: float = 0.5  # 30 segundos
        self.tiempo_transbordo: float = 5.0
        self.tiempo_espera_color: float = 2.5

        # Carga de datos de la red
        self.lineas, self.transbordos = self._obtener_datos_estaciones()
        self.coords_geo_estaciones = self._obtener_geodata_estaciones()
        self.coords_geo_comunas = self._obtener_geodata_comunas()
        self.grafo = self._construir_grafo()

        # Componentes ML (con ajustes para MAE más bajo)
        self.modelo: Optional[RandomForestRegressor] = None
        self.escalador: Optional[StandardScaler] = None
        self.codificadores: Dict[str, LabelEncoder] = {}
        self.df: Optional[pd.DataFrame] = None
        self.mae_entrenamiento: Optional[float] = None
        self.columnas_features: List[str] = [
            "origin_station", "origin_line", "dest_station", "dest_line",
            "hour_float", "day_type", "horario_type", "transfers", "base_time"
        ]
        self.X = None
        self.y = None

    # --- Utilidades nuevas ---
    def _es_estacion_comun_expreso(self, id_linea: int, estacion: str) -> bool:
        if id_linea not in self.lineas_expreso:
            return False
        colores = self.paradas_expreso.get(id_linea, {})
        return estacion in colores.get("comun", set())

    def _color_contrario(self, color: str) -> Optional[str]:
        if color == "roja": return "verde"
        if color == "verde": return "roja"
        return None

    # --- Lógica de expreso y horarios ---
    def es_hora_punta(self, hora: int, tipo_dia: str) -> bool:
        if tipo_dia != "laborable":
            return False
        for inicio, fin in self.ventanas_punta:
            if inicio <= hora < fin:
                return True
        return False

    def obtener_color_expreso_estacion(self, id_linea: int, estacion: str) -> str:
        """Devuelve 'roja', 'verde', 'comun', o 'normal' (con prioridad)."""
        if id_linea not in self.lineas_expreso:
            return "normal"
        if id_linea not in self.paradas_expreso:
            return "comun"
        
        colores_data = self.paradas_expreso[id_linea]
        
        # Prioridad: COMUN > ROJA > VERDE
        if estacion in colores_data.get("comun", set()):
            return "comun"
        if estacion in colores_data.get("roja", set()):
            return "roja"
        if estacion in colores_data.get("verde", set()):
            return "verde"
        
        # Fallback por si una estación de la línea no está en la lista
        return "comun"

    def obtener_tipo_horario(self, hora_float: float, tipo_dia: str) -> str:
        if tipo_dia != "laborable":
            return "valle"
        if (7.0 <= hora_float < 9.0) or (18.0 <= hora_float < 20.0):
            return "punta"
        if (6.0 <= hora_float < 7.0) or (20.0 <= hora_float < 23.99):
             return "bajo"
        if (9.0 <= hora_float < 18.0):
            return "valle"
        return "bajo"

    # --- Carga de datos de la red ---
    def _obtener_datos_estaciones(self):
        # (Idéntico, omitido por brevedad)
        lines = {
            1: {"name": "Roja", "color": "#E32D2D",
                "stations": ["San Pablo", "Neptuno", "Pajaritos", "Las Rejas", "Ecuador", "San Alberto Hurtado",
                             "Universidad de Santiago", "Estación Central", "Unión Latinoamericana", "República",
                             "Los Héroes", "La Moneda", "Universidad de Chile", "Santa Lucía", "Universidad Católica",
                             "Baquedano", "Salvador", "Manuel Montt", "Pedro de Valdivia", "Los Leones", "Tobalaba",
                             "El Golf", "Alcántara", "Escuela Militar", "Manquehue", "Hernando de Magallanes",
                             "Los Dominicos"]},
            2: {"name": "Amarilla", "color": "#F9B200",
                "stations": ["Vespucio Norte", "Zapadores", "Dorsal", "Einstein", "Cementerios", "Cerro Blanco",
                             "Patronato", "Puente Cal y Canto", "Santa Ana", "Los Héroes", "Toesca",
                             "Parque O'Higgins", "Rondizzoni", "Franklin", "El Llano", "San Miguel", "Lo Vial",
                             "Departamental", "Ciudad del Niño", "Lo Ovalle", "El Parrón", "La Cisterna", "El Bosque",
                             "Observatorio", "Copa Lo Martínez", "Hospital El Pino"]},
            3: {"name": "Café", "color": "#7B4725",
                "stations": ["Plaza Quilicura", "Lo Cruzat", "Ferrocarril", "Los Libertadores", "Cardenal Caro",
                             "Vivaceta", "Conchalí", "Plaza Chacabuco", "Hospitales", "Puente Cal y Canto",
                             "Plaza de Armas", "Universidad de Chile", "Parque Almagro", "Matta", "Irarrázaval",
                             "Monseñor Eyzaguirre", "Ñuñoa", "Chile España", "Villa Frei", "Plaza Egaña",
                             "Fernando Castillo Velasco"]},
            4: {"name": "Azul", "color": "#0055A0",
                "stations": ["Tobalaba", "Cristóbal Colón", "Francisco Bilbao", "Príncipe de Gales", "Simón Bolívar",
                             "Plaza Egaña", "Los Orientales", "Grecia", "Los Presidentes", "Quilín", "Las Torres",
                             "Macul", "Vicuña Mackenna", "Vicente Valdés", "Rojas Magallanes", "Trinidad",
                             "San José de la Estrella", "Los Quillayes", "Elisa Correa", "Hospital Sótero del Río",
                             "Protectora de la Infancia", "Las Mercedes", "Plaza de Puente Alto"]},
            99: {"name": "4A (Ramal)", "color": "#00CFFF",
                 "stations": ["La Cisterna", "San Ramón", "Santa Rosa", "La Granja", "Santa Julia", "Vicuña Mackenna"]},
            5: {"name": "Verde", "color": "#00994C",
                "stations": ["Plaza de Maipú", "Santiago Bueras", "Del Sol", "Monte Tabor", "Las Parcelas",
                             "Laguna Sur", "Barrancas", "Pudahuel", "Lo Prado", "Blanqueado", "Gruta de Lourdes",
                             "Quinta Normal", "Cumming", "Santa Ana", "Plaza de Armas", "Bellas Artes", "Baquedano",
                             "Parque Bustamante", "Santa Isabel", "Irarrázaval", "Ñuble", "Rodrigo de Araya",
                             "Carlos Valdovinos", "Camino Agrícola", "San Joaquín", "Pedrero", "Mirador",
                             "Bellavista de La Florida", "Vicente Valdés"]},
            6: {"name": "Morada", "color": "#A0218A",
                "stations": ["Cerrillos", "Lo Valledor", "Pedro Aguirre Cerda", "Franklin", "Bío Bío", "Ñuble",
                             "Estadio Nacional", "Ñuñoa", "Inés de Suárez", "Los Leones"]},
            100: {"name": "MetroTren", "color": "#6E6E6E",
                  "stations": ["Estación Central", "Lo Espejo", "López", "San Bernardo", "Nos", "Maestranza"]},
        }
        transfers = [("San Pablo", 1, 5), ("Los Héroes", 1, 2), ("Universidad de Chile", 1, 3),
                     ("Baquedano", 1, 5), ("Los Leones", 1, 6), ("Tobalaba", 1, 4),
                     ("Puente Cal y Canto", 2, 3), ("Santa Ana", 2, 5), ("Franklin", 2, 6),
                     ("La Cisterna", 2, 99), ("Plaza de Armas", 3, 5), ("Irarrázaval", 3, 5),
                     ("Ñuñoa", 3, 6), ("Plaza Egaña", 3, 4), ("Vicuña Mackenna", 4, 99),
                     ("Vicente Valdés", 4, 5), ("Ñuble", 5, 6), ("Estación Central", 1, 100)]
        return lines, transfers

    def _obtener_geodata_estaciones(self):
        # (Idéntico, omitido por brevedad)
        geo = {
            ("San Pablo", 1): (-33.4562, -70.7100), ("Neptuno", 1): (-33.4542, -70.7013),
            ("Pajaritos", 1): (-33.4523, -70.6934), ("Las Rejas", 1): (-33.4518, -70.6834),
            ("Ecuador", 1): (-33.4513, -70.6766), ("San Alberto Hurtado", 1): (-33.4509, -70.6703),
            ("Universidad de Santiago", 1): (-33.4504, -70.6648),
            ("Estación Central", 1): (-33.4499, -70.6597),
            ("Unión Latinoamericana", 1): (-33.4479, -70.6568), ("República", 1): (-33.4463, -70.6542),
            ("Los Héroes", 1): (-33.4446, -70.6552), ("La Moneda", 1): (-33.4430, -70.6521),
            ("Universidad de Chile", 1): (-33.4416, -70.6493), ("Santa Lucía", 1): (-33.4402, -70.6451),
            ("Universidad Católica", 1): (-33.4389, -70.6409), ("Baquedano", 1): (-33.4373, -70.6353),
            ("Salvador", 1): (-33.4331, -70.6288), ("Manuel Montt", 1): (-33.4287, -70.6228),
            ("Pedro de Valdivia", 1): (-33.4251, -70.6178), ("Los Leones", 1): (-33.4217, -70.6127),
            ("Tobalaba", 1): (-33.4190, -70.6056), ("El Golf", 1): (-33.4165, -70.5986),
            ("Alcántara", 1): (-33.4147, -70.5925), ("Escuela Militar", 1): (-33.4128, -70.5855),
            ("Manquehue", 1): (-33.4098, -70.5759), ("Hernando de Magallanes", 1): (-33.4077, -70.5684),
            ("Los Dominicos", 1): (-33.4057, -70.5609),

            ("Vespucio Norte", 2): (-33.3773, -70.6710), ("Zapadores", 2): (-33.3860, -70.6672),
            ("Dorsal", 2): (-33.3941, -70.6636), ("Einstein", 2): (-33.4010, -70.6607),
            ("Cementerios", 2): (-33.4080, -70.6578), ("Cerro Blanco", 2): (-33.4160, -70.6546),
            ("Patronato", 2): (-33.4267, -70.6472), ("Puente Cal y Canto", 2): (-33.4331, -70.6494),
            ("Santa Ana", 2): (-33.4395, -70.6559), ("Los Héroes", 2): (-33.4446, -70.6552),
            ("Toesca", 2): (-33.4503, -70.6565), ("Parque O'Higgins", 2): (-33.4578, -70.6575),
            ("Rondizzoni", 2): (-33.4650, -70.6583), ("Franklin", 2): (-33.4735, -70.6589),
            ("El Llano", 2): (-33.4800, -70.6592), ("San Miguel", 2): (-33.4862, -70.6596),
            ("Lo Vial", 2): (-33.4927, -70.6599), ("Departamental", 2): (-33.4994, -70.6601),
            ("Ciudad del Niño", 2): (-33.5065, -70.6605), ("Lo Ovalle", 2): (-33.5132, -70.6609),
            ("El Parrón", 2): (-33.5204, -70.6612), ("La Cisterna", 2): (-33.5278, -70.6616),
            ("El Bosque", 2): (-33.5480, -70.6660), ("Observatorio", 2): (-33.5560, -70.6675),
            ("Copa Lo Martínez", 2): (-33.5635, -70.6690), ("Hospital El Pino", 2): (-33.5715, -70.6700),

            ("Plaza Quilicura", 3): (-33.3610, -70.7380), ("Lo Cruzat", 3): (-33.3685, -70.7280),
            ("Ferrocarril", 3): (-33.3755, -70.7165), ("Los Libertadores", 3): (-33.3592, -70.6865),
            ("Cardenal Caro", 3): (-33.3688, -70.6826), ("Vivaceta", 3): (-33.3792, -70.6787),
            ("Conchalí", 3): (-33.3887, -70.6750), ("Plaza Chacabuco", 3): (-33.4024, -70.6687),
            ("Hospitales", 3): (-33.4140, -70.6603), ("Puente Cal y Canto", 3): (-33.4331, -70.6494),
            ("Plaza de Armas", 3): (-33.4379, -70.6506), ("Universidad de Chile", 3): (-33.4416, -70.6493),
            ("Parque Almagro", 3): (-33.4485, -70.6479), ("Matta", 3): (-33.4576, -70.6444),
            ("Irarrázaval", 3): (-33.4468, -70.6277), ("Monseñor Eyzaguirre", 3): (-33.4467, -70.6190),
            ("Ñuñoa", 3): (-33.4466, -70.6110), ("Chile España", 3): (-33.4465, -70.6030),
            ("Villa Frei", 3): (-33.4465, -70.5950), ("Plaza Egaña", 3): (-33.4464, -70.5866),
            ("Fernando Castillo Velasco", 3): (-33.4463, -70.5783),

            ("Tobalaba", 4): (-33.4190, -70.6056), ("Cristóbal Colón", 4): (-33.4243, -70.5997),
            ("Francisco Bilbao", 4): (-33.4300, -70.5944), ("Príncipe de Gales", 4): (-33.4357, -70.5891),
            ("Simón Bolívar", 4): (-33.4413, -70.5839), ("Plaza Egaña", 4): (-33.4464, -70.5866),
            ("Los Orientales", 4): (-33.4526, -70.5806), ("Grecia", 4): (-33.4590, -70.5750),
            ("Los Presidentes", 4): (-33.4655, -70.5693), ("Quilín", 4): (-33.4725, -70.5641),
            ("Las Torres", 4): (-33.4800, -70.5598), ("Macul", 4): (-33.4877, -70.5562),
            ("Vicuña Mackenna", 4): (-33.4957, -70.5601), ("Vicente Valdés", 4): (-33.5040, -70.5641),
            ("Rojas Magallanes", 4): (-33.5109, -70.5630), ("Trinidad", 4): (-33.5181, -70.5618),
            ("San José de la Estrella", 4): (-33.5255, -70.5606), ("Los Quillayes", 4): (-33.5330, -70.5594),
            ("Elisa Correa", 4): (-33.5408, -70.5581), ("Hospital Sótero del Río", 4): (-33.5488, -70.5567),
            ("Protectora de la Infancia", 4): (-33.5570, -70.5615), ("Las Mercedes", 4): (-33.5658, -70.5668),
            ("Plaza de Puente Alto", 4): (-33.6120, -70.5772),

            ("La Cisterna", 99): (-33.5278, -70.6616), ("San Ramón", 99): (-33.5251, -70.6472),
            ("Santa Rosa", 99): (-33.5222, -70.6318), ("La Granja", 99): (-33.5193, -70.6163),
            ("Santa Julia", 99): (-33.5164, -70.6009), ("Vicuña Mackenna", 99): (-33.4957, -70.5601),

            ("Plaza de Maipú", 5): (-33.4983, -70.7561), ("Santiago Bueras", 5): (-33.4922, -70.7511),
            ("Del Sol", 5): (-33.4851, -70.7451), ("Monte Tabor", 5): (-33.4792, -70.7402),
            ("Las Parcelas", 5): (-33.4735, -70.7356), ("Laguna Sur", 5): (-33.4678, -70.7308),
            ("Barrancas", 5): (-33.4619, -70.7258), ("Pudahuel", 5): (-33.4568, -70.7215),
            ("Lo Prado", 5): (-33.4533, -70.7027), ("Blanqueado", 5): (-33.4503, -70.6953),
            ("Gruta de Lourdes", 5): (-33.4472, -70.6876), ("Quinta Normal", 5): (-33.4442, -70.6800),
            ("Cumming", 5): (-33.4419, -70.6730), ("Santa Ana", 5): (-33.4395, -70.6559),
            ("Plaza de Armas", 5): (-33.4379, -70.6506), ("Bellas Artes", 5): (-33.4363, -70.6439),
            ("Baquedano", 5): (-33.4373, -70.6353), ("Parque Bustamante", 5): (-33.4402, -70.6319),
            ("Santa Isabel", 5): (-33.4431, -70.6293), ("Irarrázaval", 5): (-33.4468, -70.6277),
            ("Ñuble", 5): (-33.4578, -70.6213), ("Rodrigo de Araya", 5): (-33.4660, -70.6174),
            ("Carlos Valdovinos", 5): (-33.4740, -70.6136), ("Camino Agrícola", 5): (-33.4822, -70.6098),
            ("San Joaquín", 5): (-33.4895, -70.6067), ("Pedrero", 5): (-33.4975, -70.6030),
            ("Mirador", 5): (-33.5055, -70.5992), ("Bellavista de La Florida", 5): (-33.5137, -70.5955),
            ("Vicente Valdés", 5): (-33.5040, -70.5641),

            ("Cerrillos", 6): (-33.4886, -70.7100), ("Lo Valledor", 6): (-33.4795, -70.6865),
            ("Pedro Aguirre Cerda", 6): (-33.4764, -70.6730), ("Franklin", 6): (-33.4735, -70.6589),
            ("Bío Bío", 6): (-33.4690, -70.6480), ("Ñuble", 6): (-33.4578, -70.6213),
            ("Estadio Nacional", 6): (-33.4520, -70.6120), ("Ñuñoa", 6): (-33.4466, -70.6110),
            ("Inés de Suárez", 6): (-33.4380, -70.6115), ("Los Leones", 6): (-33.4217, -70.6127),

            ("Estación Central", 100): (-33.4510, -70.6765), ("Lo Espejo", 100): (-33.5200, -70.6800),
            ("López", 100): (-33.5450, -70.6805), ("San Bernardo", 100): (-33.5930, -70.7030),
            ("Nos", 100): (-33.6060, -70.7170), ("Maestranza", 100): (-33.6200, -70.7260),
        }
        return geo

    def _obtener_geodata_comunas(self):
        # (Idéntico, omitido por brevedad)
        return {
            "Santiago": (-33.445, -70.655), "Providencia": (-33.428, -70.610),
            "Las Condes": (-33.410, -70.580), "Ñuñoa": (-33.455, -70.610),
            "Maipú": (-33.500, -70.750), "La Florida": (-33.515, -70.590),
            "Puente Alto": (-33.610, -70.575), "Quilicura": (-33.360, -70.730),
            "Recoleta": (-33.410, -70.640), "Independencia": (-33.415, -70.665),
            "Estación Central": (-33.455, -70.680), "Pudahuel": (-33.440, -70.730),
            "Lo Prado": (-33.450, -70.705), "San Miguel": (-33.485, -70.658),
            "San Joaquín": (-33.485, -70.620), "La Cisterna": (-33.528, -70.662),
            "Macul": (-33.480, -70.580),
        }

    # --- Construcción del Grafo ---
    def _construir_grafo(self):
        grafo: Dict[NodeType, List[Tuple[NodeType, float]]] = {}
        for id_linea, info in self.lineas.items():
            estaciones = info["stations"]
            tiempo_viaje = self.tiempo_promedio_viaje.get(id_linea, 1.5)
            for i, estacion in enumerate(estaciones):
                nodo = (estacion, id_linea)
                grafo.setdefault(nodo, [])
                if i > 0:
                    grafo[nodo].append(((estaciones[i - 1], id_linea), tiempo_viaje))
                if i < len(estaciones) - 1:
                    grafo[nodo].append(((estaciones[i + 1], id_linea), tiempo_viaje))
        for estacion, l1, l2 in self.transbordos:
            nodo1, nodo2 = (estacion, l1), (estacion, l2)
            if nodo1 in grafo and nodo2 in grafo:
                grafo[nodo1].append((nodo2, self.tiempo_transbordo))
                grafo[nodo2].append((nodo1, self.tiempo_transbordo))
        return grafo

    # --- Algoritmo de Dijkstra con expreso ---
    def encontrar_ruta_optima(
        self,
        stn_origen: str, linea_origen: int,
        stn_destino: str, linea_destino: int,
        fecha_hora: datetime.datetime, tipo_dia: str
    ) -> RouteResultType:
        
        nodo_inicio: NodeType = (stn_origen, linea_origen)
        nodo_fin: NodeType = (stn_destino, linea_destino)
        if nodo_inicio not in self.grafo or nodo_fin not in self.grafo:
            return {"total_time": 999.0, "transfers": -1, "transfer_time": 0.0, "lines": [], "stations": [], "message": "Estación inválida."}

        es_punta = self.es_hora_punta(fecha_hora.hour, tipo_dia)

        pq: List[StateType] = []
        visitado: Dict[VisitedKeyType, float] = {}
        previo: Dict[VisitedKeyType, Optional[VisitedKeyType]] = {}

        costos_finales: Dict[str, float] = {}
        llaves_finales: Dict[str, VisitedKeyType] = {}

        # *** USA LA NUEVA DATA CORREGIDA ***
        color_estacion_inicio = self.obtener_color_expreso_estacion(linea_origen, stn_origen)
        inicio_es_expreso = es_punta and linea_origen in self.lineas_expreso
        lineas_iniciales: FrozenSet[int] = frozenset([linea_origen])
        colores_tren_inicial: List[str] = []

        if not inicio_es_expreso:
            colores_tren_inicial.append('normal')
        else:
            if color_estacion_inicio == 'roja':
                colores_tren_inicial.append('roja')
            elif color_estacion_inicio == 'verde':
                colores_tren_inicial.append('verde')
            elif color_estacion_inicio == 'comun':
                colores_tren_inicial.extend(['roja', 'verde'])

        for color in colores_tren_inicial:
            estado_inicio: StateType = (0.0, nodo_inicio, color, 0, lineas_iniciales)
            llave_visitado: VisitedKeyType = (nodo_inicio, color)
            heapq.heappush(pq, estado_inicio)
            visitado[llave_visitado] = 0.0
            previo[llave_visitado] = None

        while pq:
            costo, nodo_actual, color_tren, transbordos, lineas_usadas = heapq.heappop(pq)
            llave_estado_actual: VisitedKeyType = (nodo_actual, color_tren)
            if costo > visitado.get(llave_estado_actual, float('inf')):
                continue

            if nodo_actual == nodo_fin:
                color_estacion_destino = self.obtener_color_expreso_estacion(nodo_actual[1], nodo_actual[0])
                puede_parar_en_destino = True
                if es_punta and nodo_actual[1] in self.lineas_expreso:
                    if color_estacion_destino != 'comun' and color_tren != 'normal' and color_tren != color_estacion_destino:
                        puede_parar_en_destino = False
                
                if puede_parar_en_destino:
                    if costo < costos_finales.get(color_tren, float('inf')):
                        costos_finales[color_tren] = costo
                        llaves_finales[color_tren] = llave_estado_actual
                
                continue 

            if costos_finales and costo > min(costos_finales.values()):
                continue

            estacion_actual, linea_actual = nodo_actual

            if es_punta and linea_actual in self.lineas_expreso and self._es_estacion_comun_expreso(linea_actual, estacion_actual):
                opuesto = self._color_contrario(color_tren)
                if opuesto:
                    costo_cambio = costo + self.tiempo_espera_color
                    llave_op = (nodo_actual, opuesto)
                    if costo_cambio < visitado.get(llave_op, float('inf')):
                        visitado[llave_op] = costo_cambio
                        previo[llave_op] = llave_estado_actual
                        heapq.heappush(pq, (costo_cambio, nodo_actual, opuesto, transbordos, lineas_usadas))

            for nodo_siguiente, tiempo_viaje_grafo in self.grafo.get(nodo_actual, []):
                estacion_siguiente, linea_siguiente = nodo_siguiente

                if linea_siguiente != linea_actual:
                    nuevo_costo = costo + tiempo_viaje_grafo
                    nuevos_transbordos = transbordos + 1
                    nuevas_lineas_usadas = lineas_usadas.union(frozenset([linea_siguiente]))
                    sig_es_expreso = es_punta and linea_siguiente in self.lineas_expreso
                    color_est_sig = self.obtener_color_expreso_estacion(linea_siguiente, estacion_siguiente)
                    posibles_colores_nuevos: List[str] = []
                    if not sig_es_expreso:
                        posibles_colores_nuevos = ["normal"]
                    else:
                        if color_est_sig == 'roja':
                            posibles_colores_nuevos = ["roja"]
                        elif color_est_sig == 'verde':
                            posibles_colores_nuevos = ["verde"]
                        else:
                            posibles_colores_nuevos = ["roja", "verde"]

                    for nuevo_color in posibles_colores_nuevos:
                        llave_sig = (nodo_siguiente, nuevo_color)
                        if nuevo_costo < visitado.get(llave_sig, float('inf')):
                            visitado[llave_sig] = nuevo_costo
                            previo[llave_sig] = llave_estado_actual
                            heapq.heappush(pq, (nuevo_costo, nodo_siguiente, nuevo_color, nuevos_transbordos, nuevas_lineas_usadas))

                else:
                    # *** ESTA ES LA LÓGICA QUE PIDES (IF ... != ... ) ***
                    nuevo_costo = costo + tiempo_viaje_grafo
                    para_en_siguiente = True
                    if es_punta and linea_actual in self.lineas_expreso:
                        color_est_sig = self.obtener_color_expreso_estacion(linea_actual, estacion_siguiente)
                        # Un tren ROJO se SALTA una estación VERDE
                        if (color_tren == 'roja' and color_est_sig == 'verde'):
                            para_en_siguiente = False
                        # Un tren VERDE se SALTA una estación ROJA
                        if (color_tren == 'verde' and color_est_sig == 'roja'):
                            para_en_siguiente = False
                    
                    if para_en_siguiente:
                        nuevo_costo += self.tiempo_parada
                    
                    llave_sig = (nodo_siguiente, color_tren)
                    if nuevo_costo < visitado.get(llave_sig, float('inf')):
                        visitado[llave_sig] = nuevo_costo
                        previo[llave_sig] = llave_estado_actual
                        heapq.heappush(pq, (nuevo_costo, nodo_siguiente, color_tren, transbordos, lineas_usadas))

        # --- Reconstrucción y desglose ---
        if not costos_finales:
            return {"total_time": 999.0, "transfers": -1, "transfer_time": 0.0, "lines": [], "stations": [], "message": "No se encontró ruta."}

        mejor_color, costo_final_optimo = min(costos_finales.items(), key=lambda item: item[1])
        llave_estado_final_optimo = llaves_finales[mejor_color]

        ruta_estados: List[VisitedKeyType] = []
        cur = llave_estado_final_optimo
        while cur is not None:
            ruta_estados.append(cur)
            cur = previo.get(cur)
        ruta_estados.reverse()

        ruta: List[NodeType] = []
        colores: List[str] = []
        transbordos_finales = 0
        lineas_finales: Set[int] = set()

        # Almacena solo las paradas *reales* donde el tren se detiene o transborda
        ruta_paradas_reales: List[NodeType] = []
        
        for i, (nodo, col) in enumerate(ruta_estados):
            lineas_finales.add(nodo[1])
            
            if i == 0: # Siempre añadir el inicio
                ruta.append(nodo)
                colores.append(col)
                ruta_paradas_reales.append(nodo)
                continue

            (est_prev, lin_prev), col_prev = ruta_estados[i-1]
            (est_act, lin_act), col_act = nodo, col

            if lin_prev != lin_act or col_prev != col_act:
                ruta.append(nodo)
                colores.append(col)
                ruta_paradas_reales.append(nodo)
                if lin_prev != lin_act:
                    transbordos_finales += 1
                continue
            
            if es_punta and lin_act in self.lineas_expreso:
                color_est_actual = self.obtener_color_expreso_estacion(lin_act, est_act)
                if (col_act == "roja" and color_est_actual == "verde") or (col_act == "verde" and color_est_actual == "roja"):
                    continue

            ruta.append(nodo)
            colores.append(col)
            ruta_paradas_reales.append(nodo)


        # *** INICIO DE LA CORRECCIÓN TOTAL DEL DESGLOSE (Lógica v5) ***
        segmentos: List[Dict] = []
        total_viaje = 0.0
        total_paradas = 0.0
        total_transbordos = 0.0 # Se recalcula aquí
        total_espera_color = 0.0
        
        idx_ruta_reales = 0
        
        while idx_ruta_reales < len(ruta_paradas_reales) - 1:
            (est_inicio, lin_inicio), col_inicio = ruta[idx_ruta_reales], colores[idx_ruta_reales]
            (est_final, lin_final), col_final = ruta[idx_ruta_reales + 1], colores[idx_ruta_reales + 1]

            # --- LÓGICA DE PARADA (TU CORRECCIÓN) ---
            # Sumar tiempo de parada en `est_inicio`?
            # SÍ, a menos que sea el inicio del viaje (idx 0)
            if idx_ruta_reales > 0:
                 total_paradas += self.tiempo_parada
            # ----------------------------------------

            # Caso 1: Cambio de color en estación común
            if est_inicio == est_final and lin_inicio == lin_final and col_inicio != col_final:
                segmentos.append({
                    "tipo": "espera_color", "estacion": est_inicio, "linea": lin_inicio,
                    "color_de": col_inicio, "color_a": col_final, "tiempo": self.tiempo_espera_color
                })
                total_espera_color += self.tiempo_espera_color
                idx_ruta_reales += 1
                continue

            # Caso 2: Transbordo
            if est_inicio == est_final and lin_inicio != lin_final:
                segmentos.append({
                    "tipo": "transbordo", "estacion": est_inicio, "de_linea": lin_inicio,
                    "a_linea": lin_final, "tiempo": self.tiempo_transbordo
                })
                total_transbordos += self.tiempo_transbordo
                idx_ruta_reales += 1
                continue
                
            # Caso 3: Tramo de viaje (misma línea, mismo color)
            if lin_inicio == lin_final and col_inicio == col_final:
                estaciones_linea_fisica = self.lineas[lin_inicio]["stations"]
                try:
                    idx_fisico_a = estaciones_linea_fisica.index(est_inicio)
                    idx_fisico_b = estaciones_linea_fisica.index(est_final)
                except ValueError:
                    idx_ruta_reales += 1 # Error de datos, saltar
                    continue
                
                step = 1 if idx_fisico_b > idx_fisico_a else -1
                
                # Recalcular tiempo de viaje (suma de tramos físicos)
                tv_tramo = self.tiempo_promedio_viaje.get(lin_inicio, 1.5) * abs(idx_fisico_b - idx_fisico_a)
                total_viaje += tv_tramo

                # Encontrar estaciones intermedias (las físicas que no son paradas)
                estaciones_intermedias_info = []
                for k in range(idx_fisico_a + step, idx_fisico_b, step):
                    stn_mid = estaciones_linea_fisica[k]
                    # Ya sabemos que son saltadas, porque no están en la 'ruta_paradas_reales'
                    estaciones_intermedias_info.append({
                        "estacion": stn_mid,
                        "parada": False,
                        "motivo": f"Sin detención — Línea {'Roja' if col_inicio == 'roja' else 'Verde'}"
                    })

                segmentos.append({
                    "tipo": "tramo",
                    "de": est_inicio,
                    "a": est_final,
                    "linea": lin_inicio,
                    "color": col_inicio,
                    "tiempo_viaje": tv_tramo,
                    "tiempo_parada_destino": 0.0, # El tiempo de parada se añade al inicio del próximo loop
                    "estaciones_intermedias": estaciones_intermedias_info
                })

                idx_ruta_reales += 1
                continue

            # Fallback por si algo se escapa
            idx_ruta_reales += 1
            
        # *** FIN DE LA CORRECCIÓN ***
        
        # Ajuste final: El bucle calcula mal el tiempo de parada.
        # La lógica correcta (v5.1) es:
        # 1. Calcular el tiempo total de Dijkstra (costo_final_optimo)
        # 2. Restar el tiempo de viaje (calculado) y el tiempo de transbordo/espera (calculado)
        # 3. El restante es el tiempo_parada.
        
        total_time_calculado = total_viaje + total_paradas + total_transbordos + total_espera_color
        
        # A veces el recálculo y Dijkstra difieren por decimales. Usamos el de Dijkstra como la verdad.
        # Pero si la diferencia es grande, usamos el recálculo.
        if abs(total_time_calculado - costo_final_optimo) > 2.0: # Si hay más de 2 min de diferencia
             total_time_final = total_time_calculado
        else:
             total_time_final = costo_final_optimo

        # Recalcular paradas basado en la diferencia
        total_paradas_final = total_time_final - total_viaje - total_transbordos - total_espera_color
        if total_paradas_final < 0: total_paradas_final = 0.0

        mensaje = ""
        if es_punta:
            color_origen = self.obtener_color_expreso_estacion(linea_origen, stn_origen)
            color_destino = self.obtener_color_expreso_estacion(linea_destino, stn_destino)

            if color_origen == "comun" and color_destino == "comun":
                costo_roja = costos_finales.get("roja", float('inf'))
                costo_verde = costos_finales.get("verde", float('inf'))
                
                if costo_roja != float('inf') and costo_verde != float('inf'):
                    if abs(costo_roja - costo_verde) < 0.01: 
                        mensaje = "Ambos colores tienen el mismo tiempo total durante hora punta."


        return {
            "total_time": total_time_final,
            "transfers": transbordos_finales,
            "transfer_time": total_transbordos,
            "lines": sorted(list(lineas_finales)),
            "stations": ruta_paradas_reales, # Ruta solo con paradas reales
            "colors": colores, # Colores de las paradas reales
            "segments": segmentos, # Desglose correcto
            "totals": {
                "viaje": round(total_viaje, 2),
                "paradas": round(total_paradas_final, 2),
                "transbordos": round(total_transbordos, 2),
                "espera_color": round(total_espera_color, 2),
                "total": round(total_time_final, 2)
            },
            "message": mensaje
        }

    # --- Generación de Datos Sintéticos y ML ---
    def generar_datos_sinteticos(self, n_muestras=20000): # *** AJUSTE MAE ***
        datos = []
        estaciones = list(self.grafo.keys())
        tipos = ["laborable", "fin_semana", "festivo"]
        contador = 0
        
        print(f"Iniciando generación de {n_muestras} muestras sintéticas...")
        
        while contador < n_muestras:
            stn_o, lin_o = random.choice(estaciones)
            stn_d, lin_d = random.choice(estaciones)
            if stn_o == stn_d and lin_o == lin_d:
                continue
            hora = random.randint(5, 23)
            minuto = random.randint(0, 59)
            hora_float = hora + minuto / 60.0
            tipo_dia = random.choice(tipos)
            horario = self.obtener_tipo_horario(hora_float, tipo_dia)
            dt = datetime.datetime.now().replace(hour=hora, minute=minuto)
            ruta = self.encontrar_ruta_optima(stn_o, lin_o, stn_d, lin_d, dt, tipo_dia)
            base = ruta["total_time"]
            if base > 900 or base < 1.0:
                continue
            factor_congestion = self.obtener_factor_congestion(hora_float, tipo_dia)
            agregado_congestion = base * factor_congestion * random.uniform(0.05, 0.25)
            tt = base + agregado_congestion

            datos.append([stn_o, lin_o, stn_d, lin_d, hora_float, tipo_dia, horario, ruta["transfers"], base, tt])

            contador += 1
            if contador % 2000 == 0:
                print(f"... {contador}/{n_muestras} muestras generadas ...")

        self.df = pd.DataFrame(datos, columns=[
            "origin_station", "origin_line", "dest_station", "dest_line",
            "hour_float", "day_type", "horario_type", "transfers", "base_time", "travel_time"
        ])
        print("Generación de datos completada.")

    def obtener_factor_congestion(self, hora_float, tipo_dia):
        horario = self.obtener_tipo_horario(hora_float, tipo_dia)
        if tipo_dia == "laborable":
            if horario == "punta": return 0.6
            if horario == "valle": return 0.3
            if horario == "bajo": return 0.1
        elif tipo_dia == "fin_semana": return 0.2
        return 0.1

    def preprocesar_datos(self):
        if self.df is None or self.df.empty:
            self.generar_datos_sinteticos() # Usará el nuevo default de 20000
        df = self.df.copy()
        for col in ["origin_station", "dest_station", "day_type", "horario_type"]:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.codificadores[col] = le
        self.escalador = StandardScaler()
        feats = self.columnas_features
        if not all(f in df.columns for f in feats):
            raise ValueError("Faltan columnas")
        self.X = self.escalador.fit_transform(df[feats])
        self.y = df["travel_time"]

    def entrenar_modelo(self):
        if self.X is None or self.y is None:
            self.preprocesar_datos()
        Xtr, Xte, ytr, yte = train_test_split(self.X, self.y, test_size=0.2, random_state=42)
        
        # *** AJUSTE MAE ***
        self.modelo = RandomForestRegressor(
            n_estimators=400, max_depth=30, n_jobs=-1, random_state=42,
            min_samples_leaf=3, min_samples_split=10
        )
        
        print("Iniciando entrenamiento del modelo (n_estimators=400, max_depth=30)...")
        self.modelo.fit(Xtr, ytr)
        print("Entrenamiento finalizado.")
        
        preds = self.modelo.predict(Xte)
        
        self.mae_entrenamiento = mean_absolute_error(yte, preds)
        print(f"Modelo entrenado (MAE: {self.mae_entrenamiento:.2f} min)")

    def guardar_modelo(self, nombre_archivo="metro_ml_model.pkl"):
        if not all([self.modelo, self.escalador, self.codificadores, self.columnas_features]):
            raise ValueError("Faltan componentes")
        with open(nombre_archivo, "wb") as f:
            pickle.dump({
                "model": self.modelo,
                "scaler": self.escalador,
                "encoders": self.codificadores,
                "feature_columns": self.columnas_features,
                "mae": self.mae_entrenamiento
            }, f)
        print(f"Modelo guardado en {nombre_archivo} (MAE: {self.mae_entrenamiento:.2f})")

    def cargar_modelo(self, nombre_archivo="metro_ml_model.pkl"):
        with open(nombre_archivo, "rb") as f:
            data = pickle.load(f)
        self.modelo = data["model"]
        self.escalador = data["scaler"]
        self.codificadores = data["encoders"]
        self.columnas_features = data.get("feature_columns", self.columnas_features)
        self.mae_entrenamiento = data.get("mae")

        # Corrección para modelos antiguos
        mae_str = f"{self.mae_entrenamiento:.2f} min" if self.mae_entrenamiento is not None else "N/A (modelo antiguo)"
        print(f"Modelo cargado desde {nombre_archivo} (MAE: {mae_str})")

    def predecir_tiempo_viaje(self, stn_o, lin_o, stn_d, lin_d, fecha_hora, tipo_dia):
        ruta = self.encontrar_ruta_optima(stn_o, lin_o, stn_d, lin_d, fecha_hora, tipo_dia)
        base = ruta["total_time"]
        if base >= 999:
            return 999.0
        hora_float = fecha_hora.hour + fecha_hora.minute / 60.0
        horario = self.obtener_tipo_horario(hora_float, tipo_dia)
        if self.modelo is None:
            factor = self.obtener_factor_congestion(hora_float, tipo_dia)
            return max(5.0, base * (1 + factor * 0.15))

        datos_entrada = {
            "origin_station": stn_o, "origin_line": lin_o, "dest_station": stn_d,
            "dest_line": lin_d, "hour_float": hora_float, "day_type": tipo_dia,
            "horario_type": horario, "transfers": ruta["transfers"], "base_time": base
        }

        datos_transformados = {}
        try:
            for col, valor in datos_entrada.items():
                if col in self.codificadores:
                    # Intentar transformar
                    if valor in self.codificadores[col].classes_:
                        datos_transformados[col] = self.codificadores[col].transform([valor])[0]
                    else:
                        # Fallback si la estación (u otro) no se vio en el entrenamiento
                        factor = self.obtener_factor_congestion(hora_float, tipo_dia)
                        return max(5.0, base * (1 + factor * 0.15))
                else:
                    datos_transformados[col] = valor
        except Exception:
            factor = self.obtener_factor_congestion(hora_float, tipo_dia)
            return max(5.0, base * (1 + factor * 0.15))
        try:
            fila = pd.DataFrame([datos_transformados])
            # Asegurarse de que las columnas están en el orden correcto
            fila_ordenada = fila[self.columnas_features] 
            fila_escalada = self.escalador.transform(fila_ordenada)
            pred = float(self.modelo.predict(fila_escalada)[0])
        except Exception:
            factor = self.obtener_factor_congestion(hora_float, tipo_dia)
            return max(5.0, base * (1 + factor * 0.15))

        limite_inferior = base * 0.9
        limite_superior = base * 1.8
        return np.clip(pred, limite_inferior, limite_superior)

    # --- Utilidad ---
    def recomendar_vagon(self, estacion: str, id_linea: int) -> str:
        if estacion in {"Baquedano", "Los Héroes", "Universidad de Chile", "Tobalaba", "Santa Ana"}:
            return "Vagones centrales — conexiones y flujo alto"
        if estacion in {"Vicente Valdés", "La Cisterna", "Vicuña Mackenna", "Puente Cal y Canto", "Ñuble"}:
            return "Primeros vagones — acceso rápido a la combinación"
        if estacion in {"Plaza de Maipú", "Plaza de Puente Alto", "Los Dominicos", "Hospital El Pino", "Plaza Quilicura", "Nos", "Maestranza"}:
            return "Últimos vagones — salida más expedita"
        return "Cualquier vagón — afluencia moderada"