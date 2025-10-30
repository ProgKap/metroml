import json
import math
from urllib.request import urlopen
from urllib.error import URLError
from typing import List, Tuple, Dict, Any, Optional

import plotly.graph_objects as go

# Centro aproximado de Santiago (para proyección plana simple)
_LAT0 = -33.45
_LON0 = -70.65
_COS_LAT0 = math.cos(math.radians(_LAT0))

def _latlon_to_xy(lat: float, lon: float) -> Tuple[float, float]:
    """
    Proyección plana equirectangular simple (lat, lon → x, y) centrada en Santiago.
    Suficiente para escala ciudad; evita distorsiones grandes.
    """
    x = (lon - _LON0) * 111_320 * _COS_LAT0
    y = (lat - _LAT0) * 110_540
    return x, y

def point_to_xy(lat: float, lon: float) -> Tuple[float, float]:
    """Convierte (lat,lon) a (x,y) metros aproximados."""
    return _latlon_to_xy(lat, lon)

# --------------------------------------------------------------------------------------
# Carga de comunas
# --------------------------------------------------------------------------------------

def load_geojson_polygons(source: str) -> List[List[Tuple[float, float]]]:
    """
    Compatibilidad retro: devuelve solo anillos (lat,lon). Útil para contornos simples.
    """
    comms = load_geojson_communes(source)
    rings: List[List[Tuple[float, float]]] = []
    for c in comms:
        rings += c["rings"]
    return rings

def load_geojson_communes(source: str) -> List[Dict[str, Any]]:
    """
    Carga comunas desde GeoJSON y devuelve:
      [
        {"name": <str>, "rings": [ [(lat,lon),...], [(lat,lon),...] ]},
        ...
      ]
    Acepta Polygon/MultiPolygon. Intenta leer nombre desde varias claves comunes.
    """
    try:
        if source.startswith("http"):
            with urlopen(source) as f:
                data = json.loads(f.read().decode("utf-8"))
        else:
            with open(source, "r", encoding="utf-8") as f:
                data = json.load(f)
    except (URLError, FileNotFoundError, json.JSONDecodeError):
        return []

    features = data.get("features", [])
    communes: List[Dict[str, Any]] = []
    for ft in features:
        props = ft.get("properties", {}) or {}
        name = props.get("NOM_COM", props.get("NOM_COMUNA", props.get("name", props.get("Comuna", "Comuna"))))
        geom = ft.get("geometry", {}) or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        rings: List[List[Tuple[float, float]]] = []

        if gtype == "Polygon":
            for ring in coords:
                if len(ring) >= 3:
                    rings.append([(float(lat), float(lon)) for lon, lat in ring])
        elif gtype == "MultiPolygon":
            for poly in coords:
                for ring in poly:
                    if len(ring) >= 3:
                        rings.append([(float(lat), float(lon)) for lon, lat in ring])

        if rings:
            communes.append({"name": str(name), "rings": rings})

    return communes

# --------------------------------------------------------------------------------------
# Dibujo de comunas
# --------------------------------------------------------------------------------------

def polygons_to_scatter3d_traces(
    polygons: List[List[Tuple[float, float]]],
    z_level: float = -15.0,
    line_color: str = "rgba(190,220,255,0.55)",
    line_width: int = 1,
) -> List[go.Scatter3d]:
    """
    Convierte una lista de anillos (lat,lon) a trazas Scatter3d (solo contornos).
    """
    traces: List[go.Scatter3d] = []
    for ring in polygons:
        if len(ring) < 3:
            continue
        xs, ys, zs = [], [], []
        for (lat, lon) in ring + [ring[0]]:  # cerrar polígono
            x, y = _latlon_to_xy(lat, lon)
            xs.append(x)
            ys.append(y)
            zs.append(z_level)
        traces.append(
            go.Scatter3d(
                x=xs, y=ys, z=zs,
                mode="lines",
                line=dict(color=line_color, width=line_width),
                hoverinfo="skip",
                showlegend=False,
                name="Comuna",
            )
        )
    return traces

def commune_mesh_traces(
    rings: List[List[Tuple[float, float]]],
    z_level: float = -20.0,
    fill_color: str = "rgba(120,160,220,0.10)",
    opacity: float = 0.12,
) -> List[go.Mesh3d]:
    """
    Crea capas Mesh3d planas para dar “relleno suave” a las comunas.
    Un Mesh3d por anillo.
    """
    meshes: List[go.Mesh3d] = []
    for ring in rings:
        if len(ring) < 3:
            continue
        xs, ys = [], []
        for (lat, lon) in ring:
            x, y = _latlon_to_xy(lat, lon)
            xs.append(x); ys.append(y)
        zs = [z_level] * len(xs)
        meshes.append(
            go.Mesh3d(
                x=xs, y=ys, z=zs,
                color=fill_color,
                opacity=opacity,
                flatshading=True,
                hoverinfo="skip",
                showscale=False,
            )
        )
    return meshes

# --------------------------------------------------------------------------------------
# Geometría: punto en polígono
# --------------------------------------------------------------------------------------

def _point_in_ring(lat: float, lon: float, ring: List[Tuple[float, float]]) -> bool:
    """
    Ray casting en lat/lon (plano local). ring: lista [(lat,lon),...]
    """
    inside = False
    n = len(ring)
    for i in range(n):
        y1, x1 = ring[i]
        y2, x2 = ring[(i + 1) % n]
        # Cruce de segmentos con el rayo horizontal hacia +lon
        cond = ((x1 > lon) != (x2 > lon)) and \
               (lat < (y2 - y1) * (lon - x1) / (x2 - x1 + 1e-12) + y1)
        if cond:
            inside = not inside
    return inside

def find_commune_for_point(lat: float, lon: float, communes: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Devuelve el dict de la comuna que contiene el punto (o None)."""
    for c in communes:
        for ring in c["rings"]:
            if _point_in_ring(lat, lon, ring):
                return c
    return None

def ring_centroid(ring: List[Tuple[float, float]]) -> Tuple[float, float]:
    """Centroid aproximado para etiquetar (promedio simple)."""
    if not ring:
        return _LAT0, _LON0
    lat = sum(p[0] for p in ring) / len(ring)
    lon = sum(p[1] for p in ring) / len(ring)
    return lat, lon