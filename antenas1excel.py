import io
import re
import unicodedata

import folium
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from folium.plugins import Fullscreen, MeasureControl, TimestampedGeoJson
from streamlit_folium import st_folium

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(layout="wide", page_title="Software de Movilidad Forense")

st.markdown("""
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 0rem; }
        h1 { font-size: 22px !important; margin-top: -10px; }
        .metric-container {
            background-color: #f0f2f6; padding: 10px; border-radius: 8px;
            border: 1px solid #d1d5db; margin-bottom: 10px; text-align: center;
        }
        .metric-title { font-size: 18px; font-weight: bold; color: #1e3a8a; margin: 0; }
    </style>
""", unsafe_allow_html=True)

PALETA = ["#ef4444", "#3b82f6", "#22c55e", "#f59e0b", "#a855f7", "#06b6d4", "#ec4899", "#84cc16"]

# Paso del reloj en modo reproducción: etiqueta -> (periodo ISO 8601, Timedelta)
PASOS = {
    "1 minuto": ("PT1M", pd.Timedelta(minutes=1)),
    "5 minutos": ("PT5M", pd.Timedelta(minutes=5)),
    "15 minutos": ("PT15M", pd.Timedelta(minutes=15)),
    "1 hora": ("PT1H", pd.Timedelta(hours=1)),
    "6 horas": ("PT6H", pd.Timedelta(hours=6)),
    "1 día": ("P1D", pd.Timedelta(days=1)),
}

# Nombres de columnas del Excel del juzgado (normalizados) -> nombre interno
CANON_TRAFICO = {
    "numero": "Número", "imei": "IMEI", "fecha": "Fecha", "hora": "Hora", "celda": "Celda",
    "volumen (kb)": "Volumen (kb)", "celda direccion": "Dir_trafico",
}
CANON_TECNICO = {
    "celdaid": "CeldaID", "rango de consulta": "Rango", "rad cob (km)": "Rad Cob (KM)",
    "azimuth": "Azimuth", "lat": "Lat", "long": "Long", "a. horiz": "A. Horiz",
    "a. vert": "A. Vert", "celda direccion": "Dir_antena",
}


# --- FUNCIONES GEODÉSICAS ---
def calculate_endpoint(lat, lon, bearing, d_km):
    """Coordenadas finales dado punto inicial, rumbo (grados) y distancia (km)."""
    R = 6371.0
    lat_rad, lon_rad, b = np.radians(lat), np.radians(lon), np.radians(bearing)
    d_r = d_km / R
    lat2 = np.arcsin(np.sin(lat_rad) * np.cos(d_r) + np.cos(lat_rad) * np.sin(d_r) * np.cos(b))
    lon2 = lon_rad + np.arctan2(
        np.sin(b) * np.sin(d_r) * np.cos(lat_rad),
        np.cos(d_r) - np.sin(lat_rad) * np.sin(lat2),
    )
    return np.degrees(lat2), np.degrees(lon2)


def draw_sector(m, lat, lon, azimuth, beamwidth, radius_km, color="#10b981"):
    """Sector de cobertura (azimuth + ancho de haz + radio)."""
    if pd.isna(azimuth) or pd.isna(beamwidth) or pd.isna(radius_km):
        return
    points = [[lat, lon]]
    for angle in np.linspace(azimuth - beamwidth / 2.0, azimuth + beamwidth / 2.0, 30):
        lat_p, lon_p = calculate_endpoint(lat, lon, angle, radius_km)
        points.append([lat_p, lon_p])
    points.append([lat, lon])
    folium.Polygon(
        locations=points, color=color, fill=True, fill_color=color,
        fill_opacity=0.30, weight=2, interactive=False,
    ).add_to(m)


# --- LECTURA DEL EXCEL DEL JUZGADO ---
def _norm(s):
    """Minúsculas, sin tildes ni espacios sobrantes (para comparar encabezados)."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return s.lower().strip()


def leer_hoja(data: bytes, clave_hoja: str, col_clave: str, canon: dict):
    """Lee la hoja cuyo nombre contiene `clave_hoja`, detecta la fila de encabezados
    (la que contiene `col_clave`) y renombra las columnas según `canon`."""
    es_xls = data[:4] == b"\xd0\xcf\x11\xe0"
    if es_xls:
        # Los .xls de las empresas suelen traer una corrupción menor del contenedor:
        # se la ignora para poder leerlos igual.
        xl = pd.ExcelFile(io.BytesIO(data), engine="xlrd", engine_kwargs={"ignore_workbook_corruption": True})
    else:
        xl = pd.ExcelFile(io.BytesIO(data))

    hoja = next((s for s in xl.sheet_names if clave_hoja in _norm(s)), None)
    if hoja is None:
        raise ValueError(f"No encontré la hoja de «{clave_hoja}». Hojas del archivo: {xl.sheet_names}")

    raw = xl.parse(hoja, header=None, dtype=str)
    fila = next(
        (i for i in range(min(len(raw), 40)) if col_clave in [_norm(x) for x in raw.iloc[i].tolist()]),
        None,
    )
    if fila is None:
        raise ValueError(f"No encontré la fila de encabezados (columna «{col_clave}») en la hoja «{hoja}».")

    df = raw.iloc[fila + 1:].copy()
    df.columns = [canon.get(_norm(c), str(c).strip()) for c in raw.iloc[fila]]
    return df.dropna(how="all").reset_index(drop=True)


@st.cache_data(show_spinner="Procesando Excel del juzgado...")
def cargar_excel_juzgado(archivos: tuple, forzar_sur_oeste: bool):
    trafs, tecs = [], []
    for data in archivos:
        trafs.append(leer_hoja(data, "trafico", "numero", CANON_TRAFICO))
        tecs.append(leer_hoja(data, "tecnic", "celdaid", CANON_TECNICO))
    traf = pd.concat(trafs, ignore_index=True)
    tec = pd.concat(tecs, ignore_index=True).drop_duplicates().reset_index(drop=True)

    for df, req, nom in ((traf, ["Número", "Fecha", "Hora", "Celda"], "tráfico"),
                         (tec, ["CeldaID", "Lat", "Long"], "datos técnicos")):
        faltan = [c for c in req if c not in df.columns]
        if faltan:
            raise ValueError(f"Faltan columnas en la hoja de {nom}: {faltan}. Columnas encontradas: {list(df.columns)}")

    # ---------- Datos técnicos (antenas) ----------
    tec["CeldaID"] = tec["CeldaID"].astype(str).str.strip()
    for c in ["Lat", "Long", "Azimuth", "Rad Cob (KM)", "A. Horiz", "A. Vert"]:
        if c in tec.columns:
            tec[c] = pd.to_numeric(tec[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    if forzar_sur_oeste:
        for c in ["Lat", "Long"]:
            tec[c] = tec[c].apply(lambda x: -abs(x) if pd.notna(x) and x != 0 else x)
    if "Dir_antena" not in tec.columns:
        tec["Dir_antena"] = np.nan
    if "Rango" in tec.columns:
        r = tec["Rango"].astype(str).str.extract(r"(\d{2}/\d{2}/\d{4})\D+(\d{2}/\d{2}/\d{4})")
        tec["ini"] = pd.to_datetime(r[0], format="%d/%m/%Y", errors="coerce")
        tec["fin"] = pd.to_datetime(r[1], format="%d/%m/%Y", errors="coerce") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    else:
        tec["Rango"], tec["ini"], tec["fin"] = np.nan, pd.NaT, pd.NaT

    # ---------- Tráfico ----------
    traf["Número"] = traf["Número"].astype(str).str.strip()
    traf["Celda"] = traf["Celda"].astype(str).str.strip()
    fecha = traf["Fecha"].astype(str).str.split(" ").str[0]
    s = fecha + " " + traf["Hora"].astype(str).str.strip()
    ts = pd.to_datetime(s, format="%d-%m-%Y %H:%M:%S", errors="coerce")
    falta = ts.isna()
    if falta.any():
        ts[falta] = pd.to_datetime(s[falta], dayfirst=True, errors="coerce")
    traf["Timestamp"] = ts
    for c in ["IMEI", "Volumen (kb)", "Dir_trafico"]:
        if c not in traf.columns:
            traf[c] = np.nan
    traf["Volumen (kb)"] = pd.to_numeric(traf["Volumen (kb)"], errors="coerce")

    filas = len(traf)
    sin_fecha = int(traf["Timestamp"].isna().sum())
    traf = traf.dropna(subset=["Timestamp"])
    traf = traf[(traf["Número"] != "") & (traf["Celda"] != "")]

    # Varios registros GPRS con la misma hora y celda = un único evento
    ev = (
        traf.groupby(["Número", "Timestamp", "Celda"], as_index=False, sort=True)
        .agg(Registros=("Fecha", "size"), Volumen_kb=("Volumen (kb)", "sum"),
             IMEI=("IMEI", "first"), Dir_trafico=("Dir_trafico", "first"))
    )
    ev["_ev"] = np.arange(len(ev))

    # ---------- Cruce evento <-> antena, respetando la vigencia de cada dato técnico ----------
    # Una misma celda puede figurar varias veces con coordenadas distintas según el
    # "Rango de consulta". Prioridad: (1) vigente en la fecha del evento, (2) misma dirección
    # que figura en el tráfico, (3) rango más acotado, (4) rango más reciente.
    m = ev.merge(tec, left_on="Celda", right_on="CeldaID", how="left")
    t = m["Timestamp"]
    m["en_rango"] = (m["ini"].isna() | (t >= m["ini"])) & (m["fin"].isna() | (t <= m["fin"]))
    m["dir_ok"] = m["Dir_trafico"].astype(str).str.strip() == m["Dir_antena"].astype(str).str.strip()
    m["ancho"] = (m["fin"] - m["ini"]).dt.total_seconds().fillna(np.inf)
    m = m.sort_values(["_ev", "en_rango", "dir_ok", "ancho", "ini"],
                      ascending=[True, False, False, True, False], na_position="last")
    m["_k"] = m["Lat"].round(6).astype(str) + "|" + m["Long"].round(6).astype(str)

    mejor = m.drop_duplicates("_ev").copy()
    mismo_nivel = m.merge(mejor[["_ev", "en_rango", "dir_ok"]], on=["_ev", "en_rango", "dir_ok"])
    n_ubic = mismo_nivel.groupby("_ev")["_k"].nunique()
    mejor["Ambigua"] = (mejor["_ev"].map(n_ubic).fillna(1) > 1) | (~mejor["en_rango"] & mejor["Lat"].notna())

    sin_ubic_mask = mejor["Lat"].isna() | mejor["Long"].isna()
    sin_ubic = sorted(mejor.loc[sin_ubic_mask, "Celda"].unique().tolist())
    mejor = mejor[~sin_ubic_mask].sort_values(["Número", "Timestamp"]).reset_index(drop=True)
    mejor = mejor.rename(columns={"Número": "Linea"}).drop(
        columns=[c for c in ["_ev", "_k", "en_rango", "dir_ok", "ancho", "ini", "fin", "CeldaID", "Dir_trafico"] if c in mejor.columns]
    )

    vers = tec.groupby("CeldaID")[["Lat", "Long"]].nunique().max(axis=1)
    calidad = {
        "filas": filas, "sin_fecha": sin_fecha, "eventos": len(ev),
        "sin_ubic": sin_ubic, "eventos_sin_ubic": int(sin_ubic_mask.sum()),
        "ambiguos": int(mejor["Ambigua"].sum()), "ubicados": len(mejor),
        "celdas_2_versiones": int((vers > 1).sum()),
    }
    antenas = tec.dropna(subset=["Lat", "Long"]).drop_duplicates(["CeldaID", "Lat", "Long"]).reset_index(drop=True)
    return {"antenas": antenas, "eventos": mejor, "calidad": calidad}


# --- FUNCIONES DE MAPA ---
def crear_mapa(centro, tipo_mapa, zoom=14):
    if tipo_mapa == "Satelital":
        tiles, attr = "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}", "Google"
    else:
        # OpenStreetMap bloquea (403) los HTML abiertos desde archivo local; CARTO no tiene esa restricción
        tiles = "https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png"
        attr = "&copy; OpenStreetMap contributors &copy; CARTO"
    m = folium.Map(location=centro, zoom_start=zoom, tiles=tiles, attr=attr)
    Fullscreen().add_to(m)
    MeasureControl(primary_length_unit="kilometers").add_to(m)
    return m


def capas_comunes(m, df_ant, ver_todas, ver_antenas_periodo, ver_ambiguos, activas):
    if ver_todas:
        for t in df_ant.itertuples():
            folium.CircleMarker(
                [t.Lat, t.Long], radius=3, color="#9ca3af", fill=True,
                tooltip=f"Celda: {t.CeldaID}",
            ).add_to(m)
    if ver_antenas_periodo:
        for l in activas:
            g = l["periodo"].groupby(["Celda", "Lat", "Long"]).size().reset_index(name="n")
            for r in g.itertuples():
                folium.CircleMarker(
                    [r.Lat, r.Long], radius=5, color=l["color"], fill=True, fill_opacity=0.5,
                    tooltip=f"{l['nombre']} · Celda {r.Celda} · {r.n} eventos",
                ).add_to(m)
    if ver_ambiguos:
        for l in activas:
            a = l["periodo"][l["periodo"]["Ambigua"]].drop_duplicates(["Celda", "Lat", "Long"])
            for r in a.itertuples():
                folium.CircleMarker(
                    [r.Lat, r.Long], radius=10, color="#f97316", weight=2, fill=False,
                    tooltip=f"⚠ Ubicación ambigua · {l['nombre']} · Celda {r.Celda}",
                ).add_to(m)
    for wp in st.session_state.waypoints:
        folium.Marker(
            [wp["lat"], wp["lon"]], tooltip=wp["nombre"],
            icon=folium.Icon(color="blue", icon="location-dot", prefix="fa"),
        ).add_to(m)


def leyenda(m, activas):
    items = "".join(
        f"<div><span style='background:{l['color']};width:16px;height:4px;display:inline-block;"
        f"margin-right:6px;vertical-align:middle'></span>{l['nombre']}</div>"
        for l in activas
    )
    html = (
        "<div style='position:fixed;bottom:25px;left:25px;z-index:9999;background:white;"
        "padding:8px 10px;border:1px solid #999;border-radius:6px;font-size:12px'>"
        f"<b>Líneas</b>{items}</div>"
    )
    m.get_root().html.add_child(folium.Element(html))


# --- ESTADO ---
if "waypoints" not in st.session_state:
    st.session_state.waypoints = []

# --- BARRA LATERAL ---
with st.sidebar:
    st.header("📂 Carga de Datos")
    files_excel = st.file_uploader(
        "Excel del juzgado (.xls / .xlsx)", type=["xls", "xlsx"], accept_multiple_files=True,
        help="Debe tener las hojas de tráfico y de datos técnicos. Si el pedido vino en varias partes, cargá todas.",
    )

    st.divider()
    st.header("⚙️ Visualización")
    tipo_mapa = st.radio("Capa Base:", ["Satelital", "Común"])
    ver_rastro = st.checkbox("Mostrar camino recorrido (modo evento)", value=True)
    ver_antenas_periodo = st.checkbox("Mostrar antenas del período", value=True)
    ver_ambiguos = st.checkbox("Marcar ubicaciones ambiguas (naranja)", value=True)
    ver_todas = st.checkbox("Mostrar TODAS las torres del Excel", value=False)
    forzar_sur_oeste = st.checkbox("Forzar coordenadas Sur/Oeste (Argentina)", value=True)

    st.divider()
    st.header("📍 Waypoints Manuales")
    wp_nombre = st.text_input("Nombre / Referencia")
    wp_lat = st.text_input("Latitud")
    wp_lon = st.text_input("Longitud")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Añadir Punto", use_container_width=True) and wp_nombre and wp_lat and wp_lon:
            try:
                st.session_state.waypoints.append({
                    "nombre": wp_nombre,
                    "lat": float(wp_lat.replace(",", ".")),
                    "lon": float(wp_lon.replace(",", ".")),
                })
                st.rerun()
            except ValueError:
                st.error("Coordenadas inválidas")
    with c2:
        if st.session_state.waypoints and st.button("Limpiar Puntos", use_container_width=True):
            st.session_state.waypoints = []
            st.rerun()

# --- LÓGICA PRINCIPAL ---
st.title("🛡️ Sistema de Análisis y Movilidad Forense")

if not files_excel:
    st.info("Cargá el Excel que envía el juzgado (hojas de tráfico y datos técnicos). "
            "Cada número de la hoja de tráfico se dibuja como una línea con su propio color.")
else:
    try:
        datos = cargar_excel_juzgado(tuple(f.getvalue() for f in files_excel), forzar_sur_oeste)
        df_ant, eventos, q = datos["antenas"], datos["eventos"], datos["calidad"]

        with st.expander("🔎 Calidad de los datos", expanded=(q["ambiguos"] > 0 or q["eventos_sin_ubic"] > 0)):
            st.markdown(
                f"- Registros de tráfico leídos: **{q['filas']}** → eventos únicos: **{q['eventos']}** "
                "(los registros con la misma hora y celda se agrupan en un solo evento).\n"
                f"- Eventos ubicados en el mapa: **{q['ubicados']}**."
            )
            if q["sin_fecha"]:
                st.warning(f"{q['sin_fecha']} registros con fecha u hora inválida fueron descartados.")
            if q["eventos_sin_ubic"]:
                st.warning(f"{q['eventos_sin_ubic']} eventos no se pueden ubicar (celdas ausentes en datos técnicos): "
                           + ", ".join(q["sin_ubic"][:50]))
            if q["celdas_2_versiones"]:
                st.markdown(
                    f"- **{q['celdas_2_versiones']} celdas** figuran con más de una ubicación según el «Rango de consulta». "
                    "Para cada evento se usa la ubicación vigente en su fecha (y la dirección que informa el tráfico)."
                )
            if q["ambiguos"]:
                pct = 100 * q["ambiguos"] / max(q["ubicados"], 1)
                st.warning(
                    f"**{q['ambiguos']} eventos ({pct:.0f}%)** caen en un período donde la empresa informa dos ubicaciones "
                    "distintas para la misma celda y no se puede decidir cuál corresponde. Se dibuja la del rango más acotado y "
                    "se marcan en naranja / columna «Ambigua». Conviene aclararlo con la empresa antes de citar esos puntos."
                )

        lineas = [{"nombre": n, "df": d.reset_index(drop=True)} for n, d in eventos.groupby("Linea", sort=True)]

        # Color y visibilidad por línea
        with st.sidebar:
            st.divider()
            st.header("🎨 Líneas")
            for i, l in enumerate(lineas):
                cc, cn = st.columns([1, 3])
                l["color"] = cc.color_picker("c", PALETA[i % len(PALETA)], key=f"color_{i}", label_visibility="collapsed")
                l["visible"] = cn.checkbox(l["nombre"], value=True, key=f"vis_{i}")

        activas = [l for l in lineas if l["visible"]]
        if not activas:
            st.warning("No hay líneas activas con datos para mostrar.")
            st.stop()

        st.subheader("Investigación — Líneas: " + ", ".join(f"`{l['nombre']}`" for l in activas))

        # 1. FILTRO DE TIEMPO (global a todas las líneas)
        min_ts = min(l["df"]["Timestamp"].min() for l in activas)
        max_ts = max(l["df"]["Timestamp"].max() for l in activas)
        ct1, ct2 = st.columns(2)
        with ct1:
            d_i = st.date_input("Desde:", min_ts.date())
            t_i = st.time_input("Hora Inicio", min_ts.time())
            dt_inicio = pd.to_datetime(f"{d_i} {t_i}")
        with ct2:
            d_f = st.date_input("Hasta:", max_ts.date())
            t_f = st.time_input("Hora Fin", max_ts.time())
            dt_fin = pd.to_datetime(f"{d_f} {t_f}")

        for l in activas:
            d = l["df"]
            l["periodo"] = d[(d["Timestamp"] >= dt_inicio) & (d["Timestamp"] <= dt_fin)].reset_index(drop=True)
        activas = [l for l in activas if not l["periodo"].empty]
        if not activas:
            st.warning("No hay registros en el rango seleccionado.")
            st.stop()

        todos = pd.concat([l["periodo"] for l in activas])
        centro = [todos["Lat"].mean(), todos["Long"].mean()]
        bounds = [[todos["Lat"].min(), todos["Long"].min()], [todos["Lat"].max(), todos["Long"].max()]]

        tab_play, tab_manual, tab_datos = st.tabs(["▶️ Reproducción", "🎚️ Evento por evento", "📊 Datos y resumen"])

        # ================= TAB 1: REPRODUCCIÓN (play) =================
        with tab_play:
            ca, cb, cc_ = st.columns(3)
            paso_label = ca.selectbox("Paso del reloj", list(PASOS), index=3)
            ms = cb.slider("Velocidad (ms por paso)", 50, 2000, 300, step=50)
            auto = cc_.checkbox("Iniciar automáticamente", value=False)

            periodo_iso, paso_td = PASOS[paso_label]
            n_pasos = int((todos["Timestamp"].max() - todos["Timestamp"].min()) / paso_td) + 1
            if n_pasos > 3000:
                st.warning(f"Con paso de {paso_label} hay {n_pasos} pasos. Probá un paso mayor para una animación más fluida.")

            features = []
            for l in activas:
                d = l["periodo"]
                times = d["Timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist()
                coords = [[lon, lat] for lat, lon in zip(d["Lat"], d["Long"])]
                icon_style = {"fillColor": l["color"], "fillOpacity": 0.95, "stroke": "true",
                              "color": "white", "weight": 2, "radius": 8}
                if len(d) == 1:
                    features.append({
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": coords[0]},
                        "properties": {"time": times[0], "icon": "circle", "iconstyle": icon_style,
                                       "popup": f"<b>{l['nombre']}</b><br>Celda {d.loc[0, 'Celda']}"},
                    })
                else:
                    features.append({
                        "type": "Feature",
                        "geometry": {"type": "LineString", "coordinates": coords},
                        "properties": {"times": times, "icon": "circle", "iconstyle": icon_style,
                                       "style": {"color": l["color"], "weight": 4, "opacity": 0.8},
                                       "popup": f"<b>{l['nombre']}</b>"},
                    })

            m = crear_mapa(centro, tipo_mapa)
            capas_comunes(m, df_ant, ver_todas, ver_antenas_periodo, ver_ambiguos, activas)
            TimestampedGeoJson(
                {"type": "FeatureCollection", "features": features},
                period=periodo_iso, add_last_point=True, auto_play=auto, loop=False,
                loop_button=True, max_speed=10, transition_time=ms,
                date_options="YYYY-MM-DD HH:mm:ss", time_slider_drag_update=True,
            ).add_to(m)
            leyenda(m, activas)
            m.fit_bounds(bounds)

            html_mapa = m.get_root().render()
            components.html(html_mapa, height=650)
            st.download_button("⬇️ Descargar mapa animado (HTML)", html_mapa.encode("utf-8"),
                               "mapa_animado.html", "text/html")
            st.caption("Los sectores de cobertura se muestran en la pestaña «Evento por evento». "
                       "Las horas del reloj coinciden con las del Excel.")

        # ================= TAB 2: EVENTO POR EVENTO =================
        with tab_manual:
            timeline = todos["Timestamp"].drop_duplicates().sort_values().reset_index(drop=True)
            if len(timeline) > 1:
                idx = st.slider("Línea de tiempo (eventos):", 0, len(timeline) - 1, step=1, key="slider_eventos")
            else:
                idx = 0
            ts = timeline.iloc[idx]

            st.markdown(
                f"<div class='metric-container'><div class='metric-title'>📅 Evento {idx + 1} de {len(timeline)} — "
                f"{ts.strftime('%d/%m/%Y %H:%M:%S')}</div></div>",
                unsafe_allow_html=True,
            )

            actuales = []
            for l in activas:
                hasta = l["periodo"][l["periodo"]["Timestamp"] <= ts]
                if not hasta.empty:
                    actuales.append((l, hasta, hasta.iloc[-1]))

            centro_act = [np.mean([r["Lat"] for _, _, r in actuales]), np.mean([r["Long"] for _, _, r in actuales])]
            m2 = crear_mapa(centro_act, tipo_mapa)
            capas_comunes(m2, df_ant, ver_todas, ver_antenas_periodo, ver_ambiguos, activas)

            filas = []
            for l, hasta, reg in actuales:
                if ver_rastro and len(hasta) > 1:
                    folium.PolyLine(hasta[["Lat", "Long"]].values.tolist(), color=l["color"], weight=3, opacity=0.8).add_to(m2)
                draw_sector(m2, reg["Lat"], reg["Long"], reg.get("Azimuth", 0), reg.get("A. Horiz", 60),
                            reg.get("Rad Cob (KM)", 1.0), color=l["color"])
                amb = " ⚠ ubicación ambigua" if reg["Ambigua"] else ""
                folium.CircleMarker(
                    [reg["Lat"], reg["Long"]], radius=9, color="white", weight=2, fill=True,
                    fill_color=l["color"], fill_opacity=1,
                    popup=(f"<b>{l['nombre']}</b><br>Celda: {reg['Celda']}<br>"
                           f"Azimuth: {reg.get('Azimuth')}°<br>{reg.get('Dir_antena', '')}{amb}"),
                ).add_to(m2)
                filas.append({
                    "Línea": l["nombre"],
                    "Último evento": reg["Timestamp"].strftime("%d/%m/%Y %H:%M:%S"),
                    "Celda": str(reg["Celda"]),
                    "Dirección": reg.get("Dir_antena", ""),
                    "Coordenadas": f"{reg['Lat']:.5f}, {reg['Long']:.5f}",
                    "Azimuth": reg.get("Azimuth", "N/A"),
                    "Ancho": reg.get("A. Horiz", "N/A"),
                    "Radio (km)": reg.get("Rad Cob (KM)", "N/A"),
                    "Ubicación": "⚠ Ambigua" if reg["Ambigua"] else "Única",
                })
            leyenda(m2, activas)
            st_folium(m2, height=520, key="mapa_forense", returned_objects=[], use_container_width=True)
            st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)

        # ================= TAB 3: DATOS =================
        with tab_datos:
            todos_l = todos.sort_values(["Linea", "Timestamp"])
            st.markdown("**Celdas utilizadas por línea** (cantidad de eventos, primer y último uso)")
            resumen = (
                todos_l.groupby(["Linea", "Celda"])
                .agg(Eventos=("Timestamp", "size"), Primero=("Timestamp", "min"), Ultimo=("Timestamp", "max"),
                     Ambiguos=("Ambigua", "sum"))
                .reset_index().sort_values(["Linea", "Eventos"], ascending=[True, False])
            )
            st.dataframe(resumen, use_container_width=True, hide_index=True)
            st.markdown("**Eventos del período**")
            st.dataframe(todos_l, use_container_width=True, hide_index=True)
            st.download_button("⬇️ Descargar eventos (CSV)",
                               todos_l.to_csv(index=False, sep=";").encode("utf-8-sig"),
                               "eventos_periodo.csv", "text/csv")

    except Exception as e:
        st.error(f"Error procesando los datos: {e}")

st.markdown(
    "<p style='text-align: center; color: #9ca3af; font-size: 11px; margin-top: 15px;'>"
    "Software Forense de Movilidad — Oficial Maidana Jacob</p>",
    unsafe_allow_html=True,
)