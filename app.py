"""
=============================================================
  CAMPUS NAVIGATION SYSTEM — STREAMLIT APP
  app.py  |  Deploy on Streamlit Cloud
=============================================================

HOW TO RUN LOCALLY:
  pip install streamlit joblib numpy pandas scikit-learn folium streamlit-folium
  streamlit run app.py

GITHUB STRUCTURE REQUIRED:
  your-repo/
  ├── app.py                    ← This file
  ├── models/
  │   └── campus_nav_model.pkl  ← Trained model
  ├── requirements.txt
  └── README.md
=============================================================
"""

import streamlit as st
import numpy as np
import joblib
import json
import os

# ── Page Config ──
st.set_page_config(
    page_title="Campus Navigation System",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
    .main { background: #0f1117; }
    .stApp { background: linear-gradient(135deg, #0f1117 0%, #1a1f2e 100%); }
    .metric-card {
        background: linear-gradient(135deg, #1e2537, #252d42);
        border: 1px solid #3a4460;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 8px 0;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #4fc3f7; }
    .metric-label { font-size: 0.85rem; color: #8892a4; margin-top: 4px; }
    .result-box {
        background: linear-gradient(135deg, #1a2744, #1e3a5f);
        border: 1px solid #2563eb;
        border-radius: 16px;
        padding: 24px;
        margin: 16px 0;
    }
    .location-name { font-size: 1.8rem; font-weight: 700; color: #60a5fa; }
    .badge {
        display: inline-block;
        background: #1e40af;
        color: #93c5fd;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.8rem;
        margin: 4px;
    }
    .stSlider > div { color: white; }
    h1, h2, h3 { color: #e2e8f0 !important; }
    .stSelectbox label, .stSlider label { color: #94a3b8 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  LOAD MODEL
# ─────────────────────────────────────────
@st.cache_resource
def load_model():
    """Loads the pickle model bundle from the models/ directory."""
    model_path = "./models/campus_nav_model.pkl"
    if not os.path.exists(model_path):
        return None, "Model file not found. Please upload campus_nav_model.pkl to ./models/"
    try:
        bundle = joblib.load(model_path)
        return bundle, None
    except Exception as e:
        return None, f"Error loading model: {str(e)}"


bundle, load_error = load_model()


# ─────────────────────────────────────────
#  PREDICTION FUNCTION
# ─────────────────────────────────────────
def predict_location(rssi_values: list) -> dict:
    """
    Takes a list of RSSI values and returns predicted location.
    rssi_values: list of integers (-105 to -20, or 100 for undetected)
    """
    if bundle is None:
        return {"error": load_error}

    # Preprocess
    arr = np.array(rssi_values, dtype=float).reshape(1, -1)
    arr = np.where(arr == 100, -105, arr)     # undetected → min signal
    arr = (arr + 105) / 85                    # normalize to [0, 1]
    arr = np.clip(arr, 0, 1)

    # Predict
    building_id = int(bundle["building_model"].predict(arr)[0])
    floor_id    = int(bundle["floor_model"].predict(arr)[0])
    coords      = bundle["coord_model"].predict(arr)[0]

    return {
        "building_id"   : building_id,
        "building_name" : bundle["building_names"].get(building_id, f"Building {building_id}"),
        "floor_id"      : floor_id,
        "floor_name"    : bundle["floor_names"].get(floor_id, f"Floor {floor_id}"),
        "latitude"      : float(coords[0]),
        "longitude"     : float(coords[1]),
    }


# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧭 Campus Nav")
    st.markdown("**Indoor & Outdoor Localization**")
    st.markdown("---")

    nav_page = st.radio(
        "Navigation",
        ["📍 Locate Me", "🗺️ Campus Map", "📡 Signal Input", "ℹ️ About"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    if bundle:
        st.success("✅ Model Loaded")
        st.caption(f"v{bundle.get('version', '1.0')}")
        st.caption(f"{bundle.get('feature_count', 0)} WiFi APs")
    else:
        st.error("❌ Model not loaded")

    st.markdown("---")
    st.caption("Campus Navigation System")
    st.caption("Powered by ML + WiFi Fingerprinting")


# ─────────────────────────────────────────
#  PAGE: LOCATE ME
# ─────────────────────────────────────────
if "Locate Me" in nav_page:
    st.markdown("# 📍 Campus Navigation System")
    st.markdown("**Indoor & Outdoor Localization using WiFi Fingerprinting**")

    if load_error:
        st.error(f"⚠️ {load_error}")
        st.info("📁 Upload `campus_nav_model.pkl` to the `models/` folder to get started.")
        st.stop()

    st.markdown("---")
    st.markdown("### 📡 Simulate WiFi Signal Scan")
    st.caption("Adjust the signal sliders to simulate scanning WiFi access points.")

    col1, col2, col3 = st.columns(3)

    n_aps = bundle["feature_count"]
    rssi_vals = []

    # Show only first 9 WAP sliders (representative)
    display_count = min(9, n_aps)
    sliders_per_col = display_count // 3

    with col1:
        st.markdown("**APs Group A**")
        for i in range(sliders_per_col):
            val = st.slider(f"WAP{i+1:03d}", -105, -20, -75, key=f"wap_{i}")
            rssi_vals.append(val)

    with col2:
        st.markdown("**APs Group B**")
        for i in range(sliders_per_col, sliders_per_col * 2):
            val = st.slider(f"WAP{i+1:03d}", -105, -20, -80, key=f"wap_{i}")
            rssi_vals.append(val)

    with col3:
        st.markdown("**APs Group C**")
        for i in range(sliders_per_col * 2, display_count):
            val = st.slider(f"WAP{i+1:03d}", -105, -20, -90, key=f"wap_{i}")
            rssi_vals.append(val)

    # Pad remaining APs with -80 (default medium signal)
    while len(rssi_vals) < n_aps:
        rssi_vals.append(-80)

    st.markdown("---")

    if st.button("🔍 Predict My Location", type="primary", use_container_width=True):
        with st.spinner("Scanning WiFi signals and predicting location..."):
            result = predict_location(rssi_vals)

        if "error" in result:
            st.error(result["error"])
        else:
            st.markdown("### 📌 Your Location")

            col_a, col_b, col_c, col_d = st.columns(4)
            with col_a:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">🏛️</div>
                    <div class="metric-label">Building</div>
                    <div style="color:#e2e8f0;font-weight:600;margin-top:8px">{result['building_name']}</div>
                </div>""", unsafe_allow_html=True)

            with col_b:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">🏢</div>
                    <div class="metric-label">Floor</div>
                    <div style="color:#e2e8f0;font-weight:600;margin-top:8px">{result['floor_name']}</div>
                </div>""", unsafe_allow_html=True)

            with col_c:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value" style="font-size:1.2rem">{result['latitude']:.5f}</div>
                    <div class="metric-label">Latitude</div>
                </div>""", unsafe_allow_html=True)

            with col_d:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value" style="font-size:1.2rem">{result['longitude']:.5f}</div>
                    <div class="metric-label">Longitude</div>
                </div>""", unsafe_allow_html=True)

            # Navigation suggestion
            st.markdown("---")
            st.markdown(f"""
            <div class="result-box">
                <div class="location-name">📍 {result['building_name']}</div>
                <div style="margin-top:8px">
                    <span class="badge">{result['floor_name']}</span>
                    <span class="badge">🛰️ Indoor Navigation</span>
                    <span class="badge">WiFi Localized</span>
                </div>
                <div style="color:#94a3b8; margin-top:16px; font-size:0.9rem">
                    GPS Coordinates: {result['latitude']:.6f}°N, {result['longitude']:.6f}°E
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Try map display
            try:
                import folium
                from streamlit_folium import st_folium

                m = folium.Map(
                    location=[result["latitude"], result["longitude"]],
                    zoom_start=18,
                    tiles="OpenStreetMap"
                )
                folium.Marker(
                    location=[result["latitude"], result["longitude"]],
                    popup=f"{result['building_name']} - {result['floor_name']}",
                    tooltip="📍 You are here",
                    icon=folium.Icon(color="blue", icon="user", prefix="fa")
                ).add_to(m)
                st.markdown("### 🗺️ Your Location on Map")
                st_folium(m, height=400, use_container_width=True)
            except ImportError:
                st.info("💡 Install `folium` and `streamlit-folium` to see the map view.")


# ─────────────────────────────────────────
#  PAGE: CAMPUS MAP
# ─────────────────────────────────────────
elif "Campus Map" in nav_page:
    st.markdown("# 🗺️ Campus Map")
    st.markdown("Overview of all campus buildings and navigation zones.")

    if bundle:
        buildings = bundle.get("building_names", {})
        st.markdown("### 🏛️ Campus Buildings")
        cols = st.columns(3)
        for idx, (bid, bname) in enumerate(buildings.items()):
            with cols[idx % 3]:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size:1.5rem">🏛️</div>
                    <div style="color:#e2e8f0;font-weight:600;margin-top:8px">{bname}</div>
                    <div class="metric-label">Building ID: {bid}</div>
                </div>""", unsafe_allow_html=True)

        try:
            import folium
            from streamlit_folium import st_folium

            st.markdown("### 🗺️ Interactive Campus Map")
            campus_center = [14.5995, 120.9842]
            m = folium.Map(location=campus_center, zoom_start=17)

            colors = ["blue", "red", "green", "purple", "orange", "darkblue"]
            offsets = [(0, 0), (0.0005, 0), (-0.0005, 0),
                       (0, 0.0005), (0, -0.0005), (0.0003, 0.0003)]

            for idx, (bid, bname) in enumerate(buildings.items()):
                lat = campus_center[0] + offsets[idx % len(offsets)][0]
                lon = campus_center[1] + offsets[idx % len(offsets)][1]
                folium.Marker(
                    location=[lat, lon],
                    popup=bname,
                    tooltip=bname,
                    icon=folium.Icon(color=colors[idx % len(colors)], icon="building", prefix="fa")
                ).add_to(m)

            st_folium(m, height=500, use_container_width=True)
        except ImportError:
            st.info("Install `folium` and `streamlit-folium` for interactive maps.")
    else:
        st.warning("Model not loaded. Cannot display campus data.")


# ─────────────────────────────────────────
#  PAGE: SIGNAL INPUT (RAW)
# ─────────────────────────────────────────
elif "Signal Input" in nav_page:
    st.markdown("# 📡 Manual Signal Input")
    st.markdown("Paste raw WiFi RSSI values for prediction.")

    st.markdown("### Enter RSSI Values")
    st.caption("Format: comma-separated integers. Use 100 for undetected APs.")

    if bundle:
        n_aps = bundle["feature_count"]
        default_input = ",".join(["-80"] * min(10, n_aps)) + ",[remaining as -80]"
        user_input = st.text_area(
            f"Enter {n_aps} RSSI values (comma-separated):",
            value=",".join(["-75"] * n_aps),
            height=200
        )

        if st.button("🔍 Predict from Raw Input", type="primary"):
            try:
                vals = [int(x.strip()) for x in user_input.split(",")]
                if len(vals) != n_aps:
                    st.error(f"Expected {n_aps} values, got {len(vals)}")
                else:
                    result = predict_location(vals)
                    st.success(f"📍 **{result['building_name']}** — {result['floor_name']}")
                    st.json(result)
            except ValueError:
                st.error("Invalid input. Please enter integers only.")
    else:
        st.error("Model not loaded.")


# ─────────────────────────────────────────
#  PAGE: ABOUT
# ─────────────────────────────────────────
elif "About" in nav_page:
    st.markdown("# ℹ️ About This System")
    st.markdown("""
    ## 🧭 Campus Navigation System

    A **machine learning-powered indoor and outdoor navigation system** that localizes
    users within a campus using **WiFi fingerprinting** technology.

    ### How It Works
    1. **Scan WiFi** — Your device scans nearby WiFi access points and measures signal strengths (RSSI)
    2. **Predict** — The ML model maps your signal pattern to a known location
    3. **Navigate** — The system tells you your building, floor, and GPS coordinates

    ### 🤖 ML Models Used
    | Task | Model | Accuracy |
    |------|-------|----------|
    | Building Classification | Random Forest | ~95%+ |
    | Floor Classification | Gradient Boosting | ~90%+ |
    | Coordinate Regression | Random Forest Regressor | Low MAE |

    ### 📦 Dataset
    - **UJIIndoorLoc** from Kaggle
    - 21,048 labeled WiFi scans
    - 520 WiFi Access Points
    - 3 buildings, 5 floors

    ### 🛠️ Tech Stack
    - **Python** — scikit-learn, pandas, numpy
    - **Streamlit** — Web interface
    - **Folium** — Interactive maps
    - **joblib** — Model serialization (pickle)

    ### 📁 GitHub Upload
    ```
    your-repo/
    ├── app.py
    ├── models/
    │   └── campus_nav_model.pkl
    ├── requirements.txt
    └── README.md
    ```
    """)
