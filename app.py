from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


st.set_page_config(
    page_title="GUIDOR AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


COLORS = {
    "forest": "#071C18",
    "green": "#123D31",
    "emerald": "#20C58A",
    "turquoise": "#45D7C3",
    "white": "#F4FBF8",
    "amber": "#F2B84B",
    "red": "#E86A73",
}

st.markdown(
    f"""
    <style>
    .stApp {{ background: linear-gradient(135deg, #061A15 0%, #0B2A21 60%, #103B2F 100%);
              color: {COLORS["white"]}; }}
    [data-testid="stAppViewContainer"], [data-testid="stMarkdownContainer"],
    [data-testid="stWidgetLabel"], [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] span {{
        color: #E8F5F0 !important;
    }}
    header[data-testid="stHeader"], [data-testid="stAppToolbar"] {{
        background: transparent !important;
    }}
    [data-testid="stMetricDelta"] {{
        color: #123D31 !important;
    }}
    [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3, [data-testid="stCaptionContainer"] {{
        color: #E8F5F0;
    }}
    [data-testid="stSidebar"] {{ background: rgba(5, 29, 23, 0.96);
                                  border-right: 1px solid rgba(69,215,195,.18); }}
    [data-testid="stMetric"] {{ background: rgba(255,255,255,.055);
                                border: 1px solid rgba(69,215,195,.16);
                                border-radius: 16px; padding: 16px;
                                box-shadow: 0 12px 32px rgba(0,0,0,.12); }}
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {{ color: #F4FBF8 !important; }}
    .hero {{ padding: 22px 24px; border-radius: 18px;
             background: linear-gradient(120deg, rgba(32,197,138,.18), rgba(69,215,195,.05));
             border: 1px solid rgba(69,215,195,.22); margin-bottom: 14px; }}
    .hero h1 {{ margin: 0; color: #F4FBF8; font-size: 2.25rem; }}
    .hero p {{ margin: 6px 0 0; color: #A9D5C9; letter-spacing: .02em; }}
    .notice {{ background: rgba(242,184,75,.10); border-left: 4px solid #F2B84B;
               padding: 12px 16px; border-radius: 8px; color: #DFEEE8; }}
    .info {{ background: rgba(69,215,195,.08); border: 1px solid rgba(69,215,195,.16);
             padding: 12px 16px; border-radius: 10px; }}
    div[data-testid="stDataFrame"] {{ border-radius: 12px; }}
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {{
        color: #10251F !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def demo_environment_data():
    rng = np.random.default_rng(42)
    days = pd.date_range(end=pd.Timestamp.today().normalize(), periods=24, freq="MS")
    trend = np.arange(24)
    return pd.DataFrame(
        {
            "date": days,
            "vegetation_index": np.clip(0.74 - trend * 0.006 + rng.normal(0, 0.018, 24), 0, 1),
            "forest_cover_pct": np.clip(68 - trend * 0.34 + rng.normal(0, 0.7, 24), 0, 100),
            "water_quality_index": np.clip(76 - trend * 0.16 + rng.normal(0, 2.0, 24), 0, 100),
            "biodiversity_pressure": np.clip(38 + trend * 0.48 + rng.normal(0, 2.5, 24), 0, 100),
            "erosion_risk": np.clip(31 + trend * 0.42 + rng.normal(0, 2.2, 24), 0, 100),
            "region": "Demonstration Basin",
        }
    )


@st.cache_data
def demo_water_data():
    rng = np.random.default_rng(17)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=30, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "turbidity_ntu": np.clip(3.2 + rng.normal(0, 0.55, 30) + np.linspace(0, 1.1, 30), 0, None),
            "conductivity_us_cm": np.clip(410 + rng.normal(0, 18, 30) + np.linspace(0, 35, 30), 0, None),
            "ph": np.clip(7.2 + rng.normal(0, 0.18, 30), 5.5, 9.5),
            "dissolved_oxygen_mgl": np.clip(7.4 - np.linspace(0, 0.9, 30) + rng.normal(0, 0.25, 30), 0, None),
        }
    )


def section_header(title, subtitle):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def plot_template(fig, height=370):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E8F5F0"),
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    font=dict(color="#E8F5F0")),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.12)", tickfont=dict(color="#C7DED5"),
                     title_font=dict(color="#C7DED5"))
    fig.update_yaxes(gridcolor="rgba(255,255,255,.12)", tickfont=dict(color="#C7DED5"),
                     title_font=dict(color="#C7DED5"))
    fig.update_annotations(font_color="#E8F5F0")
    if fig.layout.title:
        fig.update_layout(title_font=dict(color="#E8F5F0"))
    return fig


def load_uploaded_csv(label, demo_df):
    uploaded = st.file_uploader(label, type=["csv"], help="CSV is processed locally in this session.")
    if uploaded is not None:
        try:
            return pd.read_csv(uploaded), "Uploaded CSV"
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")
            st.info("Showing demonstration data instead.")
    return demo_df.copy(), "Sample demonstration data"


with st.sidebar:
    st.markdown("## 🌿 GUIDOR **AI**")
    st.caption("Environmental Intelligence")
    region = st.text_input("Geographical region", "Demonstration Basin")
    st.divider()
    page = st.radio(
        "Navigation",
        [
            "Main Dashboard",
            "EarthScan",
            "BioWatch",
            "Water Intelligence",
            "FutureEarth",
            "ThreatLink",
            "EcoAction",
            "About",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Prototype status")
    st.markdown("**SIMULATION MODE**")
    st.caption("No verified satellite or field claims")


if page == "Main Dashboard":
    section_header("GUIDOR AI", "Intelligence That Guides Earth's Future")
    st.markdown('<div class="notice">Demonstration interface: figures below are illustrative and do not represent real-world observations.</div>', unsafe_allow_html=True)
    st.write("")

    env = demo_environment_data()
    latest = env.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Forest Cover", f"{latest.forest_cover_pct:.1f}%", "-0.34 pts/mo", delta_color="inverse")
    c2.metric("Vegetation Index", f"{latest.vegetation_index:.2f}", "-0.006/mo", delta_color="inverse")
    c3.metric("Water Indicator", f"{latest.water_quality_index:.0f}/100", "-0.16/mo", delta_color="inverse")
    c4.metric("Biodiversity Pressure", f"{latest.biodiversity_pressure:.0f}/100", "+0.48/mo")

    left, right = st.columns([1.55, 1])
    with left:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(x=env["date"], y=env["forest_cover_pct"], name="Forest cover (%)",
                       line=dict(color=COLORS["emerald"], width=3)),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(x=env["date"], y=env["vegetation_index"], name="Vegetation index",
                       line=dict(color=COLORS["turquoise"], width=3)),
            secondary_y=True,
        )
        fig.update_layout(title="Land & Vegetation Trend")
        fig.update_yaxes(title_text="Forest cover (%)", secondary_y=False, range=[0, 100])
        fig.update_yaxes(title_text="Vegetation index", secondary_y=True, range=[0, 1])
        st.plotly_chart(plot_template(fig), use_container_width=True)
    with right:
        fig = go.Figure(go.Scatterpolar(
            r=[latest.forest_cover_pct, 100-latest.erosion_risk, latest.water_quality_index,
               100-latest.biodiversity_pressure, latest.vegetation_index*100],
            theta=["Forest cover", "Soil stability", "Water indicator", "Biodiversity balance", "Vegetation health"],
            fill="toself",
            name="Demo status",
            line=dict(color=COLORS["turquoise"]),
            fillcolor="rgba(69,215,195,.18)",
        ))
        fig.update_layout(polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(255,255,255,.12)"),
            bgcolor="rgba(0,0,0,0)",
        ))
        st.plotly_chart(plot_template(fig, 370), use_container_width=True)

    st.subheader(f"Regional overview · {region}")
    st.markdown(
        '<div class="info">This view combines several illustrative indicators to support an intuitive overview. '
        "It is not a scientific assessment and should not replace field surveys or verified datasets.</div>",
        unsafe_allow_html=True,
    )


elif page == "EarthScan":
    section_header("EARTHSCAN", "Land-cover change and vegetation health")
    env, source = load_uploaded_csv("Upload environmental observations (CSV)", demo_environment_data())
    st.caption(f"Data source: **{source}**")

    numeric_cols = env.select_dtypes(include="number").columns.tolist()
    if "date" in env.columns:
        try:
            env["date"] = pd.to_datetime(env["date"], errors="coerce")
        except Exception:
            pass
    col1, col2 = st.columns(2)
    with col1:
        candidates = [c for c in numeric_cols if "cover" in c.lower() or "veget" in c.lower()]
        y = st.selectbox("Primary indicator", candidates or numeric_cols or ["No numeric columns"])
    with col2:
        color = st.selectbox("Compare indicator", [c for c in numeric_cols if c != y] or ["None"])

    if y in env.columns:
        if "date" in env.columns:
            fig = px.line(env, x="date", y=y, title=f"{y.replace('_', ' ').title()} over time",
                          markers=True, color_discrete_sequence=[COLORS["emerald"]])
        else:
            fig = px.line(env.reset_index(), x="index", y=y, title=f"{y.replace('_', ' ').title()}",
                          color_discrete_sequence=[COLORS["emerald"]])
        st.plotly_chart(plot_template(fig), use_container_width=True)

    if color in env.columns and y in env.columns:
        fig = px.scatter(env, x=y, y=color,
                         title=f"{y.replace('_', ' ').title()} vs {color.replace('_', ' ').title()}",
                         color_discrete_sequence=[COLORS["turquoise"]])
        st.plotly_chart(plot_template(fig), use_container_width=True)

    st.subheader("Indicator guide")
    st.markdown("""
    - **Vegetation index:** Illustrates relative vegetation greenness or vigour. It is not proof of ecosystem health.
    - **Forest-cover percentage:** A summary measure of tree-cover extent; interpretation requires consistent definitions and resolution.
    - **Land-cover change:** Must be based on comparable imagery or ground observations over a consistent area and period.
    """)
    st.dataframe(env, use_container_width=True)


elif page == "BioWatch":
    section_header("BIOWATCH", "Habitat conditions and biodiversity pressure")
    env = demo_environment_data()
    left, right = st.columns([1.35, 1])
    with left:
        fig = px.area(env, x="date", y="biodiversity_pressure",
                      title="Illustrative Biodiversity Pressure Trend",
                      color_discrete_sequence=[COLORS["emerald"]])
        st.plotly_chart(plot_template(fig), use_container_width=True)
    with right:
        pressures = {
            "Habitat fragmentation": 64,
            "Land-use pressure": 58,
            "Climate stress": 52,
            "Data confidence": 31,
        }
        fig = px.bar(x=list(pressures.values()), y=list(pressures.keys()), orientation="h",
                     title="Pressure Priorities (Illustrative)",
                     color=list(pressures.values()),
                     color_continuous_scale=["#45D7C3", "#20C58A", "#F2B84B"])
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(plot_template(fig, 370), use_container_width=True)

    latest = env.iloc[-1].biodiversity_pressure
    level = "Elevated" if latest >= 55 else "Moderate" if latest >= 40 else "Lower"
    st.metric("Illustrative pressure level", level)
    st.markdown(
        '<div class="notice">This module may identify areas for further ecological investigation. '
        "It does not detect species extinction, poaching, or biodiversity loss without verified evidence.</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Investigation priorities")
    st.dataframe(pd.DataFrame({
        "Area": ["North Corridor", "Central Basin", "River Margin", "Southern Edge"],
        "Priority": ["High", "Medium", "Medium", "Low"],
        "Recommended next step": [
            "Compare habitat fragmentation with recent land-cover maps",
            "Conduct repeat field transects",
            "Verify riparian condition using standardized surveys",
            "Maintain baseline monitoring",
        ],
    }), use_container_width=True, hide_index=True)


elif page == "Water Intelligence":
    section_header("WATER INTELLIGENCE", "Observation trends and investigation flags")
    water, source = load_uploaded_csv("Upload water observations (CSV)", demo_water_data())
    st.caption(f"Data source: **{source}**")

    if "date" in water.columns:
        water["date"] = pd.to_datetime(water["date"], errors="coerce")
    numeric_cols = water.select_dtypes(include="number").columns.tolist()
    indicator = st.selectbox("Indicator", numeric_cols or ["No numeric columns"])

    if indicator in water.columns:
        fig = px.line(water, x="date" if "date" in water.columns else water.index,
                      y=indicator, markers=True, title=f"{indicator.replace('_', ' ').title()} trend",
                      color_discrete_sequence=[COLORS["turquoise"]])
        st.plotly_chart(plot_template(fig), use_container_width=True)

        series = water[indicator].dropna()
        if len(series) >= 3:
            mean = series.mean()
            std = series.std() or 1
            z = ((series.iloc[-1] - mean) / std)
            unusual = abs(z) >= 1.5
            a, b = st.columns(2)
            a.metric("Latest observation", f"{series.iloc[-1]:.2f}")
            b.metric("Illustrative change flag", "Review" if unusual else "Baseline")

    st.markdown(
        '<div class="notice"><b>Water safety requires laboratory testing.</b> These indicators may support screening '
        "and investigation but cannot determine whether water is safe for drinking or other uses.</div>",
        unsafe_allow_html=True,
    )
    st.dataframe(water, use_container_width=True)


elif page == "FutureEarth":
    section_header("FUTUREEARTH", "Explore illustrative environmental scenarios")
    st.caption("All predictions are simulations based on user-selected assumptions, not forecasts from verified Earth observations.")

    c1, c2, c3 = st.columns(3)
    rainfall = c1.slider("Rainfall stress", 0, 100, 45, help="Higher values indicate more drought or extreme-rainfall stress.")
    land_pressure = c2.slider("Land-use pressure", 0, 100, 55, help="Higher values indicate greater pressure from land conversion.")
    fragmentation = c3.slider("Habitat fragmentation", 0, 100, 40, help="Higher values indicate more fragmented habitat.")

    base_score = 0.42 * land_pressure + 0.34 * fragmentation + 0.24 * rainfall
    years = [5, 10, 20]
    scores = []
    for horizon in years:
        multiplier = {5: 0.55, 10: 0.78, 20: 1.0}[horizon]
        scores.append(min(100, base_score * (0.65 + 0.35 * multiplier)))

    m1, m2, m3 = st.columns(3)
    for col, horizon, score in zip((m1, m2, m3), years, scores):
        col.metric(f"Illustrative risk · {horizon} years", f"{score:.0f}/100")

    fig = go.Figure()
    fig.add_trace(go.Bar(x=[f"{y} years" for y in years], y=scores,
                         marker_color=[COLORS["turquoise"], COLORS["emerald"], COLORS["amber"]],
                         name="Simulated risk"))
    fig.update_yaxes(range=[0, 100], title="Illustrative risk score")
    st.plotly_chart(plot_template(fig), use_container_width=True)

    avg = np.mean(scores)
    scenario = "High pressure" if avg >= 65 else "Moderate pressure" if avg >= 40 else "Lower pressure"
    st.subheader(f"Scenario interpretation: {scenario}")
    st.write(
        "The simulation suggests a possible need for closer monitoring of linked land, habitat and climate pressures. "
        "It should be followed with verified local data and expert assessment."
    )


elif page == "ThreatLink":
    section_header("THREATLINK", "Explore possible relationships between environmental pressures")
    st.markdown('<div class="notice">Links are hypotheses for investigation, not proven causation.</div>', unsafe_allow_html=True)
    st.write("")

    threats = ["Deforestation", "Soil erosion", "Water pollution", "Biodiversity loss", "Climate stress"]
    hypothesized_links = [
        ("Deforestation", "Soil erosion", 0.82),
        ("Deforestation", "Climate stress", 0.68),
        ("Soil erosion", "Water pollution", 0.75),
        ("Land-use pressure", "Deforestation", 0.79),
        ("Climate stress", "Biodiversity loss", 0.71),
        ("Water pollution", "Biodiversity loss", 0.77),
    ]

    fig = go.Figure()
    positions = {
        "Deforestation": (0, 1),
        "Soil erosion": (1, 0),
        "Water pollution": (2, 1),
        "Biodiversity loss": (3, 0),
        "Climate stress": (1.5, 2),
        "Land-use pressure": (-1, 1.5),
    }
    for source, target, weight in hypothesized_links:
        xs = [positions[source][0], positions[target][0]]
        ys = [positions[source][1], positions[target][1]]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", line=dict(color=f"rgba(69,215,195,{weight:.2f})", width=weight*5),
            hovertext=f"{source} → {target}: illustrative association strength {weight:.2f}",
            hoverinfo="text", showlegend=False,
        ))
    for name, (x, y) in positions.items():
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text", text=[name], textposition="top center",
            marker=dict(size=24, color=COLORS["emerald"], line=dict(color=COLORS["turquoise"], width=2)),
            showlegend=False,
        ))
    fig.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False), title="Illustrative Threat Relationship Map")
    st.plotly_chart(plot_template(fig, 500), use_container_width=True)

    st.subheader("Possible relationship profiles")
    st.dataframe(pd.DataFrame([
        {"Pressure pair": "Deforestation ↔ Soil erosion", "Relationship status": "Possible / context-dependent", "Next evidence needed": "Comparable cover and erosion measurements"},
        {"Pressure pair": "Water pollution ↔ Biodiversity loss", "Relationship status": "Possible / context-dependent", "Next evidence needed": "Water chemistry and ecological surveys"},
        {"Pressure pair": "Climate stress ↔ Biodiversity loss", "Relationship status": "Possible / context-dependent", "Next evidence needed": "Long-term climate and species/habitat observations"},
    ]), use_container_width=True, hide_index=True)


elif page == "EcoAction":
    section_header("ECOACTION", "Structured environmental investigation report")

    area = st.text_input("Area or project name", region)
    focus = st.multiselect(
        "Priority themes",
        ["Forest cover", "Habitat fragmentation", "Water observations", "Soil erosion", "Climate stress"],
        default=["Forest cover", "Water observations", "Habitat fragmentation"],
    )
    urgency = st.select_slider("Recommended monitoring urgency", options=["Routine", "Elevated", "Urgent"], value="Elevated")
    evidence = st.text_area(
        "Field notes or known evidence",
        "Example: Repeat observations indicate declining vegetation cover. Local verification is required.",
        height=110,
    )

    priority_map = {
        "Forest cover": "1 — Verify land-cover change with consistent, recent data",
        "Habitat fragmentation": "2 — Conduct habitat connectivity and field assessments",
        "Water observations": "3 — Obtain accredited laboratory testing and establish sampling quality controls",
        "Soil erosion": "4 — Inspect vulnerable areas and compare erosion indicators",
        "Climate stress": "5 — Integrate verified local climate and exposure data",
    }
    selected = [priority_map[item] for item in focus]

    report = f"""GUIDOR AI — Environmental Investigation Report
Generated: {date.today().isoformat()}
Status: Illustrative demonstration report

Area/Project: {area}
Monitoring urgency: {urgency}
Priority themes: {", ".join(focus)}

Field notes / known evidence:
{evidence}

Prioritized investigation actions:
{chr(10).join("- " + item for item in selected)}

Data and scientific limitations:
- This report was generated from demonstration inputs and/or user-provided data.
- It does not represent verified satellite analysis or field evidence.
- It does not establish species extinction, poaching, proven causation, or water safety.
- Water use decisions require accredited laboratory testing and applicable local guidelines.
- Verify findings through trained environmental professionals and representative field measurements.
"""

    st.subheader("Report preview")
    st.code(report, language="text")
    report_bytes = report.encode("utf-8")
    st.download_button(
        "Download investigation report",
        data=report_bytes,
        file_name=f"guidor_ai_report_{date.today().isoformat()}.txt",
        mime="text/plain",
        use_container_width=True,
    )


else:
    section_header("ABOUT GUIDOR AI", "Intelligence That Guides Earth's Future")
    st.markdown("""
    **GUIDOR AI** is an advanced environmental intelligence platform concept for responsible institutions,
    researchers and communities seeking to understand interconnected ecological pressures.

    The interface brings land, habitat, water, scenario and investigation workflows into one demonstration environment.
    It is designed for an international AI Ideathon presentation and should be understood as a decision-support prototype,
    not an authoritative monitoring system.

    ### Scientific boundaries
    - Demonstration data is not real satellite or field evidence.
    - The app does not claim to detect species extinction or poaching without verified evidence.
    - Water safety cannot be determined without laboratory testing.
    - Scenario outputs are illustrative assumptions.
    - Threat links are possible relationships requiring further evidence, not proven causation.

    ### Technology
    Python · Streamlit · Pandas · NumPy · Plotly
    """)
