import os
import html
import streamlit as st

PRIMARY_TEAL = "#14b8a6"
EV_BLUE = "#38bdf8"
BEST_MODEL_COLOR = "#10b981"
OTHER_MODEL_COLOR = "#475569"
WARNING_AMBER = "#fb923c"
RESIDUAL_PURPLE = "#a78bfa"
HIST_PALETTE = [PRIMARY_TEAL, EV_BLUE, WARNING_AMBER, RESIDUAL_PURPLE]


def inject_custom_css():
    """Load and inject dark-theme CSS from styles.css."""
    css_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "styles.css")
    with open(css_path, "r", encoding="utf-8") as f:
        css = f.read()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def style_altair_chart(chart):
    """Apply consistent dark-theme axis, legend, and transparent canvas styling to an Altair chart."""
    return (
        chart.configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#e2e8f0",
            titleColor="#f8fafc",
            gridColor="rgba(148, 163, 184, 0.16)",
            domainColor="rgba(148, 163, 184, 0.3)",
            tickColor="rgba(148, 163, 184, 0.3)",
        )
        .configure_title(color="#f8fafc", fontSize=13, anchor="start")
        .configure_legend(labelColor="#e2e8f0", titleColor="#f8fafc")
    )


def render_hero_banner(dataset_name, selected_engine, best_model_name=None):
    """Render the top hero banner with active context badges."""
    safe_dataset = html.escape(str(dataset_name))
    safe_engine = html.escape(str(selected_engine))
    model_badge = (
        f'<span class="hero-badge">Top Model: {html.escape(str(best_model_name))}</span>'
        if best_model_name
        else ""
    )
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">Fuel Consumption Prediction App</div>
            <div class="hero-badges">
                <span class="hero-badge">Dataset: {safe_dataset}</span>
                <span class="hero-badge">Filter: {safe_engine}</span>
                {model_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_label(text):
    """Render an uppercase styled section label in the sidebar."""
    safe_text = html.escape(str(text))
    st.sidebar.markdown(f'<div class="sidebar-section-label">{safe_text}</div>', unsafe_allow_html=True)


def render_vehicle_spec_card(vehicle_name, engine_type, top_speed, load_capacity, driving_behavior, env_condition):
    """Render a 2-column grid summary card of the selected vehicle's specifications."""
    st.markdown(
        f"""
        <div class="vehicle-spec-card">
            <div class="vehicle-spec-header">{html.escape(str(vehicle_name))}</div>
            <div class="vehicle-spec-grid">
                <div>
                    <span class="spec-item-label">Engine Type</span>
                    <span class="spec-item-val">{html.escape(str(engine_type))}</span>
                </div>
                <div>
                    <span class="spec-item-label">Top Speed / Load</span>
                    <span class="spec-item-val">{html.escape(str(top_speed))} km/h · {html.escape(str(load_capacity))} t</span>
                </div>
                <div>
                    <span class="spec-item-label">Driving Behavior</span>
                    <span class="spec-item-val">{html.escape(str(driving_behavior))}</span>
                </div>
                <div>
                    <span class="spec-item-label">Environment</span>
                    <span class="spec-item-val">{html.escape(str(env_condition))}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ev_prediction_card(ev_kwh, ev_range):
    """Render the Electric Vehicle electricity estimate card (fuel prediction disabled)."""
    st.markdown(
        f"""
        <div class="pred-card-ev">
            <div class="pred-card-title">Electric Vehicle — Fuel Prediction Disabled</div>
            <p class="pred-card-value">{ev_kwh:.2f} kWh/100km</p>
            <div class="pred-card-sub">
                Fuel Consumption: <strong>N/A (0.00 L — EVs do not consume fuel)</strong><br/>
                Estimated Range (100 kWh pack): <strong>~{ev_range:.0f} km</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_fuel_prediction_card(model_choice, predicted, subtitle_label, subtitle_value):
    """Render the fuel prediction result card."""
    st.markdown(
        f"""
        <div class="pred-card-fuel">
            <div class="pred-card-title">Predicted Fuel ({html.escape(str(model_choice))})</div>
            <p class="pred-card-value">{predicted:.2f} L/100km</p>
            <div class="pred-card-sub">
                {html.escape(str(subtitle_label))}: <strong>{html.escape(str(subtitle_value))}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_trip_summary_card(vehicle_label, engine_type, distance_km, metrics):
    """Render a styled trip cost, fuel/energy, and CO2 summary card."""
    if metrics["is_ev"]:
        card_cls = "pred-card-ev"
        headline = f"{metrics['energy_kwh']:.2f} kWh"
        detail = (
            f"Fuel Used: <strong>0.00 L (N/A - EV)</strong><br/>"
            f"Charging Cost: <strong>₹{metrics['trip_cost']:,.2f}</strong><br/>"
            f"Tailpipe CO₂: <strong>0.00 kg</strong>"
        )
    else:
        card_cls = "pred-card-fuel"
        headline = f"{metrics['fuel_liters']:.2f} L"
        detail = (
            f"Fuel Cost: <strong>₹{metrics['trip_cost']:,.2f}</strong><br/>"
            f"Tailpipe CO₂: <strong>{metrics['co2_kg']:,.2f} kg</strong>"
        )

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="pred-card-title">{html.escape(str(vehicle_label))} · {html.escape(str(engine_type))} ({distance_km:,.0f} km)</div>
            <p class="pred-card-value">{headline}</p>
            <div class="pred-card-sub">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_vertical_spacer(height_rem="1.75rem"):
    """Insert a small vertical spacer for horizontal button alignment."""
    st.markdown(f"<div style='height: {height_rem};'></div>", unsafe_allow_html=True)
