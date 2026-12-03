import streamlit as st
from engine import PANEL_TIERS, run_feasibility_configurator

st.set_page_config(page_title="Solar Check", page_icon="☀️", layout="wide")
st.title("☀️ Solar & Battery Check for Your Home")

with st.sidebar:
    st.header("1. Home & Usage")
    postal_code = st.text_input("Postal code (PLZ)", value="90522", max_chars=10)

    roof_type = st.radio(
        "Roof type",
        options=["slanted", "flat"],
        format_func=lambda x: "Slanted roof" if x == "slanted" else "Flat roof",
        horizontal=True,
    )

    if roof_type == "slanted":
        direction = st.selectbox(
            "Roof direction",
            options=["south", "east_west", "north"],
            format_func=lambda x: {"south": "South", "east_west": "East / West", "north": "North"}[x],
        )
    else:
        direction = "east_west"

   area_mode = st.radio(
        "Roof size input",
        options=["Preset", "Exact m²"],
        horizontal=True,
    )

    if area_mode == "Preset":
        roof_preset = st.selectbox(
            "Roof size",
            options=["small", "standard", "large"],
            index=1,
            format_func=lambda x: {
                "small": "Small (~35 m²)",
                "standard": "Standard (~60 m²)",
                "large": "Large (~90 m²)",
            }[x],
        )
        roof_area_m2 = None
    else:
        roof_area_m2 = st.number_input(
            "Exact roof area (m²)",
            min_value=10.0,
            max_value=300.0,
            value=60.0,
            step=5.0,
        )
        roof_preset = "standard"

    monthly_bill_eur = st.number_input(
        "Monthly electricity bill (€)", min_value=20.0, max_value=800.0, value=135.0, step=5.0
    )

    daytime_home = st.checkbox("Someone home during the day", value=False)
    has_ev = st.checkbox("Electric car (EV) at home", value=False)
    has_heat_pump = st.checkbox("Heat pump", value=False)
    old_fuse_box = st.checkbox("Older fuse box (pre-2000)", value=False)

st.subheader("2. Hardware Options")
col1, col2 = st.columns(2)

with col1:
    panel_tier = st.selectbox(
        "Panel tier (~2.0 m² per panel)",
        options=list(PANEL_TIERS.keys()),
        index=1,
        format_func=lambda k: PANEL_TIERS[k]["name"],
    )

with col2:
    auto_batt = st.checkbox("Use automatic battery recommendation", value=True)
    battery_input = None if auto_batt else st.radio(
        "Battery size (kWh)", options=[0, 5, 10, 15], index=2, horizontal=True
    )

try:
    res = run_feasibility_configurator(
        postal_code=postal_code,
        roof_type=roof_type,
        direction=direction,
        roof_preset=roof_preset,
        monthly_bill_eur=monthly_bill_eur,
        daytime_home=daytime_home,
        has_ev=has_ev,
        has_heat_pump=has_heat_pump,
        panel_tier=panel_tier,
        battery_kwh=battery_input,
        old_fuse_box=old_fuse_box,
    )

    st.divider()
    st.subheader(f"Results — {res['location']}")
    st.info(res["recommendation_reason"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("System Size", f"{res['system_size_kwp']} kWp", f"{res['panel_count']} panels")
    c2.metric("Battery", f"{res['selected_battery_kwh']} kWh", f"Self-sufficiency: {res['self_sufficiency_pct']}%")
    c3.metric("Turnkey Cost", f"€{res['turnkey_cost_eur'][0]:,} – €{res['turnkey_cost_eur'][1]:,}")
    c4.metric("Payback", f"{res['payback_years'][0]} – {res['payback_years'][1]} yrs", f"{res['annual_yield_kwh']:,} kWh/yr")

    p1, p2 = st.columns(2)
    p1.metric("Annual Savings", f"€{res['annual_savings_eur'][0]:,} – €{res['annual_savings_eur'][1]:,} / yr")
    p2.metric("20-Year Profit", f"€{res['profit_20yr_eur'][0]:,} – €{res['profit_20yr_eur'][1]:,}")

except Exception as exc:
    st.error(f"Error: {exc}")
