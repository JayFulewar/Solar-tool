import streamlit as st
from engine import PANEL_TIERS, run_feasibility_configurator

st.set_page_config(
    page_title="Solar & Battery Feasibility Check",
    page_icon="☀️",
    layout="wide",
)

st.title("☀️ Solar & Battery Check for Your Home")
st.caption(
    "Estimate system size, battery fit, cost ranges, and payback for Germany "
    "(0% VAT, state tariff bands, and statutory EEG feed-in rates)."
)

with st.sidebar:
    st.header("1. Home & Usage")
    postal_code = st.text_input("Postal code (PLZ)", value="90522", max_chars=10)
    country = st.selectbox("Country", options=["DE"], index=0)

    st.subheader("Roof")
    roof_map = {"Slanted roof": "slanted", "Flat roof": "flat"}
    roof_type = roof_map[st.radio("Roof type", options=list(roof_map.keys()), horizontal=True)]

    if roof_type == "slanted":
        dir_map = {"South": "south", "East / West": "east_west", "North": "north"}
        direction = dir_map[st.selectbox("Roof direction", options=list(dir_map.keys()), index=0)]
        if direction == "north":
            st.warning("North-facing roofs generate less power in Germany and take longer to pay back.")
    else:
        direction = "east_west"
        st.info("Flat roofs default to a 12° East-West layout with a +15% to +25% mounting cost band.")

    area_mode = st.radio("Roof size input", options=["Preset", "Exact m²"], horizontal=True)
    if area_mode == "Preset":
        preset_map = {
            "Small (~35 m²)": "small",
            "Standard (~60 m²)": "standard",
            "Large (~90 m²)": "large",
        }
        roof_preset = preset_map[st.selectbox("Roof size preset", options=list(preset_map.keys()), index=1)]
        roof_area_m2 = None
    else:
        roof_area_m2 = st.number_input(
            "Usable roof area (m²)",
            min_value=10.0,
            max_value=300.0,
            value=60.0,
            step=5.0,
        )
        roof_preset = "standard"

    st.subheader("Electricity Usage")
    usage_mode = st.radio(
        "Usage input method",
        options=["Monthly bill (€)", "Annual usage (kWh)", "Household size"],
    )
    annual_kwh = None
    monthly_bill_eur = None
    household_people = 3

    if usage_mode == "Monthly bill (€)":
        monthly_bill_eur = st.number_input(
            "Monthly electricity bill (€)", min_value=20.0, max_value=800.0, value=135.0, step=5.0
        )
    elif usage_mode == "Annual usage (kWh)":
        annual_kwh = st.number_input(
            "Annual usage (kWh/yr)", min_value=800.0, max_value=30000.0, value=3800.0, step=100.0
        )
    else:
        household_people = st.slider("People in household", min_value=1, max_value=6, value=3)

    st.subheader("Routine & Appliances")
    daytime_home = st.checkbox("Someone home during the day", value=False)
    has_ev = st.checkbox("Electric car (EV) at home", value=False)
    has_heat_pump = st.checkbox("Heat pump", value=False)
    old_fuse_box = st.checkbox("Older fuse box / meter cabinet (pre-2000)", value=False)

st.subheader("2. Hardware Configurator")
col_panel, col_batt = st.columns([1.2, 1.8])

with col_panel:
    panel_tier = st.selectbox(
        "Panel tier (~2.0 m² per panel)",
        options=list(PANEL_TIERS.keys()),
        index=1,
        format_func=lambda k: PANEL_TIERS[k]["name"],
    )

with col_batt:
    auto_batt = st.checkbox("Use automatic battery recommendation", value=True)
    if auto_batt:
        battery_input = None
    else:
        battery_input = st.radio(
            "Battery capacity (kWh)",
            options=[0, 5, 10, 15],
            index=2,
            horizontal=True,
            format_func=lambda x: "No Battery (0 kWh)" if x == 0 else f"{x} kWh",
        )

try:
    with st.spinner("Running 8,760-hour energy simulation..."):
        res = run_feasibility_configurator(
            postal_code=postal_code,
            country=country,
            roof_type=roof_type,
            direction=direction,
            roof_area_m2=roof_area_m2,
            roof_preset=roof_preset,
            annual_kwh=annual_kwh,
            monthly_bill_eur=monthly_bill_eur,
            household_people=household_people,
            daytime_home=daytime_home,
            has_ev=has_ev,
            has_heat_pump=has_heat_pump,
            panel_tier=panel_tier,
            battery_kwh=battery_input,
            old_fuse_box=old_fuse_box,
        )

    st.divider()
    st.subheader(f"3. Results — {res['location']}")
    st.caption(
        f"State grid price band: **{res['state_grid_price_ct_kwh'][0]} – {res['state_grid_price_ct_kwh'][1]} ct/kWh** • "
        f"Panels: **{res['panel_tier']}**"
    )
    st.info(res["recommendation_reason"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("System Size", f"{res['system_size_kwp']} kWp", f"{res['panel_count']} panels")
    m2.metric("Battery", f"{res['selected_battery_kwh']} kWh", f"Self-sufficiency: {res['self_sufficiency_pct']}%")
    m3.metric("Turnkey Cost", f"€{res['turnkey_cost_eur'][0]:,} – €{res['turnkey_cost_eur'][1]:,}", "0% VAT")
    m4.metric("Payback", f"{res['payback_years'][0]} – {res['payback_years'][1]} yrs", f"{res['annual_yield_kwh']:,} kWh/yr")

    f1, f2 = st.columns(2)
    f1.metric("Annual Savings + Export", f"€{res['annual_savings_eur'][0]:,} – €{res['annual_savings_eur'][1]:,} / yr")
    f2.metric("20-Year Net Profit", f"€{res['profit_20yr_eur'][0]:,} – €{res['profit_20yr_eur'][1]:,}")

    st.subheader("Battery Size Comparison (Same Roof & Panels)")
    table_rows = [
        {
            "Battery": f"{b_kwh} kWh" + (" (Recommended)" if b_kwh == res["recommended_battery_kwh"] else ""),
            "Self-Sufficiency": f"{opt['self_sufficiency_pct']}%",
            "Turnkey Cost": f"€{opt['turnkey_cost_eur'][0]:,} – €{opt['turnkey_cost_eur'][1]:,}",
            "Annual Savings": f"€{opt['annual_savings_eur'][0]:,} – €{opt['annual_savings_eur'][1]:,}/yr",
            "Payback": f"{opt['payback_years'][0]} – {opt['payback_years'][1]} yrs",
            "20-Yr Profit": f"€{opt['profit_20yr_eur'][0]:,} – €{opt['profit_20yr_eur'][1]:,}",
        }
        for b_kwh, opt in res["all_battery_options"].items()
    ]
    st.dataframe(table_rows, width="stretch", hide_index=True)

except ValueError as exc:
    st.error(str(exc))
except Exception as exc:
    st.error(f"Simulation error: {exc}")
