import pandas as pd
import altair as alt
import streamlit as st
from engine import (
    PANEL_TIERS,
    ROOF_SIZE_PRESETS_M2,
    run_feasibility_study,
)

st.set_page_config(
    page_title="Solar & Battery Feasibility Calculator (Germany)",
    page_icon="☀️",
    layout="wide",
)

st.title("☀️ Residential Solar & Battery Feasibility Calculator (Germany)")
st.caption(
    "8,760-hour EU PVGIS satellite solar simulation + BDEW h0_dyn load profile + 2026 German EEG & turnkey cost benchmarks (0% VAT)."
)

# ==============================================================================
# SIDEBAR INPUTS
# ==============================================================================
with st.sidebar:
    st.header("Your Home & Roof")

    st.subheader("1. Location")
    postal_code = st.text_input("German Postal Code (PLZ)", value="90522", max_chars=5)

    st.subheader("2. Roof & Panel Tier")
    roof_input_mode = st.radio(
        "Roof Area Input",
        options=["Preset size", "Exact roof area (m²)"],
        horizontal=True,
    )

    if roof_input_mode == "Preset size":
        roof_size_key = st.selectbox(
            "Roof Size",
            options=list(ROOF_SIZE_PRESETS_M2.keys()),
            index=1,
            format_func=lambda k: ROOF_SIZE_PRESETS_M2[k]["label"],
        )
        custom_roof_area_m2 = None
    else:
        roof_size_key = None
        custom_roof_area_m2 = st.number_input(
            "Gross Roof Area (m²)",
            min_value=10.0,
            max_value=150.0,
            value=60.0,
            step=1.0,
            help="Up to 150 m² (residential systems up to 30 kWp eligible for 0% VAT).",
        )

    roof_type = st.selectbox(
        "Roof Type",
        options=["slanted", "flat"],
        format_func=lambda r: "Slanted Roof (35°)" if r == "slanted" else "Flat Roof (12° East-West)",
    )

    direction = st.selectbox(
        "Primary Roof Orientation",
        options=["south", "east_west", "east", "west", "north"],
        disabled=(roof_type == "flat"),
        format_func=lambda d: {
            "south": "South (Optimal)",
            "east_west": "East / West (Split)",
            "east": "East",
            "west": "West",
            "north": "North",
        }[d],
    )

    panel_tier = st.selectbox(
        "Solar Panel Tier",
        options=list(PANEL_TIERS.keys()),
        index=1,
        format_func=lambda t: PANEL_TIERS[t]["name"],
    )

    st.subheader("3. Electricity Usage & Tariff")
    use_exact_tariff = st.checkbox(
        "I know my contract electricity rate (Arbeitspreis)",
        value=False,
        help="Check your electricity bill for 'Arbeitspreis' (ct/kWh). Unchecked uses your state's 2026 benchmark band.",
    )

    if use_exact_tariff:
        custom_grid_price_ct = st.number_input(
            "Contract unit rate / Arbeitspreis (ct/kWh)",
            min_value=15.0,
            max_value=80.0,
            value=34.50,
            step=0.10,
            format="%.2f",
        )
        monthly_grundpreis_eur = st.number_input(
            "Fixed monthly base fee / Grundpreis (€/month)",
            min_value=0.0,
            max_value=40.0,
            value=12.50,
            step=0.50,
            help="Solar self-consumption saves your per-kWh Arbeitspreis, not the fixed monthly Grundpreis.",
        )
    else:
        custom_grid_price_ct = None
        monthly_grundpreis_eur = 12.50

    usage_choice = st.radio(
        "How do you want to enter consumption?",
        options=["Annual usage (kWh/yr)", "Monthly bill (€/mo)"],
        horizontal=True,
    )

    if usage_choice == "Annual usage (kWh/yr)":
        usage_mode = "kwh"
        annual_kwh = st.number_input(
            "Base household usage (kWh/yr)",
            min_value=800,
            max_value=25000,
            value=3800,
            step=100,
            help="Exclude EV or heat pump consumption here if you check those boxes below.",
        )
        monthly_bill_eur = None
    else:
        usage_mode = "bill"
        monthly_bill_eur = st.number_input(
            "Monthly electricity payment / Abschlag (€/mo)",
            min_value=25,
            max_value=1500,
            value=125,
            step=5,
        )
        annual_kwh = None

    st.subheader("4. Lifestyle & Future Loads")
    daytime_home = st.checkbox("Someone is home during the day (Home office / family)", value=False)

    has_ev = st.checkbox("Electric Vehicle charged at home (+2,800 kWh/yr)", value=False)
    ev_already_on_bill = (
        st.checkbox("EV charging is already included in my monthly bill", value=False)
        if (has_ev and usage_mode == "bill")
        else False
    )

    has_heat_pump = st.checkbox("Heat Pump heating (+3,500 kWh/yr)", value=False)
    hp_already_on_bill = (
        st.checkbox("Heat pump is already included in my monthly bill", value=False)
        if (has_heat_pump and usage_mode == "bill")
        else False
    )

    run_btn = st.button("Calculate Feasibility", type="primary", width="stretch")


# ==============================================================================
# RUN SIMULATION & RENDER RESULTS
# ==============================================================================
if run_btn or "results" not in st.session_state:
    try:
        with st.spinner("Fetching EU PVGIS irradiance & simulating 8,760 hours..."):
            st.session_state["results"] = run_feasibility_study(
                postal_code=postal_code,
                roof_size_key=roof_size_key,
                custom_roof_area_m2=custom_roof_area_m2,
                roof_type=roof_type,
                direction=direction,
                panel_tier=panel_tier,
                usage_mode=usage_mode,
                annual_kwh=annual_kwh,
                monthly_bill_eur=monthly_bill_eur,
                custom_grid_price_ct=custom_grid_price_ct,
                monthly_grundpreis_eur=monthly_grundpreis_eur,
                daytime_home=daytime_home,
                has_ev=has_ev,
                has_heat_pump=has_heat_pump,
                ev_already_on_bill=ev_already_on_bill,
                hp_already_on_bill=hp_already_on_bill,
            )
    except Exception as exc:
        st.error(str(exc))
        st.stop()

res = st.session_state["results"]
loc = res["location"]
roof = res["roof"]
cons = res["consumption"]
rec = res["recommendation"]
rec_sc = rec["scenario"]

# Location & Tariff Banner
if loc["grid_price_source"] == "user_contract":
    tariff_text = f"Contract rate: **{loc['grid_price_low_eur']*100:.2f} ct/kWh**"
else:
    tariff_text = (
        f"2026 {loc['state']} tariff range: "
        f"**{loc['grid_price_low_eur']*100:.1f} – {loc['grid_price_high_eur']*100:.1f} ct/kWh**"
    )

load_note = (
    f"Inferred base usage: **{cons['base_annual_kwh']:,} kWh/yr** | "
    if cons["usage_mode"] == "bill"
    else ""
)

st.info(
    f"📍 **{loc['place']}, {loc['state']} ({loc['postal_code']})** | "
    f"{tariff_text} | EEG feed-in tariff: **{loc['eeg_rate_ct']:.2f} ct/kWh** | "
    f"{load_note}Total annual load: **{cons['total_annual_load_kwh']:,} kWh/yr**"
)

# Top KPI Cards
col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Recommended System",
    f"{roof['system_kwp']} kWp",
    f"{roof['panel_count']} panels ({roof['usable_area_m2']} m² usable)",
)
col2.metric(
    "Estimated Annual Yield",
    f"{cons['annual_pv_yield_kwh']:,} kWh/yr",
    f"{cons['specific_yield_kwh_per_kwp']:,} kWh/kWp",
)
col3.metric(
    "Recommended Battery",
    f"{rec['recommended_battery_kwh']} kWh",
    f"{rec_sc['self_sufficiency_pct']}% self-sufficiency",
)
col4.metric(
    "Estimated Payback",
    f"{rec_sc['payback_low_yrs']}–{rec_sc['payback_high_yrs']} yrs",
    f"€{rec_sc['savings_low_eur']:,}–€{rec_sc['savings_high_eur']:,}/yr saved",
)

st.success(f"💡 **Recommendation:** {rec['reason']}")

# Scenario Comparison Table
st.subheader("Battery Sizing Comparison (0 / 5 / 10 / 15 kWh)")
rows = []
for sc in res["scenarios"]:
    rows.append(
        {
            "Battery": f"{sc['battery_kwh']} kWh" if sc["battery_kwh"] > 0 else "No Battery (0 kWh)",
            "Turnkey Cost (0% VAT)": f"€{sc['capex_low_eur']:,} – €{sc['capex_high_eur']:,}",
            "Self-Sufficiency": f"{sc['self_sufficiency_pct']}%",
            "Self-Consumption": f"{sc['self_consumption_pct']}%",
            "Annual Savings": f"€{sc['savings_low_eur']:,} – €{sc['savings_high_eur']:,}",
            "Payback": f"{sc['payback_low_yrs']} – {sc['payback_high_yrs']} yrs",
            "20-Yr Net Gain": f"€{sc['profit_20yr_low_eur']:,} – €{sc['profit_20yr_high_eur']:,}",
        }
    )

st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# Visual Comparison Charts
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Self-Sufficiency vs. Self-Consumption (%)")
    chart_df = pd.DataFrame(
        {
            "Scenario": [f"{s['battery_kwh']} kWh" for s in res["scenarios"]],
            "Self-Sufficiency (%)": [s["self_sufficiency_pct"] for s in res["scenarios"]],
            "Self-Consumption (%)": [s["self_consumption_pct"] for s in res["scenarios"]],
        }
    ).set_index("Scenario")
    st.bar_chart(chart_df)

with chart_col2:
    st.subheader("Annual Energy Split (Recommended Setup)")
    split_df = pd.DataFrame(
        {
            "Category": ["Direct Solar Use", "Battery Discharge", "Grid Export", "Grid Import"],
            "kWh/yr": [
                rec_sc["direct_self_use_kwh"],
                rec_sc["battery_self_use_kwh"],
                rec_sc["grid_export_kwh"],
                rec_sc["grid_import_kwh"],
            ],
        }
    ).set_index("Category")
    st.bar_chart(split_df)

# Full Seasonal & 24-Hour Dispatch Visuals
st.subheader("Monthly Energy Balance (Jan–Dec)")
monthly_plot_df = res["monthly_df"].reset_index(names="Month").melt(
    id_vars="Month",
    var_name="Category",
    value_name="kWh",
)
monthly_chart = (
    alt.Chart(monthly_plot_df)
    .mark_bar()
    .encode(
        x=alt.X("Month:N", sort=None, title="Month"),
        y=alt.Y("kWh:Q", title="Energy (kWh)"),
        color=alt.Color("Category:N", title="Energy Flow"),
        tooltip=["Month", "Category", "kWh"],
    )
)
st.altair_chart(monthly_chart, width="stretch")
st.caption(
    "Note: Estimates assume 2026 German residential turnkey market bands (0% VAT for systems up to 30 kWp), "
    "constant annual yield, full statutory EEG feed-in compensation, EU PVGIS satellite weather data aligned to "
    "Europe/Berlin local time, and BDEW h0_dyn household load profiles. Final binding quotes depend on roof "
    "geometry, shading, scaffolding, and meter cabinet (Zählerschrank) requirements."
)
