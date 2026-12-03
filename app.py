import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from engine import (
    PANEL_TIERS,
    ROOF_SIZE_PRESETS_M2,
    run_feasibility_study,
)

st.set_page_config(
    page_title="Solar & Battery Techno-Economic Engine (Germany)",
    page_icon="☀️",
    layout="wide",
)

st.title("☀️ Residential PV & Battery Techno-Economic Engine (Germany)")
st.caption(
    "8,760-hour EU PVGIS irradiance + BDEW h0_dyn load synthesis + Rolling-Horizon MILP EMS Dispatch "
    "+ 2026 German EEG / Solarspitzengesetz / § 14a EnWG + 20-Year DCF & Monte Carlo Risk Analysis."
)

# ==============================================================================
# SIDEBAR INPUTS
# ==============================================================================
with st.sidebar:
    st.header("System & Household Inputs")

    st.subheader("1. Location")
    postal_code = st.text_input("German Postal Code (PLZ)", value="90522", max_chars=5)

    st.subheader("2. Roof, Modules & Inverter")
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
            help="Capped at 150 m² (residential systems <= 30 kWp eligible for 0% VAT).",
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

    dc_ac_ratio = st.slider(
        "Inverter DC/AC Sizing Ratio",
        min_value=1.00,
        max_value=1.40,
        value=1.15,
        step=0.05,
        help="Higher DC/AC ratios reduce inverter CAPEX at the cost of minor midday peak clipping.",
    )

    st.subheader("3. Electricity Usage & Tariff")
    use_exact_tariff = st.checkbox(
        "I know my contract electricity rate (Arbeitspreis)",
        value=False,
        help="Unchecked uses your state's 2026 residential tariff band.",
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
        )
    else:
        custom_grid_price_ct = None
        monthly_grundpreis_eur = 12.50

    usage_choice = st.radio(
        "Consumption Input",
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
            help="Exclude EV or heat pump demand here if checked below.",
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

    st.subheader("4. Lifestyle & Controllable Loads")
    daytime_home = st.checkbox("Daytime occupancy (Home office / family)", value=False)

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

    st.subheader("5. 2026 Regulatory & EMS Control")
    dispatch_strategy = st.selectbox(
        "Battery Dispatch Strategy",
        options=["rule_based", "milp_arbitrage"],
        format_func=lambda s: (
            "Rule-Based Self-Consumption (Baseline)"
            if s == "rule_based"
            else "Rolling-Horizon MILP Optimizer (Spot + PV Arbitrage)"
        ),
    )

    has_imsys = st.checkbox(
        "Smart Meter + Control Box (iMSys + Steuerbox)",
        value=True,
        help="Solarspitzengesetz: iMSys removes the 60% export cap but sets EEG feed-in to 0 ct/kWh during negative EPEX spot hours.",
    )

    enwg_14a_mode = st.selectbox(
        "§ 14a EnWG Grid-Fee Reduction",
        options=["none", "modul1", "modul3"],
        format_func=lambda m: {
            "none": "None (Standard Grid Fees)",
            "modul1": "Modul 1: Flat Annual Rebate (~€150/yr)",
            "modul3": "Modul 3: Time-Variable Off-Peak Discount (-5.5 ct/kWh)",
        }[m],
        help="Applies when a controllable device >4.2 kW (battery >=5 kWh, wallbox, or heat pump) is registered.",
    )

    with st.expander("6. DCF Financial Parameters", expanded=False):
        discount_rate_pct = st.slider("Discount Rate / WACC (%)", 1.0, 9.0, 4.0, 0.5)
        elec_inflation_pct = st.slider("Retail Electricity Escalation (%/yr)", 0.0, 6.0, 2.5, 0.5)
        inv_replace_yr = st.slider("Inverter Replacement Year", 10, 18, 13, 1)
        inv_replace_cost = st.number_input("Inverter Replacement Cost (€)", 800, 3500, 1600, 100)

    run_btn = st.button("Run Techno-Economic Simulation", type="primary", width="stretch")


# ==============================================================================
# RUN SIMULATION & RENDER RESULTS
# ==============================================================================
if run_btn or "results" not in st.session_state:
    try:
        spinner_msg = (
            "Solving 8,760-hour rolling-horizon MILP dispatch & 500 Monte Carlo DCF draws..."
            if dispatch_strategy == "milp_arbitrage"
            else "Simulating 8,760 hours & 500 Monte Carlo DCF draws..."
        )
        with st.spinner(spinner_msg):
            st.session_state["results"] = run_feasibility_study(
                postal_code=postal_code,
                roof_size_key=roof_size_key,
                custom_roof_area_m2=custom_roof_area_m2,
                roof_type=roof_type,
                direction=direction,
                panel_tier=panel_tier,
                dc_ac_ratio=dc_ac_ratio,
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
                has_imsys=has_imsys,
                enwg_14a_mode=enwg_14a_mode,
                dispatch_strategy=dispatch_strategy,
                discount_rate=discount_rate_pct / 100.0,
                elec_inflation=elec_inflation_pct / 100.0,
                inv_replace_yr=inv_replace_yr,
                inv_replace_cost=float(inv_replace_cost),
            )
    except Exception as exc:
        st.error(str(exc))
        st.stop()

res = st.session_state["results"]
loc = res["location"]
roof = res["roof"]
cons = res["consumption"]
reg = res["regulatory"]
rec = res["recommendation"]
rec_sc = rec["scenario"]
mc = res["monte_carlo"]

# Location & Regulatory Banner
if loc["grid_price_source"] == "user_contract":
    tariff_text = f"Contract rate: **{loc['grid_price_low_eur']*100:.2f} ct/kWh**"
else:
    tariff_text = (
        f"2026 {loc['state']} tariff band: "
        f"**{loc['grid_price_low_eur']*100:.1f}–{loc['grid_price_high_eur']*100:.1f} ct/kWh**"
    )

load_note = (
    f"Inferred base usage: **{cons['base_annual_kwh']:,} kWh/yr** | "
    if cons["usage_mode"] == "bill"
    else ""
)

st.info(
    f"📍 **{loc['place']}, {loc['state']} ({loc['postal_code']})** | "
    f"{tariff_text} | EEG Partial / Full: **{loc['eeg_rate_ct']:.2f} / {loc['eeg_full_rate_ct']:.2f} ct/kWh** | "
    f"{load_note}Total load: **{cons['total_annual_load_kwh']:,} kWh/yr**"
)

# Top KPI Cards
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric(
    "PV & Inverter Sizing",
    f"{roof['system_kwp']} kWp / {roof['inverter_kw']} kW",
    f"{roof['panel_count']} panels ({roof['clipping_loss_kwh']} kWh clipped)",
)
col2.metric(
    "Net Annual Yield & LCOE",
    f"{cons['annual_pv_yield_kwh']:,} kWh/yr",
    f"LCOE: {rec_sc['lcoe_ct']:.2f} ct/kWh",
)
col3.metric(
    "Optimal Battery",
    f"{rec['recommended_battery_kwh']} kWh",
    f"{rec_sc['self_sufficiency_pct']}% self-sufficiency",
)
col4.metric(
    "20-Yr NPV & IRR (Mid)",
    f"€{rec_sc['npv_mid_eur']:,}",
    f"IRR: {rec_sc['irr_mid_pct']:.1f}% | Disc. PB: {rec_sc['disc_payback_mid_yrs']} yrs",
)
col5.metric(
    "Monte Carlo NPV (P10–P90)",
    f"€{mc['p50_npv_eur']:,} (P50)",
    f"€{mc['p10_npv_eur']:,} to €{mc['p90_npv_eur']:,} ({mc['prob_positive_npv_pct']}% > €0)",
)

st.success(f"💡 **Recommendation:** {rec['reason']}")

# Regulatory & Strategy Comparison Callouts
reg_col1, reg_col2 = st.columns(2)
with reg_col1:
    st.markdown(
        f"**Teileinspeisung vs. Volleinspeisung (20-Yr NPV):** "
        f"Recommended self-consumption setup = **€{rec_sc['npv_mid_eur']:,}** vs. "
        f"100% Full Feed-In (`{loc['eeg_full_rate_ct']:.2f} ct/kWh`) = **€{reg['full_feed_in_npv_eur']:,}** "
        f"(IRR `{reg['full_feed_in_irr_pct']:.1f}%`)."
    )
with reg_col2:
    if reg["dispatch_strategy"] == "milp_arbitrage":
        st.markdown(
            f"**MILP EMS Arbitrage Uplift vs. Rule-Based:** "
            f"**+€{reg['ems_uplift_yr1_eur']:,}/yr** in Year 1 (**+€{reg['ems_uplift_npv_eur']:,}** 20-Yr NPV), "
            f"grid-to-battery arbitrage = **{rec_sc['grid_to_batt_kwh']:,.0f} kWh/yr**."
        )
    else:
        if reg["has_imsys"]:
            spitz_msg = f"Zero-EEG negative spot export: {rec_sc['zero_eeg_export_kwh']:,.0f} kWh/yr"
        else:
            spitz_msg = f"60% export cap curtailed PV: {rec_sc['curtailed_pv_kwh']:,.0f} kWh/yr"
        st.markdown(f"**Solarspitzengesetz Impact:** {spitz_msg}.")

# Scenario Comparison Table
st.subheader("Techno-Economic Storage Sizing Matrix (20-Year DCF)")
rows = []
for sc in res["scenarios"]:
    rows.append(
        {
            "Battery": f"{sc['battery_kwh']} kWh" if sc["battery_kwh"] > 0 else "No Battery (0 kWh)",
            "CAPEX (0% VAT)": f"€{sc['capex_low_eur']:,} – €{sc['capex_high_eur']:,}",
            "Self-Suff.": f"{sc['self_sufficiency_pct']}%",
            "Yr-1 Savings": f"€{sc['savings_low_eur']:,} – €{sc['savings_high_eur']:,}",
            "Simple PB": f"{sc['payback_low_yrs']}–{sc['payback_high_yrs']} yrs",
            "Disc. PB (Mid)": f"{sc['disc_payback_mid_yrs']} yrs",
            "IRR (Mid)": f"{sc['irr_mid_pct']:.1f}%",
            "LCOE": f"{sc['lcoe_ct']:.2f} ct/kWh",
            "20-Yr NPV (Mid)": f"€{sc['npv_mid_eur']:,}",
            "20-Yr NPV Range": f"€{sc['npv_low_eur']:,} to €{sc['npv_high_eur']:,}",
        }
    )

st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# Tabs for Energy Dispatch vs. DCF Cashflow & Monte Carlo Risk
tab_energy, tab_finance = st.tabs(["⚡ Hourly Dispatch & Seasonal Balance", "📈 20-Year Cashflow & Monte Carlo Risk"])

with tab_energy:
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
        st.subheader("Annual Energy Flows (Recommended Setup)")
        split_df = pd.DataFrame(
            {
                "Category": [
                    "Direct Solar Use",
                    "Battery Solar Discharge",
                    "Grid Arbitrage Charge",
                    "Grid Export",
                    "Curtailed PV",
                    "Grid Import",
                ],
                "kWh/yr": [
                    rec_sc["direct_self_use_kwh"],
                    rec_sc["battery_self_use_kwh"],
                    rec_sc["grid_to_batt_kwh"],
                    rec_sc["grid_export_kwh"],
                    rec_sc["curtailed_pv_kwh"],
                    rec_sc["grid_import_kwh"],
                ],
            }
        ).set_index("Category")
        st.bar_chart(split_df)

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

    prof_col1, prof_col2 = st.columns(2)
    with prof_col1:
        st.subheader("Average 24h Power Profile — July (Summer)")
        st.line_chart(res["summer_power_df"])
    with prof_col2:
        st.subheader("Average 24h Power Profile — January (Winter)")
        st.line_chart(res["winter_power_df"])

with tab_finance:
    fin_col1, fin_col2 = st.columns(2)

    with fin_col1:
        st.subheader("Cumulative Discounted Cash Flow (Years 0–20)")
        years_arr = np.arange(len(rec_sc["cashflows_mid"]))
        disc_cfs = rec_sc["cashflows_mid"] / ((1.0 + discount_rate_pct / 100.0) ** years_arr)
        cum_disc_df = pd.DataFrame(
            {
                "Year": years_arr,
                "Cumulative Discounted Cash Flow (€)": np.round(np.cumsum(disc_cfs), 0),
            }
        ).set_index("Year")
        st.bar_chart(cum_disc_df)

    with fin_col2:
        st.subheader("Tornado Sensitivity Analysis (20-Yr NPV Impact)")
        tornado_df = mc["tornado_df"].copy()
        tornado_melt = tornado_df.melt(
            id_vars=["Parameter", "Base NPV (€)"],
            value_vars=["Low Case NPV (€)", "High Case NPV (€)"],
            var_name="Bound",
            value_name="NPV (€)",
        )
        tornado_chart = (
            alt.Chart(tornado_melt)
            .mark_bar()
            .encode(
                y=alt.Y("Parameter:N", sort=None, title=""),
                x=alt.X("NPV (€):Q", title="20-Year Net Present Value (€)"),
                x2="Base NPV (€):Q",
                color=alt.Color("Bound:N", title="Scenario"),
                tooltip=["Parameter", "Bound", "NPV (€)", "Base NPV (€)"],
            )
        )
        st.altair_chart(tornado_chart, width="stretch")

    st.subheader("Monte Carlo NPV Distribution (500 Stochastic Runs)")
    hist_counts, bin_edges = np.histogram(mc["npv_samples"], bins=25)
    hist_df = pd.DataFrame(
        {
            "NPV Bin (€)": [f"€{int(0.5*(bin_edges[i]+bin_edges[i+1])):,}" for i in range(len(hist_counts))],
            "Simulation Count": hist_counts,
        }
    ).set_index("NPV Bin (€)")
    st.bar_chart(hist_df)

st.caption(
    "Methodology: EU PVGIS hourly irradiance aligned to Europe/Berlin local time, part-load inverter efficiency & "
    "DC/AC clipping, BDEW h0_dyn household load profiles, HiGHS rolling-horizon MILP dispatch, 2026 German EEG "
    "feed-in tariffs, Solarspitzengesetz (60% cap / negative-spot 0-EEG), § 14a EnWG grid-fee reductions, and "
    "20-year DCF modeling with annual PV/battery degradation and mid-life inverter replacement."
)
