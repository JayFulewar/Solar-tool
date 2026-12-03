import pandas as pd
import streamlit as st
from engine import PANEL_TIERS, ROOF_PRESETS_M2, run_feasibility_configurator

st.set_page_config(page_title="Solar Check", page_icon="☀️", layout="wide")
st.title("☀️ Solar & Battery Check for Your Home")

LOAD_PROFILES = {
    "standard_away": {
        "label": "Standard (Away during day)",
        "daytime_home": False,
        "has_ev": False,
        "has_heat_pump": False,
        "default_kwh": 3500.0,
    },
    "daytime_home": {
        "label": "Daytime home presence",
        "daytime_home": True,
        "has_ev": False,
        "has_heat_pump": False,
        "default_kwh": 3800.0,
    },
    "ev_charging": {
        "label": "EV charging load",
        "daytime_home": False,
        "has_ev": True,
        "has_heat_pump": False,
        "default_kwh": 6300.0,
    },
    "heat_pump": {
        "label": "Heat pump load",
        "daytime_home": False,
        "has_ev": False,
        "has_heat_pump": True,
        "default_kwh": 7000.0,
    },
    "ev_and_hp": {
        "label": "EV + Heat pump load",
        "daytime_home": True,
        "has_ev": True,
        "has_heat_pump": True,
        "default_kwh": 9800.0,
    },
}

if "load_profile_key" not in st.session_state:
    st.session_state["load_profile_key"] = "standard_away"
if "annual_kwh" not in st.session_state:
    st.session_state["annual_kwh"] = LOAD_PROFILES["standard_away"]["default_kwh"]
if "manual_roof_area_m2" not in st.session_state:
    st.session_state["manual_roof_area_m2"] = ROOF_PRESETS_M2["standard"]


def _sync_annual_kwh_from_profile() -> None:
    selected_key = st.session_state["load_profile_key"]
    st.session_state["annual_kwh"] = LOAD_PROFILES[selected_key]["default_kwh"]


@st.cache_data(ttl=900, show_spinner=False)
def _cached_success_configurator(
    postal_code: str,
    roof_type: str,
    direction: str,
    roof_preset: str,
    roof_area_m2: float | None,
    annual_kwh: float,
    daytime_home: bool,
    has_ev: bool,
    has_heat_pump: bool,
    panel_tier: str,
    battery_kwh: int | None,
) -> dict:
    res = run_feasibility_configurator(
        postal_code=postal_code,
        roof_type=roof_type,
        direction=direction,
        roof_area_m2=roof_area_m2,
        roof_preset=roof_preset,
        annual_kwh=annual_kwh,
        daytime_home=daytime_home,
        has_ev=has_ev,
        has_heat_pump=has_heat_pump,
        panel_tier=panel_tier,
        battery_kwh=battery_kwh,
        old_fuse_box=False,
    )
    if not res["pvgis_available"]:
        raise RuntimeError("PVGIS unavailable")
    return res


def cached_run_configurator(
    postal_code: str,
    roof_type: str,
    direction: str,
    roof_preset: str,
    roof_area_m2: float | None,
    annual_kwh: float,
    daytime_home: bool,
    has_ev: bool,
    has_heat_pump: bool,
    panel_tier: str,
    battery_kwh: int | None,
) -> dict:
    clean_plz = postal_code.strip()
    try:
        return _cached_success_configurator(
            postal_code=clean_plz,
            roof_type=roof_type,
            direction=direction,
            roof_preset=roof_preset,
            roof_area_m2=roof_area_m2,
            annual_kwh=annual_kwh,
            daytime_home=daytime_home,
            has_ev=has_ev,
            has_heat_pump=has_heat_pump,
            panel_tier=panel_tier,
            battery_kwh=battery_kwh,
        )
    except RuntimeError:
        return run_feasibility_configurator(
            postal_code=clean_plz,
            roof_type=roof_type,
            direction=direction,
            roof_area_m2=roof_area_m2,
            roof_preset=roof_preset,
            annual_kwh=annual_kwh,
            daytime_home=daytime_home,
            has_ev=has_ev,
            has_heat_pump=has_heat_pump,
            panel_tier=panel_tier,
            battery_kwh=battery_kwh,
            old_fuse_box=False,
        )


with st.sidebar:
    st.header("1. Home & Load Requirement")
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

    use_manual_roof_area = st.checkbox("Enter exact roof area manually (m²)", value=False)
    if use_manual_roof_area:
        roof_preset = "standard"
        roof_area_m2: float | None = st.number_input(
            "Usable roof area (m²)",
            min_value=5.0,
            max_value=500.0,
            key="manual_roof_area_m2",
            step=1.0,
        )
    else:
        roof_area_m2 = None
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
        st.session_state["manual_roof_area_m2"] = ROOF_PRESETS_M2[roof_preset]

    load_profile_key = st.selectbox(
        "Load requirement profile",
        options=list(LOAD_PROFILES.keys()),
        key="load_profile_key",
        on_change=_sync_annual_kwh_from_profile,
        format_func=lambda k: LOAD_PROFILES[k]["label"],
    )
    profile_cfg = LOAD_PROFILES[load_profile_key]

    annual_kwh = st.number_input(
        "Annual load requirement (kWh/yr)",
        min_value=800.0,
        max_value=30000.0,
        key="annual_kwh",
        step=100.0,
    )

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
    battery_input = (
        None
        if auto_batt
        else st.radio("Battery size (kWh)", options=[0, 5, 10, 15], index=2, horizontal=True)
    )

try:
    res = cached_run_configurator(
        postal_code=postal_code,
        roof_type=roof_type,
        direction=direction,
        roof_preset=roof_preset,
        roof_area_m2=roof_area_m2,
        annual_kwh=annual_kwh,
        daytime_home=profile_cfg["daytime_home"],
        has_ev=profile_cfg["has_ev"],
        has_heat_pump=profile_cfg["has_heat_pump"],
        panel_tier=panel_tier,
        battery_kwh=battery_input,
    )

    active_area_m2 = roof_area_m2 if roof_area_m2 is not None else ROOF_PRESETS_M2[roof_preset]

    st.divider()
    st.subheader(f"Results — {res['location']}")
    st.caption(
        f"Data source: {res['yield_source']} | State grid tariff band: "
        f"{res['state_grid_price_ct_kwh'][0]}–{res['state_grid_price_ct_kwh'][1]} ct/kWh | "
        f"Roof area: {active_area_m2:.0f} m² | Load requirement: {res['inferred_annual_load_kwh']:,} kWh/yr"
    )

    if not res["pvgis_available"]:
        st.warning("PVGIS is currently not working or unreachable — solar yield and savings estimates are unavailable.")

    st.info(res["recommendation_reason"])

    yield_dependent_ok = res["pvgis_available"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("System Size", f"{res['system_size_kwp']} kWp", f"{res['panel_count']} panels")
    c2.metric(
        "Battery",
        f"{res['selected_battery_kwh']} kWh",
        f"Self-sufficiency: {res['self_sufficiency_pct']}%" if yield_dependent_ok else "N/A",
    )
    c3.metric("Turnkey Cost", f"€{res['turnkey_cost_eur'][0]:,} – €{res['turnkey_cost_eur'][1]:,}")
    c4.metric(
        "Payback",
        f"{res['payback_years'][0]} – {res['payback_years'][1]} yrs" if yield_dependent_ok else "N/A",
        f"{res['annual_yield_kwh']:,} kWh/yr" if yield_dependent_ok else "No PVGIS yield",
    )

    p1, p2 = st.columns(2)
    p1.metric(
        "Annual Savings",
        f"€{res['annual_savings_eur'][0]:,} – €{res['annual_savings_eur'][1]:,} / yr" if yield_dependent_ok else "N/A",
    )
    p2.metric(
        "20-Year Profit",
        f"€{res['profit_20yr_eur'][0]:,} – €{res['profit_20yr_eur'][1]:,}" if yield_dependent_ok else "N/A",
    )

    if yield_dependent_ok:
        st.divider()
        st.subheader("3. Visual Energy & Economics Breakdown")

        g1, g2 = st.columns(2)

        with g1:
            st.markdown("**Monthly PV Yield vs. Household Load & Self-Use (kWh)**")
            monthly_chart_df = res["monthly_summary"][
                ["PV Yield (kWh)", "Household Load (kWh)", "Self-Used Solar (kWh)"]
            ]
            st.bar_chart(monthly_chart_df, height=300)

        with g2:
            st.markdown("**Battery Sizing Comparison (Midpoint Estimates)**")
            batt_rows = []
            for b_kwh, opt in res["all_battery_options"].items():
                batt_rows.append(
                    {
                        "Battery (kWh)": f"{b_kwh} kWh",
                        "Self-Sufficiency (%)": opt["self_sufficiency_pct"],
                        "Payback Midpoint (yrs)": round(sum(opt["payback_years"]) / 2.0, 1),
                        "20-Yr Profit Midpoint (€)": round(sum(opt["profit_20yr_eur"]) / 2.0),
                    }
                )
            batt_df = pd.DataFrame(batt_rows).set_index("Battery (kWh)")
            st.bar_chart(batt_df[["Self-Sufficiency (%)", "Payback Midpoint (yrs)"]], height=300)
            st.dataframe(batt_df, use_container_width=True)

        st.markdown("**Representative 7-Day Hourly Profile**")
        season_choice = st.radio(
            "Select sample week",
            options=["Summer Week (Mid-June)", "Winter Week (Mid-January)"],
            horizontal=True,
        )
        start_hr = 3960 if season_choice.startswith("Summer") else 336
        end_hr = start_hr + 168
        timestamps = pd.date_range("2023-01-01", periods=8760, freq="h")[start_hr:end_hr]

        hourly_df = pd.DataFrame(
            {
                "PV Output (kW)": res["hourly_pv_kw"][start_hr:end_hr],
                "Household Load (kW)": res["hourly_load_kw"][start_hr:end_hr],
                "Battery Stored (kWh)": res["hourly_soc_kwh"][start_hr:end_hr],
            },
            index=timestamps,
        )
        st.line_chart(hourly_df, height=300)

    with st.expander("Key Engineering & Economic Assumptions"):
        assump = res["assumptions"]
        st.markdown(
            f"""
- **Packing factors:** {int(assump['pack_factor_slanted']*100)}% (slanted roof), {int(assump['pack_factor_flat']*100)}% (flat roof)
- **PV system losses:** 10.0% in PVGIS; annual degradation: {assump['pv_annual_degradation']*100:.1f}%/yr over {assump['analysis_years']} years
- **Battery dispatch:** {int(assump['usable_dod']*100)}% usable DoD, {assump['max_c_rate']}C max power, {assump['charge_eff']*100:.0f}% charge / {assump['discharge_eff']*100:.0f}% discharge efficiency, €{assump['battery_reserve_eur_per_kwh']:.0f}/kWh mid-life reserve (conservative bound)
- **Annual O&M:** {assump['annual_om_pct_min']*100:.1f}%–{assump['annual_om_pct_max']*100:.1f}% of PV capex per year
- **Feed-in tariff:** 7.70 ct/kWh up to 10 kWp and 6.66 ct/kWh pro-rata for 10–40 kWp
            """
        )

except Exception as exc:
    st.error(f"Error: {exc}")
