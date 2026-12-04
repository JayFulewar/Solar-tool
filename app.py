import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from engine import (
    PANEL_TIERS,
    PART_A_CONSTANTS,
    PART_C_CONSTANTS,
    PART_D_CONSTANTS,
    PART_E_CONSTANTS,
    ROOF_PRESETS_M2,
    run_full_pipeline,
)

st.set_page_config(page_title="Solar Check", page_icon="☀️", layout="wide")
st.title("☀️ Solar & Battery Check for Your Home")

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

LOAD_PROFILES = {
    "standard": {
        "label": "Standard",
        "daytime_home": False,
        "has_ev": False,
        "has_heat_pump": False,
        "high_self_use": False,
        "default_kwh": 3500.0,
    },
    "with_heating": {
        "label": "With Heating",
        "daytime_home": False,
        "has_ev": False,
        "has_heat_pump": True,
        "high_self_use": True,
        "default_kwh": 7000.0,
    },
    "with_ev": {
        "label": "With EV",
        "daytime_home": False,
        "has_ev": True,
        "has_heat_pump": False,
        "high_self_use": True,
        "default_kwh": 6300.0,
    },
    "heating_and_ev": {
        "label": "With Heating & EV",
        "daytime_home": True,
        "has_ev": True,
        "has_heat_pump": True,
        "high_self_use": True,
        "default_kwh": 9800.0,
    },
}

STOP_CODE_MESSAGES = {
    "below_min_kwp": (
        "Recommended 0 kWh (solar only): roof capacity is below 3.5 kWp, so most daytime "
        "generation is used immediately and too little surplus remains to justify a battery."
    ),
    "payback_exceeded": (
        "Stopped at the previous battery tier because the next +5 kWh step takes longer than "
        "the marginal payback threshold to pay back its extra hardware cost."
    ),
    "zero_marginal_gain": (
        "Stopped at the previous battery tier because the next +5 kWh step adds no positive "
        "incremental net cash flow."
    ),
    "max_tier_reached": (
        "All tested battery tiers up to 15 kWh pass the marginal payback threshold."
    ),
}

if "load_profile_key" not in st.session_state:
    st.session_state["load_profile_key"] = "standard"
if "annual_kwh" not in st.session_state:
    st.session_state["annual_kwh"] = LOAD_PROFILES["standard"]["default_kwh"]
if "manual_roof_area_m2" not in st.session_state:
    st.session_state["manual_roof_area_m2"] = ROOF_PRESETS_M2["standard"]
if "grid_price_eur_kwh" not in st.session_state:
    st.session_state["grid_price_eur_kwh"] = 0.364


def _sync_annual_kwh_from_profile() -> None:
    selected_key = st.session_state["load_profile_key"]
    st.session_state["annual_kwh"] = LOAD_PROFILES[selected_key]["default_kwh"]


def _build_median_monthly_df(
    part_a_res: dict,
    part_b_res: dict,
    part_c_res: dict,
    selected_kwh: float,
) -> pd.DataFrame:
    pv_10yr = np.asarray(part_a_res["pv_kw_10yr"], dtype=float)
    load_10yr = np.asarray(part_b_res["load_kw_10yr"], dtype=float)
    scenario = part_c_res["battery_scenarios"][float(selected_kwh)]
    yearly_runs = scenario["yearly_runs"]

    n_years = pv_10yr.shape[0]
    sorted_idx = sorted(range(n_years), key=lambda idx: yearly_runs[idx]["grid_import_kwh"])
    mid = n_years // 2
    med_indices = [sorted_idx[mid]] if n_years % 2 == 1 else [sorted_idx[mid - 1], sorted_idx[mid]]

    pv_med = pv_10yr[med_indices].mean(axis=0)
    load_med = load_10yr[med_indices].mean(axis=0)

    usable_cap = float(selected_kwh) * float(PART_C_CONSTANTS["usable_dod"])
    max_pwr = float(selected_kwh) * float(PART_C_CONSTANTS["c_rate_max"])
    eta_chg = float(PART_C_CONSTANTS["charge_efficiency"])
    eta_dis = float(PART_C_CONSTANTS["discharge_efficiency"])

    stored = 0.0
    self_used_h = np.zeros(8760, dtype=float)
    export_h = np.zeros(8760, dtype=float)
    import_h = np.zeros(8760, dtype=float)

    for h in range(8760):
        pv = float(pv_med[h])
        load = float(load_med[h])
        if pv >= load:
            direct = load
            surplus = pv - load
            headroom = max(0.0, usable_cap - stored)
            if usable_cap > 0.0 and headroom > 0.0 and surplus > 0.0:
                chg_bus = min(surplus, max_pwr, headroom / eta_chg)
                stored += chg_bus * eta_chg
                exp_val = surplus - chg_bus
            else:
                exp_val = surplus
            self_used_h[h] = direct
            export_h[h] = exp_val
        else:
            deficit = load - pv
            if usable_cap > 0.0 and stored > 0.0 and deficit > 0.0:
                dis_bus = min(deficit, max_pwr, stored * eta_dis)
                stored -= dis_bus / eta_dis
                batt_used = dis_bus
                imp_val = deficit - dis_bus
            else:
                batt_used = 0.0
                imp_val = deficit
            self_used_h[h] = pv + batt_used
            import_h[h] = imp_val

    idx_8760 = pd.date_range("2026-01-01 00:00", periods=8760, freq="h")
    hourly_df = pd.DataFrame(
        {
            "PV Yield (kWh)": pv_med,
            "Household Load (kWh)": load_med,
            "Self-Used Solar (kWh)": self_used_h,
            "Grid Export (kWh)": export_h,
            "Est. Grid Import (kWh)": import_h,
        },
        index=idx_8760,
    )
    monthly_df = hourly_df.resample("ME").sum()
    monthly_df.index = monthly_df.index.strftime("%b")
    monthly_df = monthly_df.reindex([m for m in MONTH_ORDER if m in monthly_df.index])
    monthly_df.index.name = "Month"
    return monthly_df


def _render_grouped_month_bar(df: pd.DataFrame, columns: list[str], height: int = 300) -> None:
    plot_df = df[columns].reset_index()
    melted = plot_df.melt(id_vars="Month", var_name="Series", value_name="kWh")
    chart = (
        alt.Chart(melted)
        .mark_bar()
        .encode(
            x=alt.X("Month:N", sort=None, title="Month"),
            y=alt.Y("kWh:Q", title="Energy (kWh)"),
            color=alt.Color("Series:N", title=""),
            xOffset="Series:N",
            tooltip=["Month", "Series", alt.Tooltip("kWh:Q", format=",.1f")],
        )
        .properties(height=height)
    )
    st.altair_chart(chart, width="stretch")


def _build_cumulative_cashflow_df(
    part_d_res: dict,
    selected_kwh: float,
) -> pd.DataFrame:
    years = int(PART_D_CONSTANTS["analysis_years"])
    deg = float(PART_D_CONSTANTS["pv_annual_degradation"])
    reserve_yr = int(PART_D_CONSTANTS["battery_reserve_year"])
    reserve_eur_kwh = float(PART_D_CONSTANTS["battery_year10_reserve_eur_kwh"])

    deg_factor = (1.0 - (1.0 - deg) ** years) / max(deg, 1e-6)
    avg_deg_mult = deg_factor / years

    sel_val = part_d_res["valuations_by_capacity"][float(selected_kwh)]["cases"]["base"]
    pv0_val = part_d_res["valuations_by_capacity"][0.0]["cases"]["base"]

    sel_capex = float(sel_val["upfront_cost_eur"])
    sel_yr1_net = float(sel_val["year1_net_cashflow_eur"])
    sel_reserve = float(selected_kwh) * reserve_eur_kwh

    pv0_capex = float(pv0_val["upfront_cost_eur"])
    pv0_yr1_net = float(pv0_val["year1_net_cashflow_eur"])

    rows = []
    cum_selected = -sel_capex
    cum_pv_only = -pv0_capex

    for yr in range(0, years + 1):
        if yr > 0:
            cum_selected += sel_yr1_net * avg_deg_mult
            cum_pv_only += pv0_yr1_net * avg_deg_mult
            if yr == reserve_yr and float(selected_kwh) > 0.0:
                cum_selected -= sel_reserve

        rows.append(
            {
                "Year": yr,
                "Selected Config (€)": round(cum_selected),
                "PV Only (0 kWh) (€)": round(cum_pv_only),
            }
        )

    return pd.DataFrame(rows).set_index("Year")


def _build_styled_battery_table(
    part_c_res: dict,
    part_d_res: dict,
    recommended_kwh: float,
):
    rows = []
    for cap_kwh, val in sorted(part_d_res["valuations_by_capacity"].items()):
        c_scen = part_c_res["battery_scenarios"][cap_kwh]
        base_case = val["cases"]["base"]
        is_rec = abs(float(cap_kwh) - float(recommended_kwh)) < 1e-6
        label = f"{cap_kwh:g} kWh ★" if is_rec else f"{cap_kwh:g} kWh"
        payback_base = base_case["simple_payback_years"]
        rows.append(
            {
                "_kwh": float(cap_kwh),
                "Battery": label,
                "Self-Sufficiency (%)": float(c_scen["median_self_sufficiency_pct"]),
                "Payback Base (yrs)": float(payback_base) if payback_base is not None else np.nan,
                "20-Yr Profit Base (€)": float(base_case["net_profit_20yr_eur"]),
            }
        )

    df = pd.DataFrame(rows)
    rec_mask = (df["_kwh"] - float(recommended_kwh)).abs() < 1e-6
    display_df = df.drop(columns=["_kwh"])

    def _highlight_row(row: pd.Series) -> list[str]:
        if bool(rec_mask.loc[row.name]):
            return [
                "background-color: rgba(46, 160, 67, 0.24); font-weight: 700;"
                for _ in row
            ]
        return ["" for _ in row]

    return display_df.style.apply(_highlight_row, axis=1).format(
        {
            "Self-Sufficiency (%)": "{:.0f}%",
            "Payback Base (yrs)": "{:.1f}",
            "20-Yr Profit Base (€)": "€{:,.0f}",
        },
        na_rep=">20 yrs",
    )


@st.cache_data(ttl=900, show_spinner=False)
def _cached_pipeline_run(
    postal_code: str,
    roof_type: str,
    direction: str,
    roof_area_m2: float | None,
    roof_preset: str,
    annual_kwh: float,
    daytime_home: bool,
    has_ev: bool,
    has_heat_pump: bool,
    panel_tier: str,
    grid_price_eur_kwh: float,
    high_self_use_profile: bool,
) -> dict:
    return run_full_pipeline(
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
        grid_price_eur_kwh=grid_price_eur_kwh,
        high_self_use_profile=high_self_use_profile,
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

    grid_price_eur_kwh = st.number_input(
        "Electricity price (€/kWh)",
        min_value=float(PART_D_CONSTANTS["min_grid_tariff_eur"]),
        max_value=float(PART_D_CONSTANTS["max_grid_tariff_eur"]),
        key="grid_price_eur_kwh",
        step=0.005,
        format="%.3f",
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
        else st.radio(
            "Battery size (kWh)",
            options=[0.0, 5.0, 10.0, 15.0],
            index=2,
            horizontal=True,
            format_func=lambda x: f"{x:g} kWh",
        )
    )

try:
    clean_plz = postal_code.strip()
    effective_area_m2 = (
        float(roof_area_m2) if roof_area_m2 is not None else float(st.session_state["manual_roof_area_m2"])
    )

    bundle = _cached_pipeline_run(
        postal_code=clean_plz,
        roof_type=roof_type,
        direction=direction,
        roof_area_m2=effective_area_m2,
        roof_preset=roof_preset,
        annual_kwh=float(annual_kwh),
        daytime_home=bool(profile_cfg["daytime_home"]),
        has_ev=bool(profile_cfg["has_ev"]),
        has_heat_pump=bool(profile_cfg["has_heat_pump"]),
        panel_tier=panel_tier,
        grid_price_eur_kwh=float(grid_price_eur_kwh),
        high_self_use_profile=bool(profile_cfg["high_self_use"]),
    )

    part_a = bundle["part_a"]
    part_b = bundle["part_b"]
    part_c = bundle["part_c"]
    part_d = bundle["part_d"]
    part_e = bundle["part_e"]

    recommended_kwh = float(part_e["recommended_battery_kwh"])
    selected_kwh = recommended_kwh if battery_input is None else float(battery_input)

    sel_scen = part_c["battery_scenarios"][selected_kwh]
    sel_val = part_d["valuations_by_capacity"][selected_kwh]
    base_case = sel_val["cases"]["base"]

    capex_low, capex_high = sel_val["upfront_cost_eur"]["range"]
    sav_low, sav_high = sel_val["year1_gross_savings_eur"]["range"]
    pb_low, pb_high = sel_val["simple_payback_years"]["range"]
    prof_low, prof_high = sel_val["net_profit_20yr_eur"]["range"]

    monthly_df = _build_median_monthly_df(part_a, part_b, part_c, selected_kwh)

    st.divider()
    st.subheader(f"Results — {part_a.get('location', clean_plz)}")
    st.caption(
        f"Data source: {part_a.get('yield_source', 'PVGIS SARAH-3')} | "
        f"Load model: BDEW seasonal & day-type | "
        f"Electricity tariff: €{float(grid_price_eur_kwh):.3f}/kWh | "
        f"Roof area: {effective_area_m2:.0f} m² | "
        f"Load requirement: {float(part_b['annual_consumption_kwh']):,.0f} kWh/yr"
    )

    st.info(STOP_CODE_MESSAGES.get(part_e["stop_code"], ""))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "System Size",
        f"{float(part_a['system_size_kwp']):.2f} kWp",
        f"{int(part_a['panel_count'])} panels",
    )
    c2.metric(
        "Battery",
        f"{selected_kwh:g} kWh",
        f"Self-sufficiency: {float(sel_scen['median_self_sufficiency_pct']):.0f}%",
    )
    c3.metric(
        "Turnkey Cost",
        f"€{int(base_case['upfront_cost_eur']):,}",
        f"Range: €{int(capex_low):,} – €{int(capex_high):,}",
    )
    pb_base = base_case["simple_payback_years"]
    pb_label = f"{pb_base:.1f} yrs" if pb_base is not None else ">20 yrs"
    pb_sub = (
        f"Range: {pb_low if pb_low is not None else '>20'} – {pb_high if pb_high is not None else '>20'} yrs | "
        f"{float(part_a['median_annual_yield_kwh']):,.0f} kWh/yr"
    )
    c4.metric("Payback", pb_label, pb_sub)

    p1, p2 = st.columns(2)
    p1.metric(
        "Annual Savings (Yr 1)",
        f"€{int(base_case['year1_gross_savings_eur']):,} / yr",
        f"Range: €{int(sav_low):,} – €{int(sav_high):,} / yr",
    )
    p2.metric(
        "20-Year Profit",
        f"€{int(base_case['net_profit_20yr_eur']):,}",
        f"Range: €{int(prof_low):,} – €{int(prof_high):,}",
    )

    st.divider()
    st.subheader("3. Visual Energy & Economics Breakdown")

    g1, g2 = st.columns(2)

    with g1:
        st.markdown("**Monthly PV Yield vs. Household Load & Self-Use (kWh)**")
        _render_grouped_month_bar(
            monthly_df,
            ["PV Yield (kWh)", "Household Load (kWh)", "Self-Used Solar (kWh)"],
            height=300,
        )

    with g2:
        st.markdown(f"**Battery Sizing Comparison (★ Recommended: {recommended_kwh:g} kWh)**")
        styled_batt = _build_styled_battery_table(part_c, part_d, recommended_kwh)
        st.dataframe(styled_batt, width="stretch", hide_index=True, height=210)

    st.divider()
    st.markdown("**20-Year Cumulative Net Cash Flow (Base Estimate, Undiscounted)**")
    cashflow_df = _build_cumulative_cashflow_df(part_d, selected_kwh)
    st.line_chart(cashflow_df, height=300)

    monthly_grid_df = pd.DataFrame(
        {
            "Self-Used Solar (kWh)": monthly_df["Self-Used Solar (kWh)"],
            "Grid Export (kWh)": monthly_df["Grid Export (kWh)"],
            "Est. Grid Import (kWh)": monthly_df["Est. Grid Import (kWh)"],
        },
        index=monthly_df.index,
    )
    monthly_grid_df.index.name = "Month"
    st.markdown("**Monthly Self-Use vs. Grid Export & Grid Import (kWh)**")
    _render_grouped_month_bar(
        monthly_grid_df,
        ["Self-Used Solar (kWh)", "Grid Export (kWh)", "Est. Grid Import (kWh)"],
        height=300,
    )

    with st.expander("Key Engineering & Economic Assumptions"):
        st.markdown(
            f"""
- **Load profile:** BDEW seasonal (`winter` / `transition` / `summer`) and day-type (`workday` / `saturday` / `sunday`) hourly weights scaled to your annual kWh, with heating and EV shaping
- **Turnkey pricing (0% VAT):** PV base €{PART_D_CONSTANTS['pv_cost_eur_kwp'][1]:,.0f}/kWp (€{PART_D_CONSTANTS['pv_cost_eur_kwp'][0]:,.0f}–€{PART_D_CONSTANTS['pv_cost_eur_kwp'][2]:,.0f}/kWp), LFP battery base €{PART_D_CONSTANTS['battery_cost_eur_kwh'][1]:,.0f}/kWh (€{PART_D_CONSTANTS['battery_cost_eur_kwh'][0]:,.0f}–€{PART_D_CONSTANTS['battery_cost_eur_kwh'][2]:,.0f}/kWh), flat-roof adder +{PART_D_CONSTANTS['flat_roof_adder_frac']*100:.0f}% on PV, compliant meter cabinet assumed (€0 upgrade)
- **PV system losses & aging:** {PART_A_CONSTANTS['system_loss_pct']:.1f}% in PVGIS; annual degradation: {PART_D_CONSTANTS['pv_annual_degradation']*100:.1f}%/yr over {PART_D_CONSTANTS['analysis_years']} years (real today's euros, {PART_D_CONSTANTS['real_discount_rate']*100:.1f}% real discount rate for NPV)
- **Battery dispatch:** {int(PART_C_CONSTANTS['usable_dod']*100)}% usable DoD, {PART_C_CONSTANTS['c_rate_max']}C max power, {PART_C_CONSTANTS['charge_efficiency']*100:.0f}% charge / {PART_C_CONSTANTS['discharge_efficiency']*100:.0f}% discharge efficiency, €{PART_D_CONSTANTS['battery_year10_reserve_eur_kwh']:.0f}/kWh mid-life reserve in Year {PART_D_CONSTANTS['battery_reserve_year']}
- **Annual O&M & marginal sizing:** {PART_D_CONSTANTS['pv_annual_om_frac']*100:.1f}% of initial PV capex/yr; min {PART_E_CONSTANTS['min_pv_kwp_for_battery']:.1f} kWp for storage; marginal payback cap {PART_E_CONSTANTS['standard_household_max_payback_yrs']:.1f} yrs standard / {PART_E_CONSTANTS['high_self_use_max_payback_yrs']:.1f} yrs high self-use
- **Feed-in tariff:** {PART_D_CONSTANTS['eeg_fit_up_to_10kwp_eur']*100:.2f} ct/kWh up to 10 kWp and {PART_D_CONSTANTS['eeg_fit_10_to_40kwp_eur']*100:.2f} ct/kWh pro-rata above 10 kWp (EEG late 2026)
            """
        )

except Exception as exc:
    st.error(f"Error: {exc}")
