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
    _build_20yr_degraded_flows,
    get_state_grid_band,
    resolve_location,
    run_full_pipeline,
)

st.set_page_config(page_title="Solar Check", page_icon="☀️", layout="wide")
st.title("☀️ Solar & Battery Check for Your Home")

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

DEFAULT_ANNUAL_KWH = 3500.0
DEFAULT_PLZ = "90522"
FALLBACK_TARIFF_EUR_KWH = 0.364

MIN_TARIFF = float(PART_D_CONSTANTS["min_grid_tariff_eur"])
MAX_TARIFF = float(PART_D_CONSTANTS["max_grid_tariff_eur"])
MIN_ROOF_M2 = float(PART_A_CONSTANTS["min_roof_area_m2"])
MAX_ROOF_M2 = float(PART_A_CONSTANTS["max_roof_area_m2"])
DEFAULT_ROOF_M2 = min(MAX_ROOF_M2, max(MIN_ROOF_M2, float(ROOF_PRESETS_M2["standard"])))

STOP_CODE_MESSAGES = {
    "below_min_kwp": (
        "Recommended 0 kWh (solar only): systems below 3.5 kWp leave too little "
        "surplus generation to justify a battery."
    ),
    "payback_exceeded": (
        "Recommended this size because upgrading to the next battery tier takes "
        "longer than the 11.5-year payback limit to recover its extra cost."
    ),
    "zero_marginal_gain": (
        "Recommended this size because upgrading to the next battery tier adds "
        "no net savings over 20 years."
    ),
    "max_tier_reached": (
        "Recommended the largest tier: every tested battery step pays back its "
        "extra cost within the 11.5-year limit."
    ),
}


def _clamp_tariff(val: float) -> float:
    return round(min(MAX_TARIFF, max(MIN_TARIFF, float(val))), 3)


def _lookup_plz_info(plz: str) -> tuple[float | None, str | None]:
    try:
        loc = resolve_location(plz, "DE")
        low, high = get_state_grid_band(loc["state"])
        label = f"{loc['place']}, {loc['state']}"
        return _clamp_tariff((float(low) + float(high)) / 2.0), label
    except Exception:
        return None, None


if "annual_kwh" not in st.session_state:
    st.session_state["annual_kwh"] = DEFAULT_ANNUAL_KWH
if "last_plz" not in st.session_state:
    st.session_state["last_plz"] = DEFAULT_PLZ
if "grid_price_eur_kwh" not in st.session_state or "resolved_plz_label" not in st.session_state:
    initial_tariff, initial_label = _lookup_plz_info(DEFAULT_PLZ)
    st.session_state["grid_price_eur_kwh"] = (
        initial_tariff if initial_tariff is not None else _clamp_tariff(FALLBACK_TARIFF_EUR_KWH)
    )
    st.session_state["resolved_plz_label"] = initial_label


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
    if "median_weather_year_index" in scenario:
        med_idx = int(scenario["median_weather_year_index"])
    else:
        sorted_idx = sorted(range(n_years), key=lambda idx: yearly_runs[idx]["grid_import_kwh"])
        med_idx = sorted_idx[(n_years - 1) // 2]

    pv_med = pv_10yr[med_idx]
    load_med = load_10yr[med_idx]
    n_hours = len(pv_med)

    c_const = part_c_res.get("part_c_constants", PART_C_CONSTANTS)
    usable_cap = float(selected_kwh) * float(c_const["usable_dod"])
    max_pwr = float(selected_kwh) * float(c_const["c_rate_max"])
    eta_chg = float(c_const["charge_efficiency"])
    eta_dis = float(c_const["discharge_efficiency"])

    stored = 0.0
    self_used_h = np.zeros(n_hours, dtype=float)
    export_h = np.zeros(n_hours, dtype=float)
    import_h = np.zeros(n_hours, dtype=float)

    for h in range(n_hours):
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

    idx_hours = pd.date_range("2023-01-01 00:00", periods=n_hours, freq="h")
    hourly_df = pd.DataFrame(
        {
            "PV Yield (kWh)": pv_med,
            "Household Load (kWh)": load_med,
            "Self-Used Solar (kWh)": self_used_h,
            "Grid Export (kWh)": export_h,
            "Est. Grid Import (kWh)": import_h,
        },
        index=idx_hours,
    )
    monthly_df = hourly_df.resample("ME").sum()
    monthly_df.index = monthly_df.index.strftime("%b")
    monthly_df = monthly_df.reindex([m for m in MONTH_ORDER if m in monthly_df.index])
    monthly_df.index.name = "Month"
    return monthly_df


def _render_grouped_month_bar(df: pd.DataFrame, columns: list[str], height: int = 310) -> None:
    plot_df = df[columns].reset_index()
    melted = plot_df.melt(id_vars="Month", var_name="Series", value_name="kWh")
    chart = (
        alt.Chart(melted)
        .mark_bar()
        .encode(
            x=alt.X("Month:N", sort=None, title="Month"),
            y=alt.Y("kWh:Q", title="Energy (kWh)"),
            color=alt.Color(
                "Series:N",
                sort=columns,
                title="",
                legend=alt.Legend(orient="bottom"),
            ),
            xOffset=alt.XOffset("Series:N", sort=columns),
            tooltip=["Month", "Series", alt.Tooltip("kWh:Q", format=",.1f")],
        )
        .properties(height=height)
    )
    st.altair_chart(chart, width="stretch")


def _build_cumulative_cashflow_df(
    part_a_res: dict,
    part_b_res: dict,
    part_c_res: dict,
    part_d_res: dict,
    selected_kwh: float,
) -> pd.DataFrame:
    years = int(PART_D_CONSTANTS["analysis_years"])
    om_frac = float(PART_D_CONSTANTS["pv_annual_om_frac"])
    reserve_yr = int(PART_D_CONSTANTS["battery_reserve_year"])
    reserve_eur_kwh = float(PART_D_CONSTANTS["battery_year10_reserve_eur_kwh"])
    tariff = float(part_d_res["grid_price_eur_kwh"])
    fit = float(part_d_res["feed_in_tariff_eur_kwh"])
    annual_load_kwh = float(part_b_res["annual_consumption_kwh"])

    pv_10yr = np.asarray(part_a_res["pv_kw_10yr"], dtype=float)
    load_10yr = np.asarray(part_b_res["load_kw_10yr"], dtype=float)
    c_const = part_c_res.get("part_c_constants", PART_C_CONSTANTS)
    valuations = part_d_res["valuations_by_capacity"]

    def _annual_net_series(kwh_cap: float) -> list[float]:
        val_case = valuations[kwh_cap]["cases"]["base"]
        pv_turnkey = float(val_case["pv_turnkey_eur"])
        annual_om = pv_turnkey * om_frac
        yr10_reserve = kwh_cap * reserve_eur_kwh

        scen = part_c_res["battery_scenarios"][kwh_cap]
        flows_20yr = _build_20yr_degraded_flows(
            pv_kw_10yr=pv_10yr,
            load_kw_10yr=load_10yr,
            yearly_runs=scen["yearly_runs"],
            capacity_kwh=kwh_cap,
            part_c_constants=c_const,
            median_idx=scen.get("median_weather_year_index"),
        )

        net_by_yr: list[float] = []
        for yr_t, (grid_import_kwh, grid_export_kwh) in enumerate(flows_20yr, start=1):
            avoided_import = max(0.0, annual_load_kwh - grid_import_kwh)
            gross_sav = avoided_import * tariff + grid_export_kwh * fit
            res_cost = yr10_reserve if yr_t == reserve_yr else 0.0
            net_by_yr.append(gross_sav - annual_om - res_cost)
        return net_by_yr

    has_pv0 = 0.0 in valuations
    if has_pv0:
        pv0_capex = float(valuations[0.0]["cases"]["base"]["upfront_cost_eur"])
        pv0_series = _annual_net_series(0.0)
        cum_pv_only = -pv0_capex

    has_battery = abs(float(selected_kwh)) > 1e-6 or not has_pv0
    if has_battery:
        sel_capex = float(valuations[float(selected_kwh)]["cases"]["base"]["upfront_cost_eur"])
        sel_series = _annual_net_series(float(selected_kwh))
        cum_selected = -sel_capex
        sel_label = f"Selected ({selected_kwh:g} kWh) (€)"

    rows = []
    for yr in range(0, years + 1):
        if yr > 0:
            if has_pv0:
                cum_pv_only += pv0_series[yr - 1]
            if has_battery:
                cum_selected += sel_series[yr - 1]

        row: dict[str, int] = {"Year": yr}
        if has_pv0:
            row["PV Only (0 kWh) (€)"] = round(cum_pv_only)
        if has_battery:
            row[sel_label] = round(cum_selected)
        rows.append(row)

    return pd.DataFrame(rows).set_index("Year")


def _render_cumulative_cashflow_chart(df: pd.DataFrame, height: int = 310) -> None:
    max_yr = int(df.index.max()) if not df.empty else int(PART_D_CONSTANTS["analysis_years"])
    plot_df = df.reset_index()
    melted = plot_df.melt(id_vars="Year", var_name="Configuration", value_name="Cumulative (€)")

    zero_rule = (
        alt.Chart(pd.DataFrame({"y": [0]}))
        .mark_rule(strokeDash=[5, 5], color="#888888")
        .encode(y="y:Q")
    )

    lines = (
        alt.Chart(melted)
        .mark_line(point=True)
        .encode(
            x=alt.X(
                "Year:Q",
                scale=alt.Scale(domain=[0, max_yr]),
                axis=alt.Axis(tickMinStep=1, format="d", labelOverlap=True),
                title="Year",
            ),
            y=alt.Y("Cumulative (€):Q", title="Cumulative Net Cash Flow (€)"),
            color=alt.Color("Configuration:N", title="", legend=alt.Legend(orient="bottom")),
            tooltip=[
                alt.Tooltip("Year:Q", format="d", title="Year"),
                "Configuration:N",
                alt.Tooltip("Cumulative (€):Q", format=",.0f", title="Cumulative (€)"),
            ],
        )
    )

    chart = (zero_rule + lines).properties(height=height)
    st.altair_chart(chart, width="stretch")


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

    if not rows:
        return pd.DataFrame()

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


def _build_marginal_steps_df(step_evaluations: list[dict]) -> pd.DataFrame:
    rows = []
    for step in step_evaluations:
        mpb = step["marginal_payback_years"]
        rows.append(
            {
                "Upgrade Step": f"{step['from_kwh']:g} → {step['to_kwh']:g} kWh",
                "Extra Cost (€)": f"+€{int(round(step['delta_capex_eur'])):,}",
                "Extra Net Cash Flow (€/yr)": f"+€{step['delta_avg_annual_net_cf_eur']:,.0f}/yr",
                "Marginal Payback": f"{mpb:.1f} yrs" if mpb is not None else "No positive gain",
                "Limit": f"≤ {step['threshold_years']:.1f} yrs",
                "Result": "Pass" if step["passes"] else "Stop",
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_pipeline_run(
    postal_code: str,
    roof_type: str,
    direction: str,
    roof_area_m2: float | None,
    roof_preset: str,
    annual_kwh: float,
    panel_tier: str,
    grid_price_eur_kwh: float,
) -> dict:
    return run_full_pipeline(
        postal_code=postal_code,
        roof_type=roof_type,
        direction=direction,
        roof_area_m2=roof_area_m2,
        roof_preset=roof_preset,
        annual_kwh=annual_kwh,
        panel_tier=panel_tier,
        grid_price_eur_kwh=grid_price_eur_kwh,
        high_self_use_profile=False,
    )


with st.sidebar:
    st.header("1. Home & Load Requirement")
    postal_code = st.text_input("Postal code (PLZ)", value=DEFAULT_PLZ, max_chars=5)

    clean_plz_sidebar = postal_code.strip()
    if clean_plz_sidebar != st.session_state["last_plz"]:
        st.session_state["last_plz"] = clean_plz_sidebar
        resolved_tariff, resolved_label = _lookup_plz_info(clean_plz_sidebar)
        st.session_state["resolved_plz_label"] = resolved_label
        if resolved_tariff is not None:
            st.session_state["grid_price_eur_kwh"] = resolved_tariff

    if st.session_state.get("resolved_plz_label"):
        st.caption(f"📍 {st.session_state['resolved_plz_label']}")
    elif clean_plz_sidebar:
        st.caption("⚠️ Unknown German PLZ")

    roof_type = st.radio(
        "Roof type",
        options=["slanted", "flat"],
        format_func=lambda x: "Slanted roof" if x == "slanted" else "Flat roof",
        horizontal=True,
    )

    if roof_type == "slanted":
        direction = st.selectbox(
            "Roof direction",
            options=["south", "east_west"],
            format_func=lambda x: {"south": "South", "east_west": "East / West"}[x],
        )
    else:
        direction = "east_west"
        st.caption(
            f"Flat roofs automatically use a {PART_A_CONSTANTS['tilt_flat_deg']:.0f}° East / West layout."
        )

    use_manual_roof_area = st.checkbox("Enter gross roof area manually (m²)", value=False)
    if use_manual_roof_area:
        if "manual_roof_area_m2" not in st.session_state:
            st.session_state["manual_roof_area_m2"] = DEFAULT_ROOF_M2
        roof_preset = "standard"
        roof_area_m2: float | None = st.number_input(
            "Gross roof area (m²)",
            min_value=MIN_ROOF_M2,
            max_value=MAX_ROOF_M2,
            key="manual_roof_area_m2",
            step=1.0,
        )
        displayed_area_m2 = float(roof_area_m2)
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
        displayed_area_m2 = float(ROOF_PRESETS_M2[roof_preset])

    annual_kwh = st.number_input(
        "Annual load requirement (kWh/yr)",
        min_value=800.0,
        max_value=30000.0,
        key="annual_kwh",
        step=100.0,
    )

    grid_price_eur_kwh = st.number_input(
        "Electricity price (€/kWh)",
        min_value=MIN_TARIFF,
        max_value=MAX_TARIFF,
        key="grid_price_eur_kwh",
        step=0.005,
        format="%.3f",
    )

clean_plz = postal_code.strip()
if not clean_plz:
    st.info("Enter a valid 5-digit German postal code (PLZ) in the sidebar to run the calculation.")
    st.stop()

try:
    bundle = _cached_pipeline_run(
        postal_code=clean_plz,
        roof_type=roof_type,
        direction=direction,
        roof_area_m2=roof_area_m2,
        roof_preset=roof_preset,
        annual_kwh=float(annual_kwh),
        panel_tier="standard",
        grid_price_eur_kwh=float(grid_price_eur_kwh),
    )

    part_a = bundle["part_a"]
    part_b = bundle["part_b"]
    part_c = bundle["part_c"]
    part_d = bundle["part_d"]
    part_e = bundle["part_e"]

    available_tiers = sorted(float(k) for k in part_d["valuations_by_capacity"].keys())
    if not available_tiers:
        available_tiers = [0.0]

    recommended_kwh = float(part_e["recommended_battery_kwh"])
    default_tier = recommended_kwh if recommended_kwh in available_tiers else available_tiers[0]

    with st.sidebar:
        st.divider()
        st.header("2. Hardware Options")
        st.caption(
            f"**Module:** {PANEL_TIERS['standard']['name']} "
            f"({PART_A_CONSTANTS['tilt_slanted_deg']:.0f}° slanted / "
            f"{PART_A_CONSTANTS['tilt_flat_deg']:.0f}° flat)"
        )
        auto_batt = st.checkbox("Use automatic battery recommendation", value=True)
        if auto_batt:
            st.session_state["manual_battery_kwh"] = default_tier
            selected_kwh = default_tier
        else:
            if st.session_state.get("manual_battery_kwh") not in available_tiers:
                st.session_state["manual_battery_kwh"] = default_tier
            selected_kwh = float(
                st.radio(
                    "Battery size (kWh)",
                    options=available_tiers,
                    key="manual_battery_kwh",
                    horizontal=True,
                    format_func=lambda x: f"{x:g} kWh",
                )
            )
        st.divider()
        st.caption(
            "Scope: Unshaded roof, compliant meter cabinet, and standard household load "
            "(excludes EVs and heat pumps)."
        )

    if not part_a.get("pvgis_available", True):
        err_detail = f" (`{part_a['pvgis_error']}`)" if part_a.get("pvgis_error") else ""
        st.warning(
            f"PVGIS yield data could not be loaded{err_detail}. "
            "All PV yield, self-sufficiency, and savings figures below are set to **0**."
        )
        if st.button("Retry PVGIS (Clear Cache)"):
            st.cache_data.clear()
            st.rerun()

    sel_scen = part_c["battery_scenarios"][selected_kwh]
    sel_val = part_d["valuations_by_capacity"][selected_kwh]
    base_case = sel_val["cases"]["base"]

    capex_low, capex_high = sel_val["upfront_cost_eur"]["range"]
    net_yr1_low, net_yr1_high = sel_val["year1_net_cashflow_eur"]["range"]
    pb_low, pb_high = sel_val["simple_payback_years"]["range"]
    prof_low, prof_high = sel_val["net_profit_20yr_eur"]["range"]

    monthly_df = _build_median_monthly_df(part_a, part_b, part_c, selected_kwh)

    st.subheader(f"Results — {part_a.get('location', clean_plz)}")
    st.caption(
        f"Data source: {part_a.get('yield_source', 'PVGIS SARAH-3')} | "
        f"Load model: Single-household BDEW H0 | "
        f"Tariff: €{float(grid_price_eur_kwh):.3f}/kWh | "
        f"Roof: {displayed_area_m2:.0f} m² ({part_a['usable_roof_area_m2']:.1f} m² usable) | "
        f"Load: {float(part_b['annual_consumption_kwh']):,.0f} kWh/yr"
    )

    if auto_batt:
        stop_msg = STOP_CODE_MESSAGES.get(part_e["stop_code"], "")
        if stop_msg:
            st.info(stop_msg)
    else:
        st.info(
            f"Manual override active: showing **{selected_kwh:g} kWh** "
            f"(automatic recommendation: **{recommended_kwh:g} kWh**)."
        )

    # Symmetric 3x2 KPI Card Grid
    r1_c1, r1_c2, r1_c3 = st.columns(3)
    r1_c1.metric(
        "System Size",
        f"{float(part_a['system_size_kwp']):.2f} kWp",
        f"{int(part_a['panel_count'])} panels · {float(part_a['median_annual_yield_kwh']):,.0f} kWh/yr",
        border=True,
    )
    r1_c2.metric(
        "Battery",
        f"{selected_kwh:g} kWh",
        f"Self-sufficiency: {float(sel_scen['median_self_sufficiency_pct']):.0f}%",
        border=True,
    )
    r1_c3.metric(
        "Turnkey Cost (0% VAT)",
        f"€{int(round(base_case['upfront_cost_eur'])):,}",
        f"Range: €{int(round(capex_low)):,} – €{int(round(capex_high)):,}",
        border=True,
    )

    pb_base = base_case["simple_payback_years"]
    pb_label = f"{pb_base:.1f} yrs" if pb_base is not None else ">20 yrs"
    if pb_low is None and pb_high is None:
        pb_range_str = "Range: >20 yrs"
    else:
        pb_low_str = f"{float(pb_low):.1f}" if pb_low is not None else ">20"
        pb_high_str = f"{float(pb_high):.1f}" if pb_high is not None else ">20"
        pb_range_str = f"Range: {pb_low_str} – {pb_high_str} yrs"

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    r2_c1.metric(
        "Simple Payback",
        pb_label,
        pb_range_str,
        border=True,
    )
    r2_c2.metric(
        "Annual Savings (Yr 1)",
        f"€{int(round(base_case['year1_gross_savings_eur'])):,} / yr",
        f"Net after O&M: €{int(round(net_yr1_low)):,} – €{int(round(net_yr1_high)):,} / yr",
        border=True,
    )
    r2_c3.metric(
        "20-Year Net Profit",
        f"€{int(round(base_case['net_profit_20yr_eur'])):,}",
        f"Range: €{int(round(prof_low)):,} – €{int(round(prof_high)):,}",
        border=True,
    )

    st.divider()
    st.subheader("Economics & Battery Sizing")

    g1, g2 = st.columns([1.35, 1.0])

    with g1:
        st.markdown("**20-Year Cumulative Net Cash Flow (Base Estimate, Real €)**")
        cashflow_df = _build_cumulative_cashflow_df(part_a, part_b, part_c, part_d, selected_kwh)
        _render_cumulative_cashflow_chart(cashflow_df, height=300)

    with g2:
        st.markdown(f"**Battery Tiers (★ Recommended: {recommended_kwh:g} kWh)**")
        styled_batt = _build_styled_battery_table(part_c, part_d, recommended_kwh)
        st.dataframe(styled_batt, width="stretch", hide_index=True)

        if part_e.get("step_evaluations"):
            with st.expander("Marginal Payback Step Breakdown"):
                steps_df = _build_marginal_steps_df(part_e["step_evaluations"])
                st.dataframe(steps_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Monthly Energy Flows (Median Weather Year)")

    tab_gen, tab_grid = st.tabs(["PV Generation vs. Load", "Self-Use vs. Grid Import & Export"])

    with tab_gen:
        _render_grouped_month_bar(
            monthly_df,
            ["PV Yield (kWh)", "Household Load (kWh)", "Self-Used Solar (kWh)"],
            height=310,
        )

    with tab_grid:
        _render_grouped_month_bar(
            monthly_df,
            ["Self-Used Solar (kWh)", "Grid Export (kWh)", "Est. Grid Import (kWh)"],
            height=310,
        )

    col_exp, col_dl = st.columns([3.0, 1.0])
    with col_exp:
        with st.expander("Key Engineering & Economic Assumptions"):
            st.markdown(
                f"""
- **Load profile:** Standard single-household BDEW seasonal and day-type hourly weights scaled to your annual kWh
- **Turnkey pricing (0% VAT):** PV base €{PART_D_CONSTANTS['pv_cost_eur_kwp'][1]:,.0f}/kWp (€{PART_D_CONSTANTS['pv_cost_eur_kwp'][0]:,.0f}–€{PART_D_CONSTANTS['pv_cost_eur_kwp'][2]:,.0f}/kWp), LFP battery base €{PART_D_CONSTANTS['battery_cost_eur_kwh'][1]:,.0f}/kWh (€{PART_D_CONSTANTS['battery_cost_eur_kwh'][0]:,.0f}–€{PART_D_CONSTANTS['battery_cost_eur_kwh'][2]:,.0f}/kWh), flat-roof adder +{PART_D_CONSTANTS['flat_roof_adder_frac']*100:.0f}% on PV, compliant meter cabinet assumed (€0 upgrade)
- **PV system losses & aging:** {PART_A_CONSTANTS['system_loss_pct']:.1f}% in PVGIS; annual degradation: {PART_D_CONSTANTS['pv_annual_degradation']*100:.1f}%/yr over {PART_D_CONSTANTS['analysis_years']} years (real today's euros, {PART_D_CONSTANTS['real_discount_rate']*100:.1f}% real discount rate for NPV)
- **Battery dispatch:** {int(PART_C_CONSTANTS['usable_dod']*100)}% usable DoD, {PART_C_CONSTANTS['c_rate_max']}C max power, {PART_C_CONSTANTS['charge_efficiency']*100:.0f}% charge / {PART_C_CONSTANTS['discharge_efficiency']*100:.0f}% discharge efficiency, €{PART_D_CONSTANTS['battery_year10_reserve_eur_kwh']:.0f}/kWh mid-life reserve in Year {PART_D_CONSTANTS['battery_reserve_year']}
- **Annual O&M & marginal sizing:** {PART_D_CONSTANTS['pv_annual_om_frac']*100:.1f}% of initial PV capex/yr; min {PART_E_CONSTANTS['min_pv_kwp_for_battery']:.1f} kWp for storage; standard household marginal payback cap {PART_E_CONSTANTS['standard_household_max_payback_yrs']:.1f} yrs
- **Feed-in tariff:** {PART_D_CONSTANTS['eeg_fit_up_to_10kwp_eur']*100:.2f} ct/kWh up to 10 kWp and {PART_D_CONSTANTS['eeg_fit_10_to_40kwp_eur']*100:.2f} ct/kWh pro-rata above 10 kWp (EEG late 2026)
                """
            )

    with col_dl:
        st.download_button(
            label="Download Cash Flow CSV",
            data=cashflow_df.to_csv().encode("utf-8"),
            file_name=f"solar_check_{clean_plz}_{selected_kwh:g}kwh.csv",
            mime="text/csv",
            width="stretch",
        )

except Exception as exc:
    st.error(f"Error: {exc}")
