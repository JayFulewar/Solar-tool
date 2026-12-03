import altair as alt
import pandas as pd
import streamlit as st
from engine import PANEL_TIERS, ROOF_PRESETS_M2, run_feasibility_configurator

st.set_page_config(page_title="Solar Check", page_icon="☀️", layout="wide")
st.title("☀️ Solar & Battery Check for Your Home")

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASON_ORDER = ["Winter", "Transition", "Summer"]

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


def _ordered_monthly_df(monthly_df: pd.DataFrame) -> pd.DataFrame:
    df = monthly_df.copy()
    if isinstance(df.index, pd.DatetimeIndex):
        df.index = df.index.strftime("%b")
    df = df.reindex([m for m in MONTH_ORDER if m in df.index])
    df.index = df.index.astype(str)
    df.index.name = "Month"
    return df


def _render_grouped_bar(
    df: pd.DataFrame,
    index_col: str,
    columns: list[str],
    y_title: str = "Energy (kWh)",
    height: int = 300,
) -> None:
    plot_df = df[columns].reset_index()
    melted = plot_df.melt(id_vars=index_col, var_name="Series", value_name="Value")
    chart = (
        alt.Chart(melted)
        .mark_bar()
        .encode(
            x=alt.X(f"{index_col}:N", sort=None, title=index_col),
            y=alt.Y("Value:Q", title=y_title),
            color=alt.Color("Series:N", title=""),
            xOffset="Series:N",
            tooltip=[index_col, "Series", alt.Tooltip("Value:Q", format=",.1f")],
        )
        .properties(height=height)
    )
    st.altair_chart(chart, width="stretch")


def _render_battery_tradeoff_chart(options: dict, recommended_kwh: int, height: int = 300) -> None:
    rows = []
    for b_kwh, opt in sorted(options.items()):
        label = f"{b_kwh} kWh ★" if b_kwh == recommended_kwh else f"{b_kwh} kWh"
        rows.append(
            {
                "Battery": label,
                "Self-Sufficiency (%)": float(opt["self_sufficiency_pct"]),
                "20-Yr Profit Midpoint (€)": round(sum(opt["profit_20yr_eur"]) / 2.0),
            }
        )
    tradeoff_df = pd.DataFrame(rows)
    melted = tradeoff_df.melt(id_vars="Battery", var_name="Metric", value_name="Amount")
    chart = (
        alt.Chart(melted)
        .mark_bar()
        .encode(
            x=alt.X("Battery:N", sort=None, title="Battery Option"),
            y=alt.Y("Amount:Q", title="Value (% or €)"),
            color=alt.Color("Metric:N", title=""),
            xOffset="Metric:N",
            tooltip=["Battery", "Metric", alt.Tooltip("Amount:Q", format=",.1f")],
        )
        .properties(height=height)
    )
    st.altair_chart(chart, width="stretch")


def _build_cumulative_cashflow_df(res: dict) -> pd.DataFrame:
    years = int(res["assumptions"]["analysis_years"])
    deg = float(res["assumptions"]["pv_annual_degradation"])
    deg_factor = (1.0 - (1.0 - deg) ** years) / max(deg, 1e-6)
    avg_deg_mult = deg_factor / years

    batt_reserve = res["selected_battery_kwh"] * float(res["assumptions"]["battery_reserve_eur_per_kwh"])

    capex_mid = sum(res["turnkey_cost_eur"]) / 2.0
    yr1_sav_mid = sum(res["annual_savings_eur"]) / 2.0

    pv_only_opt = res["all_battery_options"].get(0, res)
    pv_only_capex_mid = sum(pv_only_opt["turnkey_cost_eur"]) / 2.0
    pv_only_yr1_sav_mid = sum(pv_only_opt["annual_savings_eur"]) / 2.0

    rows = []
    cum_selected = -capex_mid
    cum_pv_only = -pv_only_capex_mid

    for yr in range(0, years + 1):
        if yr > 0:
            cum_selected += yr1_sav_mid * avg_deg_mult
            cum_pv_only += pv_only_yr1_sav_mid * avg_deg_mult
            if yr == years // 2 and res["selected_battery_kwh"] > 0:
                cum_selected -= batt_reserve

        rows.append(
            {
                "Year": yr,
                "Selected Config (€)": round(cum_selected),
                "PV Only (0 kWh) (€)": round(cum_pv_only),
            }
        )

    return pd.DataFrame(rows).set_index("Year")


def _build_styled_battery_table(options: dict, recommended_kwh: int):
    rows = []
    for b_kwh, opt in options.items():
        is_rec = b_kwh == recommended_kwh
        label = f"{b_kwh} kWh ★" if is_rec else f"{b_kwh} kWh"
        rows.append(
            {
                "_kwh": b_kwh,
                "Battery": label,
                "Self-Sufficiency (%)": float(opt["self_sufficiency_pct"]),
                "Payback Midpoint (yrs)": round(sum(opt["payback_years"]) / 2.0, 1),
                "20-Yr Profit Midpoint (€)": round(sum(opt["profit_20yr_eur"]) / 2.0),
            }
        )

    df = pd.DataFrame(rows)
    rec_mask = df["_kwh"] == recommended_kwh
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
            "Payback Midpoint (yrs)": "{:.1f}",
            "20-Yr Profit Midpoint (€)": "€{:,.0f}",
        }
    )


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
    monthly_df = _ordered_monthly_df(res["monthly_summary"])
    seasonal_df = res["seasonal_summary"].reindex([s for s in SEASON_ORDER if s in res["seasonal_summary"].index])
    seasonal_df.index.name = "Season"

    st.divider()
    st.subheader(f"Results — {res['location']}")
    st.caption(
        f"Data source: {res['yield_source']} | Load model: BDEW H0-style seasonal & day-type | "
        f"State grid tariff band: {res['state_grid_price_ct_kwh'][0]}–{res['state_grid_price_ct_kwh'][1]} ct/kWh | "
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
            _render_grouped_bar(
                monthly_df,
                index_col="Month",
                columns=["PV Yield (kWh)", "Household Load (kWh)", "Self-Used Solar (kWh)"],
                y_title="Energy (kWh)",
                height=300,
            )

        with g2:
            st.markdown(f"**Battery Sizing Comparison (★ Recommended: {res['recommended_battery_kwh']} kWh)**")
            styled_batt = _build_styled_battery_table(
                res["all_battery_options"], res["recommended_battery_kwh"]
            )
            st.dataframe(styled_batt, width="stretch", hide_index=True, height=210)

        st.divider()
        s1, s2 = st.columns(2)

        with s1:
            st.markdown("**Seasonal Energy & Battery Contribution (kWh)**")
            _render_grouped_bar(
                seasonal_df,
                index_col="Season",
                columns=[
                    "PV Yield (kWh)",
                    "Direct Self-Use (kWh)",
                    "Battery Self-Use (kWh)",
                    "Grid Export (kWh)",
                    "Grid Import (kWh)",
                ],
                y_title="Energy (kWh)",
                height=300,
            )

        with s2:
            st.markdown("**Battery Sizing Trade-Off: Self-Sufficiency vs. 20-Yr Profit**")
            _render_battery_tradeoff_chart(
                res["all_battery_options"], res["recommended_battery_kwh"], height=300
            )

        st.divider()
        st.markdown("**20-Year Cumulative Net Cash Flow (Midpoint Estimate)**")
        cashflow_df = _build_cumulative_cashflow_df(res)
        st.line_chart(cashflow_df, height=300)

        monthly_grid_df = pd.DataFrame(
            {
                "Self-Used Solar (kWh)": monthly_df["Self-Used Solar (kWh)"],
                "Grid Export (kWh)": monthly_df["Grid Export (kWh)"],
                "Est. Grid Import (kWh)": (
                    monthly_df["Household Load (kWh)"] - monthly_df["Self-Used Solar (kWh)"]
                ).clip(lower=0.0),
            },
            index=monthly_df.index,
        )
        monthly_grid_df.index.name = "Month"
        st.markdown("**Monthly Self-Use vs. Grid Export & Grid Import (kWh)**")
        _render_grouped_bar(
            monthly_grid_df,
            index_col="Month",
            columns=["Self-Used Solar (kWh)", "Grid Export (kWh)", "Est. Grid Import (kWh)"],
            y_title="Energy (kWh)",
            height=300,
        )

    with st.expander("Key Engineering & Economic Assumptions"):
        assump = res["assumptions"]
        st.markdown(
            f"""
- **Load profile:** BDEW H0-style seasonal (`Winter` / `Transition` / `Summer`) and day-type (`workday` / `saturday` / `sunday`) hourly weights normalized to your annual kWh, plus optional EV and heat-pump loads
- **Packing factors:** {int(assump['pack_factor_slanted']*100)}% (slanted roof), {int(assump['pack_factor_flat']*100)}% (flat roof)
- **PV system losses:** 10.0% in PVGIS; annual degradation: {assump['pv_annual_degradation']*100:.1f}%/yr over {assump['analysis_years']} years
- **Battery dispatch:** {int(assump['usable_dod']*100)}% usable DoD, {assump['max_c_rate']}C max power, {assump['charge_eff']*100:.0f}% charge / {assump['discharge_eff']*100:.0f}% discharge efficiency, €{assump['battery_reserve_eur_per_kwh']:.0f}/kWh mid-life reserve (conservative bound)
- **Annual O&M:** {assump['annual_om_pct_min']*100:.1f}%–{assump['annual_om_pct_max']*100:.1f}% of PV capex per year
- **Feed-in tariff:** 7.70 ct/kWh up to 10 kWp and 6.66 ct/kWh pro-rata for 10–40 kWp (EEG 2023 surplus rates, 1 Aug – 31 Dec 2026)
            """
        )

except Exception as exc:
    st.error(f"Error: {exc}")
    
