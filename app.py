import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from part_a import PART_A_CONSTANTS, run_part_a
from part_b import PART_B_CONSTANTS, run_part_b
from part_c import PART_C_CONSTANTS, run_part_c
from part_d import (
    PART_D_CONSTANTS,
    get_default_grid_price_eur_kwh,
    run_part_d,
)
from part_e import PART_E_CONSTANTS, run_part_e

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

ROOF_PRESETS_M2 = {
    "small": 35.0,
    "standard": 60.0,
    "large": 90.0,
}

PANEL_TIERS = {
    "budget": {"name": "Budget (~410 Wp, ~2.0 m²)"},
    "standard": {"name": "Standard (~440 Wp, ~2.0 m²)"},
    "high_eff": {"name": "High-Efficiency (~470 Wp, ~2.0 m²)"},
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
if "last_plz_for_tariff" not in st.session_state:
    st.session_state["last_plz_for_tariff"] = ""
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
