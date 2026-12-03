# -*- coding: utf-8 -*-
"""Upgraded PV + BESS feasibility engine with explicit engineering assumptions."""

import hashlib
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import pgeocode
import pvlib

logger = logging.getLogger(__name__)

# ==============================================================================
# 1. CONFIGURATION TABLES & EXPLICIT ASSUMPTIONS
# ==============================================================================

CACHE_DIR = Path("./pvgis_cache")
CACHE_DIR.mkdir(exist_ok=True)

PVGIS_START_YEAR = 2023
PVGIS_END_YEAR = 2023
PV_SYSTEM_LOSS_PCT = 10.0  # cabling, inverter, soiling, mismatch (%)

ASSUMPTIONS = {
    "pack_factor_slanted": 0.75,
    "pack_factor_flat": 0.78,            # accounts for tilt ballast & row spacing
    "usable_dod": 0.85,                  # 10% to 95% SoC window
    "max_c_rate": 0.50,                  # charge/discharge C-rate limit (kW / kWh)
    "charge_eff": 0.96,
    "discharge_eff": 0.96,
    "pv_annual_degradation": 0.004,      # 0.4%/yr compound degradation
    "battery_reserve_eur_per_kwh": 140.0,  # mid-life cell/O&M reserve per kWh
    "annual_om_pct_min": 0.005,          # 0.5%/yr of PV capex
    "annual_om_pct_max": 0.012,          # 1.2%/yr of PV capex
    "fixed_meter_fee_eur_mo": 12.0,
    "analysis_years": 20,
}

ROOF_PRESETS_M2 = {
    "small": 35.0,      # Reihenhaus
    "standard": 60.0,   # Einfamilienhaus
    "large": 90.0,      # Large detached / bungalow
}

PANEL_TIERS = {
    "standard": {
        "name": "Standard Value (420 Wp)",
        "panel_wp": 420,
        "panel_area_m2": 2.00,
        "cost_per_kwp": (1050.0, 1300.0),  # EUR/kWp turnkey PV (0% USt)
    },
    "all_black": {
        "name": "All-Black TOPCon (445 Wp)",
        "panel_wp": 445,
        "panel_area_m2": 2.00,
        "cost_per_kwp": (1120.0, 1400.0),
    },
    "premium": {
        "name": "High-Efficiency HJT (475 Wp)",
        "panel_wp": 475,
        "panel_area_m2": 2.00,
        "cost_per_kwp": (1250.0, 1550.0),
    },
}

BATTERY_PRICES_EUR = {
    0: (0.0, 0.0),
    5: (2200.0, 3400.0),
    10: (3500.0, 5200.0),
    15: (4800.0, 6900.0),
}

# State-level German household retail grid price bands (EUR/kWh, low vs. high supplier band)
STATE_GRID_PRICE_BAND_EUR = {
    "Bayern": (0.320, 0.408),
    "Baden-Württemberg": (0.340, 0.423),
    "Berlin": (0.335, 0.429),
    "Brandenburg": (0.315, 0.435),
    "Bremen": (0.320, 0.399),
    "Hamburg": (0.375, 0.451),
    "Hessen": (0.335, 0.420),
    "Mecklenburg-Vorpommern": (0.310, 0.448),
    "Niedersachsen": (0.320, 0.385),
    "Nordrhein-Westfalen": (0.335, 0.430),
    "Rheinland-Pfalz": (0.340, 0.425),
    "Saarland": (0.340, 0.446),
    "Sachsen": (0.325, 0.380),
    "Sachsen-Anhalt": (0.320, 0.385),
    "Schleswig-Holstein": (0.330, 0.398),
    "Thüringen": (0.320, 0.450),
}
DEFAULT_GRID_PRICE_BAND_EUR = (0.334, 0.413)

# Statutory EEG partial feed-in tariff tiers (Aug 2026 - Jan 2027 commissioning window)
EEG_RATE_UP_TO_10KWP = 0.0770  # 7.70 ct/kWh
EEG_RATE_10_TO_40KWP = 0.0666  # 6.66 ct/kWh pro-rata above 10 kWp


# ==============================================================================
# 2. LOCATION RESOLUTION
# ==============================================================================

def resolve_location(postal_code: str, country: str = "DE") -> dict:
    code = str(postal_code).strip()
    if not code:
        raise ValueError("Postal code cannot be empty.")
    nomi = pgeocode.Nominatim(country.lower())
    loc = nomi.query_postal_code(code)
    if pd.isna(loc.latitude) or pd.isna(loc.longitude):
        raise ValueError(f"Could not resolve postal code '{postal_code}' in '{country}'.")
    return {
        "postal_code": code,
        "country": country.upper(),
        "place": str(loc.place_name),
        "state": str(loc.state_name),
        "lat": float(loc.latitude),
        "lon": float(loc.longitude),
    }


def get_state_grid_band(state_name: str) -> tuple[float, float]:
    """Matches German state name (including common English/ASCII spellings) to price band."""
    if state_name in STATE_GRID_PRICE_BAND_EUR:
        return STATE_GRID_PRICE_BAND_EUR[state_name]

    normalized = state_name.strip().lower()
    alias_map = {
        "bavaria": "Bayern",
        "baden-wuerttemberg": "Baden-Württemberg",
        "lower saxony": "Niedersachsen",
        "north rhine-westphalia": "Nordrhein-Westfalen",
        "rhineland-palatinate": "Rheinland-Pfalz",
        "saxony": "Sachsen",
        "saxony-anhalt": "Sachsen-Anhalt",
        "thuringia": "Thüringen",
    }
    matched_state = alias_map.get(normalized)
    if matched_state and matched_state in STATE_GRID_PRICE_BAND_EUR:
        return STATE_GRID_PRICE_BAND_EUR[matched_state]

    return DEFAULT_GRID_PRICE_BAND_EUR


# ==============================================================================
# 3. CACHED PVGIS 8,760-HOUR SOLAR YIELD (1 kWp REFERENCE)
# ==============================================================================

def _align_to_8760_local_hours(series_kw: pd.Series, tz_name: str = "Europe/Berlin") -> np.ndarray:
    """Converts UTC-indexed hourly data to local time and aligns to a clean 8,760-hour year."""
    idx = pd.to_datetime(series_kw.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    local_series = pd.Series(series_kw.to_numpy(dtype=float), index=idx).tz_convert(tz_name)

    non_leap = local_series[~((local_series.index.month == 2) & (local_series.index.day == 29))]
    values = non_leap.to_numpy(dtype=float)
    if len(values) >= 8760:
        return np.clip(values[:8760], 0.0, None)
    padded = np.zeros(8760, dtype=float)
    padded[: len(values)] = np.clip(values, 0.0, None)
    return padded


def fetch_unit_pv_profile(lat: float, lon: float, roof_type: str, direction: str) -> tuple[np.ndarray, str, bool]:
    """
    Returns (8760-element kW per 1 kWp AC output array, status_label, pvgis_available).
    Caches PVGIS results on disk by rounded coordinates, orientation, and PVGIS parameters.
    """
    if roof_type == "flat":
        orientations = [(12.0, 90.0), (12.0, 270.0)]
    elif direction == "south":
        orientations = [(35.0, 180.0)]
    elif direction == "east_west":
        orientations = [(35.0, 90.0), (35.0, 270.0)]
    elif direction == "north":
        orientations = [(35.0, 0.0)]
    else:
        raise ValueError(f"Invalid roof_type='{roof_type}' or direction='{direction}'.")

    cache_key = (
        f"v2|{round(lat, 2)}|{round(lon, 2)}|{roof_type}|{direction}|"
        f"{PVGIS_START_YEAR}-{PVGIS_END_YEAR}|loss={PV_SYSTEM_LOSS_PCT}"
    )
    cache_hash = hashlib.md5(cache_key.encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"pv_{cache_hash}.npy"

    if cache_file.exists():
        return np.load(cache_file), f"PVGIS ({PVGIS_START_YEAR}, cached)", True

    try:
        hourly_curves = []
        for tilt, azimuth in orientations:
            data, _ = pvlib.iotools.get_pvgis_hourly(
                latitude=lat,
                longitude=lon,
                start=PVGIS_START_YEAR,
                end=PVGIS_END_YEAR,
                surface_tilt=tilt,
                surface_azimuth=azimuth,
                pvcalculation=True,
                peakpower=1.0,
                loss=PV_SYSTEM_LOSS_PCT,
                components=False,
            )
            aligned_kw = _align_to_8760_local_hours(data["P"] / 1000.0)
            hourly_curves.append(aligned_kw)

        profile = np.mean(hourly_curves, axis=0)
        np.save(cache_file, profile)
        return profile, f"PVGIS ({PVGIS_START_YEAR})", True
    except Exception as exc:
        logger.warning("PVGIS is currently unavailable: %s", exc)
        return np.zeros(8760, dtype=float), "PVGIS is not working (unavailable)", False


# ==============================================================================
# 4. 8,760-HOUR RESIDENTIAL LOAD PROFILE
# ==============================================================================

def resolve_annual_kwh(
    annual_kwh: float | None,
    monthly_bill_eur: float | None,
    household_people: int,
    grid_mid_eur: float,
) -> float:
    if annual_kwh is not None:
        return max(800.0, float(annual_kwh))
    if monthly_bill_eur is not None:
        net_energy_spend = max(0.0, (float(monthly_bill_eur) - ASSUMPTIONS["fixed_meter_fee_eur_mo"]) * 12.0)
        return max(1200.0, net_energy_spend / max(grid_mid_eur, 0.20))
    people_map = {1: 1800.0, 2: 2700.0, 3: 3500.0, 4: 3800.0, 5: 4500.0}
    return people_map.get(min(max(int(household_people), 1), 5), 3800.0)


def build_hourly_load(
    annual_kwh: float,
    daytime_home: bool = False,
    has_ev: bool = False,
    has_heat_pump: bool = False,
) -> np.ndarray:
    """Generates an 8,760-hour German residential electricity demand curve (kWh/h)."""
    hours = np.arange(8760)
    day_of_year = hours // 24
    hour_of_day = hours % 24
    day_of_week = (hours // 24) % 7

    seasonal = 1.0 + 0.18 * np.cos(2 * np.pi * (day_of_year - 15) / 365.0)
    morning_peak = np.exp(-0.5 * ((hour_of_day - 8.0) / 1.8) ** 2)
    evening_peak = np.exp(-0.5 * ((hour_of_day - 19.5) / 2.3) ** 2)
    midday_boost = 0.45 if daytime_home else 0.12
    weekend_boost = np.where(day_of_week >= 5, 0.15, 0.0)

    base_shape = (0.28 + 0.55 * morning_peak + 0.95 * evening_peak + midday_boost + weekend_boost) * seasonal
    load_kw = base_shape * (annual_kwh / base_shape.sum())

    if has_ev:
        peak_hr = 15.5 if daytime_home else 18.0
        ev_window = np.exp(-0.5 * ((hour_of_day - peak_hr) / 2.3) ** 2)
        load_kw += ev_window * (2800.0 / ev_window.sum())

    if has_heat_pump:
        winter_weight = np.maximum(0.0, np.cos(2 * np.pi * (day_of_year - 15) / 365.0)) ** 1.5
        hp_daily = 0.7 + 0.3 * np.exp(-0.5 * ((hour_of_day - 14.0) / 4.0) ** 2)
        hp_shape = winter_weight * hp_daily
        load_kw += hp_shape * (3500.0 / hp_shape.sum())

    return load_kw


# ==============================================================================
# 5. 8,760-HOUR BATTERY SIMULATION & AUTOMATIC BATTERY RECOMMENDATION
# ==============================================================================

def simulate_energy_flow(pv_kw: np.ndarray, load_kw: np.ndarray, battery_kwh: float) -> dict:
    usable_cap = max(0.0, float(battery_kwh)) * ASSUMPTIONS["usable_dod"]
    max_power = max(0.0, float(battery_kwh)) * ASSUMPTIONS["max_c_rate"]
    eta_c = ASSUMPTIONS["charge_eff"]
    eta_d = ASSUMPTIONS["discharge_eff"]

    initial_soc = usable_cap * 0.30
    soc = initial_soc
    direct_self_use = 0.0
    batt_discharge_total = 0.0
    grid_export = 0.0

    hourly_self_used = np.zeros_like(pv_kw, dtype=float)
    hourly_export = np.zeros_like(pv_kw, dtype=float)
    hourly_grid_import = np.zeros_like(load_kw, dtype=float)
    hourly_soc_kwh = np.zeros_like(pv_kw, dtype=float)

    for idx, (pv, load) in enumerate(zip(pv_kw, load_kw)):
        direct = min(pv, load)
        direct_self_use += direct
        surplus = pv - direct
        deficit = load - direct

        charged_this_hr = 0.0
        discharged_this_hr = 0.0

        if surplus > 0.0 and usable_cap > 0.0:
            charge_in = min(surplus, max_power, max(0.0, (usable_cap - soc) / eta_c))
            soc += charge_in * eta_c
            charged_this_hr = charge_in
            exported_this_hr = surplus - charge_in
            grid_export += exported_this_hr
        else:
            exported_this_hr = surplus
            grid_export += exported_this_hr

        if deficit > 0.0 and usable_cap > 0.0:
            discharge_out = min(deficit, max_power, max(0.0, soc * eta_d))
            soc -= discharge_out / eta_d
            discharged_this_hr = discharge_out
            batt_discharge_total += discharge_out
            imported_this_hr = max(0.0, deficit - discharge_out)
        else:
            imported_this_hr = deficit

        hourly_self_used[idx] = direct + discharged_this_hr
        hourly_export[idx] = exported_this_hr
        hourly_grid_import[idx] = imported_this_hr
        hourly_soc_kwh[idx] = soc

    net_stored_kwh = max(0.0, (soc - initial_soc) * eta_d)
    total_pv = float(pv_kw.sum())
    total_load = float(load_kw.sum())
    total_self_use = direct_self_use + batt_discharge_total + net_stored_kwh

    return {
        "total_pv_kwh": total_pv,
        "total_load_kwh": total_load,
        "self_used_kwh": total_self_use,
        "exported_kwh": float(grid_export),
        "imported_kwh": float(hourly_grid_import.sum()),
        "self_sufficiency_pct": (total_self_use / max(total_load, 1e-6)) * 100.0,
        "hourly_self_used_kw": hourly_self_used,
        "hourly_export_kw": hourly_export,
        "hourly_grid_import_kw": hourly_grid_import,
        "hourly_soc_kwh": hourly_soc_kwh,
    }


def calculate_eeg_revenue(exported_kwh: float, system_kwp: float) -> float:
    if system_kwp <= 10.0:
        avg_rate = EEG_RATE_UP_TO_10KWP
    else:
        capped_kwp = min(system_kwp, 40.0)
        avg_rate = (
            10.0 * EEG_RATE_UP_TO_10KWP + max(0.0, capped_kwp - 10.0) * EEG_RATE_10_TO_40KWP
        ) / max(system_kwp, 1e-6)
    return exported_kwh * avg_rate


def _evaluate_battery_option(
    pv_kw: np.ndarray,
    load_kw: np.ndarray,
    exact_kwp: float,
    battery_kwh: int,
    grid_low: float,
    grid_high: float,
    flat_surcharge_low: float,
    flat_surcharge_high: float,
    fuse_box_low: float,
    fuse_box_high: float,
    cost_per_kwp_band: tuple[float, float],
) -> dict:
    flow = simulate_energy_flow(pv_kw, load_kw, float(battery_kwh))
    batt_low, batt_high = BATTERY_PRICES_EUR[battery_kwh]

    pv_capex_low = exact_kwp * cost_per_kwp_band[0] * flat_surcharge_low
    pv_capex_high = exact_kwp * cost_per_kwp_band[1] * flat_surcharge_high

    cost_low = pv_capex_low + batt_low + fuse_box_low
    cost_high = pv_capex_high + batt_high + fuse_box_high

    eeg_income = calculate_eeg_revenue(flow["exported_kwh"], exact_kwp)
    gross_savings_low = (flow["self_used_kwh"] * grid_low) + eeg_income
    gross_savings_high = (flow["self_used_kwh"] * grid_high) + eeg_income

    om_low = pv_capex_low * ASSUMPTIONS["annual_om_pct_min"]
    om_high = pv_capex_high * ASSUMPTIONS["annual_om_pct_max"]
    net_yr1_low = max(1.0, gross_savings_low - om_high)
    net_yr1_high = max(1.0, gross_savings_high - om_low)

    payback_fast = cost_low / net_yr1_high
    payback_slow = cost_high / net_yr1_low

    years = ASSUMPTIONS["analysis_years"]
    deg = ASSUMPTIONS["pv_annual_degradation"]
    deg_factor = (1.0 - (1.0 - deg) ** years) / max(deg, 1e-6)
    batt_reserve = battery_kwh * ASSUMPTIONS["battery_reserve_eur_per_kwh"]

    cum_savings_low = (gross_savings_low * (deg_factor / years)) - (om_high * years) - batt_reserve
    cum_savings_high = (gross_savings_high * (deg_factor / years)) - (om_low * years) - batt_reserve

    profit_20yr_low = cum_savings_low - cost_high
    profit_20yr_high = cum_savings_high - cost_low

    raw_cost_mid = (cost_low + cost_high) / 2.0
    raw_savings_mid = (net_yr1_low + net_yr1_high) / 2.0

    return {
        "battery_kwh": battery_kwh,
        "annual_yield_kwh": int(round(flow["total_pv_kwh"])),
        "self_sufficiency_pct": round(flow["self_sufficiency_pct"]),
        "turnkey_cost_eur": (int(round(cost_low, -2)), int(round(cost_high, -2))),
        "annual_savings_eur": (int(round(net_yr1_low)), int(round(net_yr1_high))),
        "payback_years": (round(payback_fast, 1), round(payback_slow, 1)),
        "profit_20yr_eur": (int(round(profit_20yr_low, -2)), int(round(profit_20yr_high, -2))),
        "_raw_cost_mid": raw_cost_mid,
        "_raw_savings_mid": raw_savings_mid,
        "_flow": flow,
    }


def recommend_battery_size(
    candidates: list[dict],
    exact_kwp: float,
    daytime_home: bool,
    has_ev: bool,
    has_heat_pump: bool,
) -> tuple[int, str]:
    base = next(c for c in candidates if c["battery_kwh"] == 0)

    if exact_kwp < 3.5:
        return (
            0,
            "Recommended: No Battery (0 kWh) — system size is small, so skipping storage keeps upfront cost low and payback fastest.",
        )

    best_kwh = 0
    best_reason = "Recommended: No Battery (0 kWh) — solar-only gives the fastest payback for your usage pattern."
    max_allowed_payback = 10.0 if (has_heat_pump or daytime_home) else 11.5

    for cand in candidates:
        b_kwh = cand["battery_kwh"]
        if b_kwh == 0:
            continue

        extra_cost = cand["_raw_cost_mid"] - base["_raw_cost_mid"]
        extra_annual_savings = cand["_raw_savings_mid"] - base["_raw_savings_mid"]
        if extra_annual_savings <= 10.0 or extra_cost <= 0.0:
            continue

        marginal_payback = extra_cost / extra_annual_savings
        if marginal_payback <= max_allowed_payback:
            best_kwh = b_kwh
            if has_ev and b_kwh >= 10:
                best_reason = (
                    f"Recommended: {b_kwh} kWh Battery — shifts daytime PV surplus toward evening household and EV loads "
                    f"(~{cand['self_sufficiency_pct']}% self-sufficiency; marginal storage payback ~{marginal_payback:.1f} yrs)."
                )
            elif has_heat_pump:
                best_reason = (
                    f"Recommended: {b_kwh} kWh Battery — buffers shoulder-season PV surplus while keeping marginal storage payback "
                    f"within threshold (~{marginal_payback:.1f} yrs; ~{cand['self_sufficiency_pct']}% self-sufficiency)."
                )
            else:
                best_reason = (
                    f"Recommended: {b_kwh} kWh Battery — raises self-sufficiency from {base['self_sufficiency_pct']}% "
                    f"to ~{cand['self_sufficiency_pct']}% with a marginal storage payback of ~{marginal_payback:.1f} yrs."
                )

    return best_kwh, best_reason


def build_monthly_summary_df(pv_kw: np.ndarray, load_kw: np.ndarray, flow: dict) -> pd.DataFrame:
    """Aggregates 8,760-hour PV, load, self-use, and export into 12 calendar months."""
    idx = pd.date_range("2023-01-01", periods=8760, freq="h")
    df = pd.DataFrame(
        {
            "PV Yield (kWh)": pv_kw,
            "Household Load (kWh)": load_kw,
            "Self-Used Solar (kWh)": flow["hourly_self_used_kw"],
            "Grid Export (kWh)": flow["hourly_export_kw"],
        },
        index=idx,
    )
    monthly = df.resample("ME").sum()
    monthly.index = monthly.index.strftime("%b")
    monthly.index.name = "Month"
    return monthly.round(1)


# ==============================================================================
# 6. FULL CONFIGURATOR ENTRY POINT
# ==============================================================================

def run_feasibility_configurator(
    postal_code: str,
    country: str = "DE",
    roof_type: str = "slanted",
    direction: str = "south",
    roof_area_m2: float | None = None,
    roof_preset: str = "standard",
    annual_kwh: float | None = None,
    monthly_bill_eur: float | None = None,
    household_people: int = 3,
    daytime_home: bool = False,
    has_ev: bool = False,
    has_heat_pump: bool = False,
    panel_tier: str = "all_black",
    battery_kwh: int | None = None,
    old_fuse_box: bool = False,
) -> dict:
    loc = resolve_location(postal_code, country)
    grid_low, grid_high = get_state_grid_band(loc["state"])
    grid_mid = (grid_low + grid_high) / 2.0

    unit_pv, yield_source, pvgis_available = fetch_unit_pv_profile(
        loc["lat"], loc["lon"], roof_type, direction
    )

    area_m2 = float(roof_area_m2) if roof_area_m2 is not None else ROOF_PRESETS_M2[roof_preset]
    pack_factor = ASSUMPTIONS["pack_factor_flat"] if roof_type == "flat" else ASSUMPTIONS["pack_factor_slanted"]
    tier = PANEL_TIERS[panel_tier]

    panel_count = max(1, int((area_m2 * pack_factor) // tier["panel_area_m2"]))
    exact_kwp = round((panel_count * tier["panel_wp"]) / 1000.0, 2)

    total_annual_kwh = resolve_annual_kwh(annual_kwh, monthly_bill_eur, household_people, grid_mid)
    pv_kw = unit_pv * exact_kwp
    load_kw = build_hourly_load(total_annual_kwh, daytime_home, has_ev, has_heat_pump)

    flat_surcharge_low, flat_surcharge_high = (1.12, 1.22) if roof_type == "flat" else (1.0, 1.0)
    fuse_box_low, fuse_box_high = (1500.0, 3200.0) if old_fuse_box else (0.0, 0.0)

    candidates = [
        _evaluate_battery_option(
            pv_kw=pv_kw,
            load_kw=load_kw,
            exact_kwp=exact_kwp,
            battery_kwh=b_size,
            grid_low=grid_low,
            grid_high=grid_high,
            flat_surcharge_low=flat_surcharge_low,
            flat_surcharge_high=flat_surcharge_high,
            fuse_box_low=fuse_box_low,
            fuse_box_high=fuse_box_high,
            cost_per_kwp_band=tier["cost_per_kwp"],
        )
        for b_size in (0, 5, 10, 15)
    ]

    recommended_kwh, recommendation_reason = recommend_battery_size(
        candidates=candidates,
        exact_kwp=exact_kwp,
        daytime_home=daytime_home,
        has_ev=has_ev,
        has_heat_pump=has_heat_pump,
    )

    selected_kwh = recommended_kwh if battery_kwh is None else int(battery_kwh)
    selected = next((c for c in candidates if c["battery_kwh"] == selected_kwh), candidates[0])
    monthly_df = build_monthly_summary_df(pv_kw, load_kw, selected["_flow"])

    clean_options = {
        c["battery_kwh"]: {k: v for k, v in c.items() if not k.startswith("_")}
        for c in candidates
    }

    return {
        "location": f"{loc['place']}, {loc['state']} ({loc['postal_code']})",
        "yield_source": yield_source,
        "pvgis_available": pvgis_available,
        "state_grid_price_ct_kwh": (round(grid_low * 100, 1), round(grid_high * 100, 1)),
        "panel_tier": tier["name"],
        "panel_count": panel_count,
        "system_size_kwp": exact_kwp,
        "recommended_battery_kwh": recommended_kwh,
        "recommendation_reason": recommendation_reason,
        "selected_battery_kwh": selected_kwh,
        "annual_yield_kwh": selected["annual_yield_kwh"],
        "self_sufficiency_pct": selected["self_sufficiency_pct"],
        "turnkey_cost_eur": selected["turnkey_cost_eur"],
        "annual_savings_eur": selected["annual_savings_eur"],
        "payback_years": selected["payback_years"],
        "profit_20yr_eur": selected["profit_20yr_eur"],
        "all_battery_options": clean_options,
        "monthly_summary": monthly_df,
        "hourly_pv_kw": pv_kw,
        "hourly_load_kw": load_kw,
        "hourly_soc_kwh": selected["_flow"]["hourly_soc_kwh"],
        "assumptions": ASSUMPTIONS,
    }
