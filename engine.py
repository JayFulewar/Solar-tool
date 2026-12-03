# -*- coding: utf-8 -*-
"""PV + BESS feasibility engine with explicit engineering assumptions."""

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
VALID_BATTERY_SIZES_KWH = (0, 5, 10, 15)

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
    "min_inferred_annual_kwh": 1200.0,
    "analysis_years": 20,
    "reference_base_kwh": 3500.0,
    "nominal_ev_kwh": 2800.0,
    "nominal_heating_kwh": 3500.0,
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

EEG_RATE_UP_TO_10KWP = 0.0770  # 7.70 ct/kWh
EEG_RATE_10_TO_40KWP = 0.0666  # 6.66 ct/kWh pro-rata above 10 kWp

BDEW_H0_HOURLY_WEIGHTS = {
    "workday": np.array([
        0.52, 0.44, 0.40, 0.39, 0.42, 0.56, 0.88, 1.18,
        1.08, 0.96, 0.92, 0.98, 1.12, 1.04, 0.98, 1.02,
        1.14, 1.34, 1.56, 1.62, 1.48, 1.22, 0.92, 0.68,
    ], dtype=float),
    "saturday": np.array([
        0.56, 0.47, 0.42, 0.40, 0.41, 0.48, 0.64, 0.86,
        1.12, 1.28, 1.34, 1.32, 1.28, 1.20, 1.14, 1.12,
        1.18, 1.30, 1.44, 1.48, 1.36, 1.16, 0.92, 0.70,
    ], dtype=float),
    "sunday": np.array([
        0.58, 0.48, 0.43, 0.40, 0.41, 0.46, 0.58, 0.78,
        1.04, 1.24, 1.36, 1.38, 1.32, 1.22, 1.14, 1.12,
        1.18, 1.32, 1.46, 1.50, 1.38, 1.16, 0.90, 0.68,
    ], dtype=float),
}

BDEW_SEASON_FACTORS = {
    "winter": 1.22,
    "transition": 1.00,
    "summer": 0.78,
}

_NOMINATIM_CACHE: dict[str, pgeocode.Nominatim] = {}


# ==============================================================================
# 2. LOCATION RESOLUTION
# ==============================================================================

def _get_nominatim(country: str) -> pgeocode.Nominatim:
    code = country.lower()
    if code not in _NOMINATIM_CACHE:
        _NOMINATIM_CACHE[code] = pgeocode.Nominatim(code)
    return _NOMINATIM_CACHE[code]


def _clean_geo_text(value: object, fallback: str) -> str:
    if value is None or pd.isna(value):
        return fallback
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return fallback
    return text


def resolve_location(postal_code: str, country: str = "DE") -> dict:
    code = str(postal_code).strip()
    if not code:
        raise ValueError("Postal code cannot be empty.")
    nomi = _get_nominatim(country)
    loc = nomi.query_postal_code(code)
    if pd.isna(loc.latitude) or pd.isna(loc.longitude):
        raise ValueError(f"Could not resolve postal code '{code}' in '{country}'.")
    return {
        "postal_code": code,
        "country": country.upper(),
        "place": _clean_geo_text(loc.place_name, "Unknown location"),
        "state": _clean_geo_text(loc.state_name, country.upper()),
        "lat": float(loc.latitude),
        "lon": float(loc.longitude),
    }


def get_state_grid_band(state_name: str) -> tuple[float, float]:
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

def _align_to_8760_hours(series_kw: pd.Series) -> np.ndarray:
    """Aligns hourly PVGIS output onto a clean 8,760-hour non-leap sequence."""
    idx = pd.to_datetime(series_kw.index)
    s = pd.Series(series_kw.to_numpy(dtype=float), index=idx)
    s = s[~((s.index.month == 2) & (s.index.day == 29))]
    values = np.clip(s.to_numpy(dtype=float), 0.0, None)
    if len(values) >= 8760:
        return values[:8760]
    padded = np.zeros(8760, dtype=float)
    padded[: len(values)] = values
    return padded


def fetch_unit_pv_profile(lat: float, lon: float, roof_type: str, direction: str) -> tuple[np.ndarray, str, bool]:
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
        f"v4|{round(lat, 2)}|{round(lon, 2)}|{roof_type}|{direction}|"
        f"{PVGIS_START_YEAR}-{PVGIS_END_YEAR}|loss={PV_SYSTEM_LOSS_PCT}"
    )
    cache_hash = hashlib.md5(cache_key.encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"pv_{cache_hash}.npy"

    if cache_file.exists():
        try:
            loaded = np.load(cache_file)
            if loaded.shape == (8760,):
                return loaded, f"PVGIS ({PVGIS_START_YEAR}, cached)", True
        except Exception as exc:
            logger.warning("Corrupt PVGIS cache file %s ignored: %s", cache_file, exc)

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
            aligned_kw = _align_to_8760_hours(data["P"] / 1000.0)
            hourly_curves.append(aligned_kw)

        profile = np.mean(hourly_curves, axis=0)
        np.save(cache_file, profile)
        return profile, f"PVGIS ({PVGIS_START_YEAR})", True
    except Exception as exc:
        logger.warning("PVGIS is currently unavailable: %s", exc)
        return np.zeros(8760, dtype=float), "PVGIS is not working (unavailable)", False


# ==============================================================================
# 4. 8,760-HOUR BDEW H0-STYLE RESIDENTIAL LOAD PROFILE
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
        return max(ASSUMPTIONS["min_inferred_annual_kwh"], net_energy_spend / max(grid_mid_eur, 0.20))
    people_map = {1: 1800.0, 2: 2700.0, 3: 3500.0, 4: 3800.0, 5: 4500.0}
    return people_map.get(min(max(int(household_people), 1), 5), 3800.0)


def _bdew_season_for_day_of_year(day_of_year: np.ndarray) -> np.ndarray:
    """Maps non-leap day_of_year (0..364) to BDEW seasonal factors."""
    # Winter: Nov 1 (day 304) to Mar 20 (day 78)
    # Summer: May 15 (day 134) to Sep 14 (day 256)
    is_winter = (day_of_year >= 304) | (day_of_year <= 78)
    is_summer = (day_of_year >= 134) & (day_of_year <= 256)
    return np.where(
        is_winter,
        BDEW_SEASON_FACTORS["winter"],
        np.where(is_summer, BDEW_SEASON_FACTORS["summer"], BDEW_SEASON_FACTORS["transition"]),
    )


def build_hourly_load(
    annual_kwh: float,
    daytime_home: bool = False,
    has_ev: bool = False,
    has_heat_pump: bool = False,
) -> np.ndarray:
    """Builds an 8,760-hour BDEW H0-style load profile scaled to annual_kwh."""
    target_kwh = max(0.0, float(annual_kwh))
    hours = np.arange(8760)
    day_of_year = hours // 24
    hour_of_day = hours % 24
    day_of_week = (6 + (hours // 24)) % 7

    workday_hr = BDEW_H0_HOURLY_WEIGHTS["workday"][hour_of_day]
    saturday_hr = BDEW_H0_HOURLY_WEIGHTS["saturday"][hour_of_day]
    sunday_hr = BDEW_H0_HOURLY_WEIGHTS["sunday"][hour_of_day]

    day_type_weight = np.where(
        day_of_week == 6,
        sunday_hr,
        np.where(day_of_week == 5, saturday_hr, workday_hr),
    )

    season_weight = _bdew_season_for_day_of_year(day_of_year)
    midday_shift = np.where(
        (hour_of_day >= 9) & (hour_of_day <= 16),
        0.12 if daytime_home else -0.04,
        0.0,
    )

    base_shape = np.maximum(0.10, day_type_weight * season_weight + midday_shift)
    base_kw = base_shape * (ASSUMPTIONS["reference_base_kwh"] / base_shape.sum())
    total_kw = base_kw.copy()

    if has_ev:
        peak_hr = 14.5 if daytime_home else 18.5
        ev_window = np.exp(-0.5 * ((hour_of_day - peak_hr) / 2.2) ** 2)
        total_kw += ev_window * (ASSUMPTIONS["nominal_ev_kwh"] / ev_window.sum())

    if has_heat_pump:
        winter_weight = np.where(
            season_weight > 1.05,
            1.35,
            np.where(season_weight < 0.90, 0.20, 0.75),
        )
        hp_daily = 0.75 + 0.25 * np.exp(-0.5 * ((hour_of_day - 14.0) / 4.0) ** 2)
        hp_shape = winter_weight * hp_daily
        total_kw += hp_shape * (ASSUMPTIONS["nominal_heating_kwh"] / hp_shape.sum())

    current_sum = float(total_kw.sum())
    if current_sum <= 0.0:
        return np.full(8760, target_kwh / 8760.0, dtype=float)
    return total_kw * (target_kwh / current_sum)


# ==============================================================================
# 5. 8,760-HOUR BATTERY SIMULATION & AUTOMATIC BATTERY RECOMMENDATION
# ==============================================================================

def simulate_energy_flow(
    pv_kw: np.ndarray,
    load_kw: np.ndarray,
    battery_kwh: float,
    max_inverter_kw: float | None = None,
) -> dict:
    usable_cap = max(0.0, float(battery_kwh)) * ASSUMPTIONS["usable_dod"]
    c_rate_power = max(0.0, float(battery_kwh)) * ASSUMPTIONS["max_c_rate"]
    if max_inverter_kw is not None:
        max_power = min(c_rate_power, max(0.0, float(max_inverter_kw)))
    else:
        max_power = c_rate_power
    eta_c = ASSUMPTIONS["charge_eff"]
    eta_d = ASSUMPTIONS["discharge_eff"]

    soc = usable_cap * 0.30
    direct_self_use = 0.0
    batt_discharge_total = 0.0
    batt_loss_total = 0.0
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

        discharged_this_hr = 0.0

        if surplus > 0.0 and usable_cap > 0.0 and max_power > 0.0:
            charge_in = min(surplus, max_power, max(0.0, (usable_cap - soc) / eta_c))
            stored_delta = charge_in * eta_c
            soc += stored_delta
            batt_loss_total += charge_in - stored_delta
            exported_this_hr = surplus - charge_in
        else:
            exported_this_hr = surplus

        grid_export += exported_this_hr

        if deficit > 0.0 and usable_cap > 0.0 and max_power > 0.0:
            max_deliverable = soc * eta_d
            discharge_out = min(deficit, max_power, max(0.0, max_deliverable))
            soc_delta = discharge_out / eta_d
            soc -= soc_delta
            batt_loss_total += max(0.0, soc_delta - discharge_out)
            discharged_this_hr = discharge_out
            batt_discharge_total += discharge_out
            imported_this_hr = max(0.0, deficit - discharge_out)
        else:
            imported_this_hr = deficit

        hourly_self_used[idx] = direct + discharged_this_hr
        hourly_export[idx] = exported_this_hr
        hourly_grid_import[idx] = imported_this_hr
        hourly_soc_kwh[idx] = soc

    served_self_use = direct_self_use + batt_discharge_total
    total_pv = float(pv_kw.sum())
    total_load = float(load_kw.sum())

    return {
        "total_pv_kwh": total_pv,
        "total_load_kwh": total_load,
        "self_used_kwh": float(served_self_use),
        "exported_kwh": float(grid_export),
        "imported_kwh": float(hourly_grid_import.sum()),
        "battery_loss_kwh": float(batt_loss_total),
        "self_sufficiency_pct": (served_self_use / max(total_load, 1e-6)) * 100.0,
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
    has_yield_data: bool,
    max_inverter_kw: float | None = None,
) -> dict:
    flow = simulate_energy_flow(pv_kw, load_kw, float(battery_kwh), max_inverter_kw=max_inverter_kw)
    batt_low, batt_high = BATTERY_PRICES_EUR[battery_kwh]

    pv_capex_low = exact_kwp * cost_per_kwp_band[0] * flat_surcharge_low
    pv_capex_high = exact_kwp * cost_per_kwp_band[1] * flat_surcharge_high

    cost_low = pv_capex_low + batt_low + fuse_box_low
    cost_high = pv_capex_high + batt_high + fuse_box_high

    om_low = pv_capex_low * ASSUMPTIONS["annual_om_pct_min"]
    om_high = pv_capex_high * ASSUMPTIONS["annual_om_pct_max"]
    years = ASSUMPTIONS["analysis_years"]
    deg = ASSUMPTIONS["pv_annual_degradation"]
    deg_factor = (1.0 - (1.0 - deg) ** years) / max(deg, 1e-6)
    batt_reserve = battery_kwh * ASSUMPTIONS["battery_reserve_eur_per_kwh"]

    if not has_yield_data:
        return {
            "battery_kwh": battery_kwh,
            "annual_yield_kwh": 0,
            "self_sufficiency_pct": 0,
            "turnkey_cost_eur": (int(round(cost_low, -2)), int(round(cost_high, -2))),
            "annual_savings_eur": (0, 0),
            "payback_years": (None, None),
            "profit_20yr_eur": (int(round(-cost_high, -2)), int(round(-cost_low, -2))),
            "_raw_cost_mid": (cost_low + cost_high) / 2.0,
            "_raw_savings_mid": 0.0,
            "_flow": flow,
        }

    eeg_income = calculate_eeg_revenue(flow["exported_kwh"], exact_kwp)
    gross_savings_low = (flow["self_used_kwh"] * grid_low) + eeg_income
    gross_savings_high = (flow["self_used_kwh"] * grid_high) + eeg_income

    net_yr1_low = gross_savings_low - om_high
    net_yr1_high = gross_savings_high - om_low

    avg_ann_net_low = ((gross_savings_low * deg_factor) - (om_high * years) - batt_reserve) / years
    avg_ann_net_high = ((gross_savings_high * deg_factor) - (om_low * years)) / years

    payback_fast = cost_low / avg_ann_net_high if avg_ann_net_high > 0 else float("inf")
    payback_slow = cost_high / avg_ann_net_low if avg_ann_net_low > 0 else float("inf")

    profit_20yr_low = (avg_ann_net_low * years) - cost_high
    profit_20yr_high = (avg_ann_net_high * years) - cost_low

    return {
        "battery_kwh": battery_kwh,
        "annual_yield_kwh": int(round(flow["total_pv_kwh"])),
        "self_sufficiency_pct": round(flow["self_sufficiency_pct"]),
        "turnkey_cost_eur": (int(round(cost_low, -2)), int(round(cost_high, -2))),
        "annual_savings_eur": (int(round(net_yr1_low)), int(round(net_yr1_high))),
        "payback_years": (
            round(payback_fast, 1) if np.isfinite(payback_fast) else 999.0,
            round(payback_slow, 1) if np.isfinite(payback_slow) else 999.0,
        ),
        "profit_20yr_eur": (int(round(profit_20yr_low, -2)), int(round(profit_20yr_high, -2))),
        "_raw_cost_mid": (cost_low + cost_high) / 2.0,
        "_raw_savings_mid": (net_yr1_low + net_yr1_high) / 2.0,
        "_flow": flow,
    }


def recommend_battery_size(
    candidates: list[dict],
    exact_kwp: float,
    daytime_home: bool,
    has_ev: bool,
    has_heat_pump: bool,
    has_yield_data: bool = True,
) -> tuple[int, str]:
    if not has_yield_data:
        return 0, "PVGIS is not working — battery sizing recommendation is paused until yield data is available."

    if exact_kwp < 3.5:
        return (
            0,
            "Recommended: No Battery (0 kWh) — system size is small, so skipping storage keeps upfront cost low and payback fastest.",
        )

    ordered = sorted(candidates, key=lambda c: c["battery_kwh"])
    prev_cand = ordered[0]
    best_kwh = 0
    best_reason = "Recommended: No Battery (0 kWh) — solar-only gives the fastest payback for your usage pattern."
    max_step_payback = 10.0 if (has_heat_pump or daytime_home) else 11.5

    for cand in ordered[1:]:
        b_kwh = cand["battery_kwh"]
        step_cost = cand["_raw_cost_mid"] - prev_cand["_raw_cost_mid"]
        step_savings = cand["_raw_savings_mid"] - prev_cand["_raw_savings_mid"]

        if step_savings <= 10.0 or step_cost <= 0.0:
            break

        step_payback = step_cost / step_savings
        if step_payback > max_step_payback:
            break

        best_kwh = b_kwh
        if has_ev and b_kwh >= 10:
            best_reason = (
                f"Recommended: {b_kwh} kWh Battery — shifts daytime PV surplus toward evening household and EV loads "
                f"(~{cand['self_sufficiency_pct']}% self-sufficiency; incremental step payback ~{step_payback:.1f} yrs)."
            )
        elif has_heat_pump:
            best_reason = (
                f"Recommended: {b_kwh} kWh Battery — buffers shoulder-season electric heating & PV surplus while keeping incremental step payback "
                f"within threshold (~{step_payback:.1f} yrs; ~{cand['self_sufficiency_pct']}% self-sufficiency)."
            )
        else:
            best_reason = (
                f"Recommended: {b_kwh} kWh Battery — raises self-sufficiency to ~{cand['self_sufficiency_pct']}% "
                f"with an incremental step payback of ~{step_payback:.1f} yrs."
            )
        prev_cand = cand

    return best_kwh, best_reason


def build_monthly_summary_df(pv_kw: np.ndarray, load_kw: np.ndarray, flow: dict) -> pd.DataFrame:
    # Non-leap 8,760-hour reference timeline aligned with _align_to_8760_hours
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
    max_inverter_kw: float | None = None,
) -> dict:
    if battery_kwh is not None and int(battery_kwh) not in VALID_BATTERY_SIZES_KWH:
        raise ValueError(
            f"Unsupported battery_kwh={battery_kwh}. Expected one of {VALID_BATTERY_SIZES_KWH}."
        )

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
            has_yield_data=pvgis_available,
            max_inverter_kw=max_inverter_kw,
        )
        for b_size in VALID_BATTERY_SIZES_KWH
    ]

    recommended_kwh, recommendation_reason = recommend_battery_size(
        candidates=candidates,
        exact_kwp=exact_kwp,
        daytime_home=daytime_home,
        has_ev=has_ev,
        has_heat_pump=has_heat_pump,
        has_yield_data=pvgis_available,
    )

    selected_kwh = recommended_kwh if battery_kwh is None else int(battery_kwh)
    selected = next(c for c in candidates if c["battery_kwh"] == selected_kwh)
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
        "inferred_annual_load_kwh": int(round(total_annual_kwh)),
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
