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
        "place": str(loc.place_name),
        "state": str(loc.state_name),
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
        0.18 if daytime_home else -0.05,
        0.0,
    )

    shape = np.maximum(0.10, day_type_weight * season_weight + midday_shift)

    if has_ev:
        peak_hr = 14.5 if daytime_home else 18.5
        ev_window = np.exp(-0.5 * ((hour_of_day - peak_hr) / 2.2) ** 2)
        ev_unit = ev_window / ev_window.sum()
        shape = shape + (2800.0 / 3500.0) * ev_unit * shape.sum()

    if has_heat_pump:
        winter_weight = np.where(
            season_weight > 1.05,
            1.35,
            np.where(season_weight < 0.90, 0.20, 0.75),
        )
        hp_daily = 0.75 + 0.25 * np.exp(-0.5 * ((hour_of_day - 14.0) / 4.0) ** 2)
        hp_shape = winter_weight * hp_daily
        hp_unit = hp_shape / hp_shape.sum()
        shape = shape + hp_unit * shape.sum()

    return shape * (float(annual_kwh) / shape.sum())


# ==============================================================================
# 5. 8,760-HOUR BATTERY SIMULATION & AUTOMATIC BATTERY RECOMMENDATION
# ==============================================================================

def simulate_energy_flow(pv_kw: np.ndarray, load_kw: np.ndarray, battery_kwh: float) -> dict:
    usable_cap = max(0.0, float(battery_kwh)) * ASSUMPTIONS["usable_dod"]
    max_power = max(0.0, float(battery_kwh)) * ASSUMPTIONS["max_c_rate"]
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
        "self
