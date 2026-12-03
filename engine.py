import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pgeocode
import pvlib


# ==============================================================================
# 1. CONFIGURATION TABLES (GERMAN MARKET, STATE TARIFFS & HARDWARE TIERS)
# ==============================================================================

CACHE_DIR = Path("./pvgis_cache")
CACHE_DIR.mkdir(exist_ok=True)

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
        "cost_per_kwp": (1050, 1300),  # EUR/kWp turnkey (0% VAT)
    },
    "all_black": {
        "name": "All-Black TOPCon (445 Wp)",
        "panel_wp": 445,
        "panel_area_m2": 2.00,
        "cost_per_kwp": (1120, 1400),
    },
    "premium": {
        "name": "High-Efficiency HJT (475 Wp)",
        "panel_wp": 475,
        "panel_area_m2": 2.00,
        "cost_per_kwp": (1250, 1550),
    },
}

BATTERY_PRICES_EUR = {
    0: (0, 0),
    5: (2500, 4200),
    10: (4000, 7200),
    15: (5800, 10200),
}

# State-level German household grid price bands (EUR/kWh, low vs. high supplier band)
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

# Statutory EEG partial feed-in tariff tiers (from 1 Aug 2026)
EEG_RATE_UP_TO_10KWP = 0.0770          # 7.70 ct/kWh
EEG_RATE_10_TO_40KWP = 0.0666          # 6.66 ct/kWh pro-rata above 10 kWp


# ==============================================================================
# 2. LOCATION RESOLUTION
# ==============================================================================

def resolve_location(postal_code: str, country: str = "DE") -> dict:
    nomi = pgeocode.Nominatim(country.lower())
    loc = nomi.query_postal_code(str(postal_code).strip())
    if pd.isna(loc.latitude) or pd.isna(loc.longitude):
        raise ValueError(f"Could not resolve postal code '{postal_code}' in '{country}'.")
    return {
        "postal_code": str(postal_code).strip(),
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

# ==============================================================================
# 3. CACHED PVGIS 8,760-HOUR SOLAR YIELD (1 kWp REFERENCE)
# ==============================================================================

def fetch_unit_pv_profile(lat: float, lon: float, roof_type: str, direction: str) -> np.ndarray:
    """
    Returns an 8,760-element numpy array of hourly AC output (kW per 1 kWp installed)
    from the EU PVGIS API. Caches results on disk by rounded coordinates + orientation.
    Raises RuntimeError if PVGIS cannot be reached.
    """
    cache_key = f"{round(lat, 2)}_{round(lon, 2)}_{roof_type}_{direction}"
    cache_hash = hashlib.md5(cache_key.encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"pv_{cache_hash}.npy"

    if cache_file.exists():
        return np.load(cache_file)

    if roof_type == "flat":
        orientations = [(12, 90), (12, 270)]   # 12 deg East-West sawtooth
    elif direction == "south":
        orientations = [(35, 180)]             # 35 deg South (pvlib: 180 = South)
    elif direction == "east_west":
        orientations = [(35, 90), (35, 270)]   # 35 deg split East & West
    elif direction == "north":
        orientations = [(35, 0)]               # 35 deg North
    else:
        raise ValueError(f"Invalid roof_type='{roof_type}' or direction='{direction}'.")

    try:
        hourly_curves = []
        for tilt, azimuth in orientations:
            data, _ = pvlib.iotools.get_pvgis_hourly(
                latitude=lat,
                longitude=lon,
                start=2023,
                end=2023,
                surface_tilt=tilt,
                surface_azimuth=azimuth,
                pvcalculation=True,
                peakpower=1.0,
                loss=10.0,
                components=False,
            )
            kw = (data["P"].values[:8760]) / 1000.0
            hourly_curves.append(kw)

        profile = np.mean(hourly_curves, axis=0)
        np.save(cache_file, profile)
        return profile
    except Exception as exc:
        raise RuntimeError(
            f"Could not fetch real solar data from PVGIS right now ({exc}). "
            "Please wait a few seconds and try again."
        ) from exc


def fetch_unit_pv_profile(lat: float, lon: float, roof_type: str, direction: str) -> np.ndarray:
    """
    Returns an 8,760-element numpy array of hourly AC output (kW per 1 kWp installed).
    Caches results on disk by rounded coordinates + orientation.
    """
    cache_key = f"{round(lat, 2)}_{round(lon, 2)}_{roof_type}_{direction}"
    cache_hash = hashlib.md5(cache_key.encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"pv_{cache_hash}.npy"

    if cache_file.exists():
        return np.load(cache_file)

    if roof_type == "flat":
        orientations = [(12, 90), (12, 270)]   # 12 deg East-West sawtooth
    elif direction == "south":
        orientations = [(35, 180)]             # 35 deg South (pvlib: 180 = South)
    elif direction == "east_west":
        orientations = [(35, 90), (35, 270)]   # 35 deg split East & West
    elif direction == "north":
        orientations = [(35, 0)]               # 35 deg North
    else:
        raise ValueError(f"Invalid roof_type='{roof_type}' or direction='{direction}'.")

    try:
        hourly_curves = []
        for tilt, azimuth in orientations:
            data, _ = pvlib.iotools.get_pvgis_hourly(
                latitude=lat,
                longitude=lon,
                start=2023,
                end=2023,
                surface_tilt=tilt,
                surface_azimuth=azimuth,
                pvcalculation=True,
                peakpower=1.0,
                loss=10.0,
                components=False,
            )
            kw = (data["P"].values[:8760]) / 1000.0
            hourly_curves.append(kw)

        profile = np.mean(hourly_curves, axis=0)
        np.save(cache_file, profile)
        return profile
    except Exception:
        return _synthetic_german_pv_fallback(lat, roof_type, direction)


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
        return float(annual_kwh)
    if monthly_bill_eur is not None:
        return max(1200.0, ((float(monthly_bill_eur) - 12.0) * 12.0) / max(grid_mid_eur, 0.20))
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
    day_of_week = (hours // 24) % 7  # 5, 6 = weekend

    seasonal = 1.0 + 0.18 * np.cos(2 * np.pi * (day_of_year - 15) / 365.0)
    morning_peak = np.exp(-0.5 * ((hour_of_day - 8.0) / 1.8) ** 2)
    evening_peak = np.exp(-0.5 * ((hour_of_day - 19.5) / 2.3) ** 2)
    midday_boost = 0.45 if daytime_home else 0.12
    weekend_boost = np.where(day_of_week >= 5, 0.15, 0.0)

    base_shape = (0.28 + 0.55 * morning_peak + 0.95 * evening_peak + midday_boost + weekend_boost) * seasonal
    load_kw = base_shape * (annual_kwh / base_shape.sum())

    if has_ev:
        ev_peak_hour = 12.5 if daytime_home else 17.5
        ev_window = np.exp(-0.5 * ((hour_of_day - ev_peak_hour) / 2.2) ** 2)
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
    usable_cap = battery_kwh * 0.85   # 85% usable DoD (10% to 95% SoC)
    max_power = battery_kwh * 0.50    # 0.5C charge/discharge limit
    eta_charge = 0.96
    eta_discharge = 0.96

    soc = usable_cap * 0.30
    direct_self_use = 0.0
    batt_discharge_total = 0.0
    grid_export = 0.0

    for pv, load in zip(pv_kw, load_kw):
        direct = min(pv, load)
        direct_self_use += direct
        surplus = pv - direct
        deficit = load - direct

        if surplus > 0 and usable_cap > 0:
            charge_in = min(surplus, max_power, (usable_cap - soc) / eta_charge)
            soc += charge_in * eta_charge
            grid_export += (surplus - charge_in)
        else:
            grid_export += surplus

        if deficit > 0 and usable_cap > 0:
            discharge_out = min(deficit, max_power, soc * eta_discharge)
            soc -= discharge_out / eta_discharge
            batt_discharge_total += discharge_out

    total_pv = float(pv_kw.sum())
    total_load = float(load_kw.sum())
    total_self_use = direct_self_use + batt_discharge_total

    return {
        "total_pv_kwh": total_pv,
        "total_load_kwh": total_load,
        "self_used_kwh": total_self_use,
        "exported_kwh": grid_export,
        "self_sufficiency_pct": (total_self_use / total_load) * 100.0,
    }


def calculate_eeg_revenue(exported_kwh: float, system_kwp: float) -> float:
    if system_kwp <= 10.0:
        avg_rate = EEG_RATE_UP_TO_10KWP
    else:
        avg_rate = (10.0 * EEG_RATE_UP_TO_10KWP + (system_kwp - 10.0) * EEG_RATE_10_TO_40KWP) / system_kwp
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

    cost_low = (exact_kwp * cost_per_kwp_band[0] * flat_surcharge_low) + batt_low + fuse_box_low
    cost_high = (exact_kwp * cost_per_kwp_band[1] * flat_surcharge_high) + batt_high + fuse_box_high

    eeg_income = calculate_eeg_revenue(flow["exported_kwh"], exact_kwp)
    savings_low = (flow["self_used_kwh"] * grid_low) + eeg_income
    savings_high = (flow["self_used_kwh"] * grid_high) + eeg_income

    payback_fast = cost_low / max(savings_high, 1.0)
    payback_slow = cost_high / max(savings_low, 1.0)

    profit_20yr_low = (savings_low * 20.0) - cost_high - 2000.0
    profit_20yr_high = (savings_high * 20.0) - cost_low - 1500.0

    return {
        "battery_kwh": battery_kwh,
        "annual_yield_kwh": int(round(flow["total_pv_kwh"])),
        "self_sufficiency_pct": round(flow["self_sufficiency_pct"]),
        "turnkey_cost_eur": (int(round(cost_low, -2)), int(round(cost_high, -2))),
        "annual_savings_eur": (int(round(savings_low)), int(round(savings_high))),
        "payback_years": (round(payback_fast, 1), round(payback_slow, 1)),
        "profit_20yr_eur": (int(round(profit_20yr_low, -2)), int(round(profit_20yr_high, -2))),
        "_raw_cost_mid": ((cost_low + cost_high) / 2.0),
        "_raw_savings_mid": ((savings_low + savings_high) / 2.0),
    }


def recommend_battery_size(
    candidates: list[dict],
    exact_kwp: float,
    daytime_home: bool,
    has_ev: bool,
    has_heat_pump: bool,
) -> tuple[int, str]:
    """
    Decides whether a battery makes sense and which size (0, 5, 10, 15 kWh) is recommended
    based on marginal battery payback and household load profile.
    """
    base = next(c for c in candidates if c["battery_kwh"] == 0)

    if exact_kwp < 3.5:
        return 0, "Recommended: No Battery (0 kWh) — system size is small, so skipping storage keeps upfront cost low and payback fastest."

    best_kwh = 0
    best_reason = "Recommended: No Battery (0 kWh) — solar-only gives the fastest payback for your usage pattern."

    for cand in candidates:
        b_kwh = cand["battery_kwh"]
        if b_kwh == 0:
            continue

        extra_cost = cand["_raw_cost_mid"] - base["_raw_cost_mid"]
        extra_annual_savings = cand["_raw_savings_mid"] - base["_raw_savings_mid"]
        if extra_annual_savings <= 10.0:
            continue

        marginal_payback = extra_cost / extra_annual_savings
        max_allowed_payback = 10.0 if (has_heat_pump or daytime_home) else 11.5
        if marginal_payback <= max_allowed_payback:
            best_kwh = b_kwh
            if has_ev and b_kwh >= 10:
                best_reason = (
                    f"Recommended: {b_kwh} kWh Battery — helps shift solar power for evening household use and EV charging "
                    f"(~{cand['self_sufficiency_pct']}% self-sufficiency)."
                )
            elif has_heat_pump:
                best_reason = (
                    f"Recommended: {b_kwh} kWh Battery — captures spring/autumn/summer surplus while keeping battery cost proportional "
                    f"(~{cand['self_sufficiency_pct']}% self-sufficiency)."
                )
            else:
                best_reason = (
                    f"Recommended: {b_kwh} kWh Battery — lifts self-sufficiency from {base['self_sufficiency_pct']}% "
                    f"to ~{cand['self_sufficiency_pct']}% with a reasonable standalone storage payback (~{marginal_payback:.1f} yrs)."
                )

    return best_kwh, best_reason


# ==============================================================================
# 6. FULL CONFIGURATOR ENTRY POINT
# ==============================================================================

def run_feasibility_configurator(
    postal_code: str,
    country: str = "DE",
    roof_type: str = "slanted",        # "slanted" or "flat"
    direction: str = "south",          # "south", "east_west", "north"
    roof_area_m2: float | None = None,
    roof_preset: str = "standard",     # "small", "standard", "large"
    annual_kwh: float | None = None,
    monthly_bill_eur: float | None = None,
    household_people: int = 3,
    daytime_home: bool = False,
    has_ev: bool = False,
    has_heat_pump: bool = False,
    panel_tier: str = "all_black",     # "standard", "all_black", "premium"
    battery_kwh: int | None = None,    # None = use recommended size; or 0, 5, 10, 15
    old_fuse_box: bool = False,
) -> dict:
    loc = resolve_location(postal_code, country)
    grid_low, grid_high = get_state_grid_band(loc["state"])
    grid_mid = (grid_low + grid_high) / 2.0

    unit_pv = fetch_unit_pv_profile(loc["lat"], loc["lon"], roof_type, direction)

    # 1. Single exact panel count and system size (kWp)
    area_m2 = float(roof_area_m2) if roof_area_m2 is not None else ROOF_PRESETS_M2[roof_preset]
    pack_factor = 0.82 if roof_type == "flat" else 0.75
    tier = PANEL_TIERS[panel_tier]

    panel_count = max(1, int((area_m2 * pack_factor) // tier["panel_area_m2"]))
    exact_kwp = round((panel_count * tier["panel_wp"]) / 1000.0, 2)

    # 2. Single 8,760-hour energy simulation per battery size
    total_annual_kwh = resolve_annual_kwh(annual_kwh, monthly_bill_eur, household_people, grid_mid)
    pv_kw = unit_pv * exact_kwp
    load_kw = build_hourly_load(total_annual_kwh, daytime_home, has_ev, has_heat_pump)

    flat_surcharge_low, flat_surcharge_high = (1.15, 1.25) if roof_type == "flat" else (1.0, 1.0)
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

    clean_options = {
        c["battery_kwh"]: {k: v for k, v in c.items() if not k.startswith("_")}
        for c in candidates
    }

    return {
        "location": f"{loc['place']}, {loc['state']} ({loc['postal_code']})",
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
    }
