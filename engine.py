import functools
import hashlib
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pgeocode
import pvlib
from oemof.demand import bdew

# ==============================================================================
# 1. 2026 GERMAN MARKET & STATUTORY CONSTANTS
# ==============================================================================

CACHE_DIR = Path("./pvgis_cache")
CACHE_DIR.mkdir(exist_ok=True)

# Statutory EEG partial feed-in tariff tiers (1 Aug – 31 Dec 2026)
EEG_RATE_UP_TO_10KWP = 0.0770          # 7.70 ct/kWh
EEG_RATE_10_TO_40KWP = 0.0666          # 6.66 ct/kWh pro-rata above 10 kWp

# Additional annual load blocks (kWh/yr)
EV_ANNUAL_KWH = 2800.0
HP_ANNUAL_KWH = 3500.0

# 2026 German residential retail electricity price bands by Bundesland (EUR/kWh)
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

# Turnkey residential PV benchmarks in Germany (0% VAT <= 30 kWp, EUR/kWp)
PANEL_TIERS = {
    "standard": {
        "name": "Standard TOPCon (430 Wp)",
        "panel_wp": 430,
        "panel_area_m2": 1.96,
        "cost_per_kwp": (1050, 1300),
    },
    "all_black": {
        "name": "All-Black TOPCon (450 Wp)",
        "panel_wp": 450,
        "panel_area_m2": 2.00,
        "cost_per_kwp": (1120, 1400),
    },
    "premium": {
        "name": "High-Efficiency ABC/HJT (475 Wp)",
        "panel_wp": 475,
        "panel_area_m2": 2.00,
        "cost_per_kwp": (1250, 1550),
    },
}

# Installed residential LFP battery benchmarks (0% VAT, EUR)
BATTERY_PRICES_EUR = {
    0: (0, 0),
    5: (2500, 4200),
    10: (4000, 7200),
    15: (5800, 10200),
}

ROOF_SIZE_PRESETS_M2 = {
    "small": {"label": "Small Roof (~35 m²)", "area_m2": 35.0},
    "medium": {"label": "Medium Roof (~60 m²)", "area_m2": 60.0},
    "large": {"label": "Large Roof (~90 m²)", "area_m2": 90.0},
}

PACKING_FACTOR = {
    "slanted": 0.75,
    "flat": 0.82,
}


def _safe_round_int(value: float, default: int = 0) -> int:
    try:
        val = float(value)
        if not math.isfinite(val):
            return default
        return int(round(val))
    except (TypeError, ValueError):
        return default


# ==============================================================================
# 2. LOCATION, TARIFF & ROOF SIZING
# ==============================================================================

@functools.lru_cache(maxsize=8)
def _get_nominatim(country_code: str):
    return pgeocode.Nominatim(country_code)


def resolve_location(postal_code: str, country: str = "DE") -> dict:
    nomi = _get_nominatim(country.lower())
    loc = nomi.query_postal_code(str(postal_code).strip())
    if pd.isna(loc.latitude) or pd.isna(loc.longitude):
        raise ValueError(f"Could not resolve postal code '{postal_code}' in '{country}'.")

    raw_place = "" if pd.isna(loc.place_name) else str(loc.place_name)
    place_clean = raw_place.split(",")[0].strip() or str(postal_code).strip()

    raw_state = "" if pd.isna(loc.state_name) else str(loc.state_name).strip()
    state_clean = raw_state if raw_state else "Germany"

    return {
        "postal_code": str(postal_code).strip(),
        "country": country.upper(),
        "place": place_clean,
        "state": state_clean,
        "lat": float(loc.latitude),
        "lon": float(loc.longitude),
    }


def get_state_grid_band(state_name: str) -> tuple[float, float]:
    """Matches German state name (including common English/ASCII spellings) to price band."""
    if not state_name or state_name.strip().lower() in {"nan", "none", "germany"}:
        return DEFAULT_GRID_PRICE_BAND_EUR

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


def size_roof_system(
    roof_size_key: str | None = "medium",
    custom_roof_area_m2: float | None = None,
    roof_type: str = "slanted",
    panel_tier: str = "all_black",
) -> dict:
    if roof_type not in PACKING_FACTOR:
        raise ValueError(f"Invalid roof_type='{roof_type}'. Choose 'slanted' or 'flat'.")
    if panel_tier not in PANEL_TIERS:
        raise ValueError(f"Invalid panel_tier='{panel_tier}'.")

    if custom_roof_area_m2 is not None:
        if custom_roof_area_m2 < 10.0 or custom_roof_area_m2 > 150.0:
            raise ValueError(
                "Custom roof area must be between 10 m² and 150 m² (residential <= 30 kWp scope)."
            )
        gross_area_m2 = float(custom_roof_area_m2)
        roof_label = f"Custom ({gross_area_m2:.0f} m²)"
    else:
        if roof_size_key not in ROOF_SIZE_PRESETS_M2:
            raise ValueError(f"Invalid roof_size_key='{roof_size_key}'.")
        gross_area_m2 = ROOF_SIZE_PRESETS_M2[roof_size_key]["area_m2"]
        roof_label = ROOF_SIZE_PRESETS_M2[roof_size_key]["label"]

    tier = PANEL_TIERS[panel_tier]
    usable_area_m2 = gross_area_m2 * PACKING_FACTOR[roof_type]
    panel_count = max(2, math.floor(usable_area_m2 / tier["panel_area_m2"]))
    system_kwp = round((panel_count * tier["panel_wp"]) / 1000.0, 2)

    return {
        "roof_label": roof_label,
        "gross_area_m2": gross_area_m2,
        "usable_area_m2": round(usable_area_m2, 1),
        "panel_tier": panel_tier,
        "panel_tier_name": tier["name"],
        "panel_wp": tier["panel_wp"],
        "panel_count": panel_count,
        "system_kwp": system_kwp,
        "pv_cost_low_eur": _safe_round_int(system_kwp * tier["cost_per_kwp"][0]),
        "pv_cost_high_eur": _safe_round_int(system_kwp * tier["cost_per_kwp"][1]),
    }


def calculate_eeg_rate(system_kwp: float) -> float:
    """Blended statutory German EEG partial feed-in rate (EUR/kWh) up to 40 kWp."""
    effective_kwp = min(system_kwp, 40.0)
    if effective_kwp <= 10.0:
        return EEG_RATE_UP_TO_10KWP
    tier1_kwp = 10.0
    tier2_kwp = effective_kwp - 10.0
    blended = ((tier1_kwp * EEG_RATE_UP_TO_10KWP) + (tier2_kwp * EEG_RATE_10_TO_40KWP)) / effective_kwp
    return round(blended, 5)


# ==============================================================================
# 3. CACHED PVGIS 8,760-HOUR SOLAR YIELD (1 kWp REFERENCE, EUROPE/BERLIN TIME)
# ==============================================================================

def _align_pvgis_to_local_year(series: pd.Series, year: int = 2023) -> np.ndarray:
    """
    Converts a PVGIS UTC hourly Series (whose timestamps carry :10/:30 offsets)
    to Europe/Berlin local wall-clock hours (Jan 1 00:00 .. Dec 31 23:00).
    """
    s = pd.to_numeric(series, errors="coerce").astype(float)

    if isinstance(s.index, pd.DatetimeIndex):
        if s.index.tz is None:
            s.index = s.index.tz_localize("UTC")
        else:
            s.index = s.index.tz_convert("UTC")

        s.index = s.index.floor("1h")
        s = s[~s.index.duplicated(keep="first")].sort_index()

        s_berlin = s.tz_convert("Europe/Berlin")
        local_wall_index = s_berlin.index.tz_localize(None)
        s_local = pd.Series(s_berlin.to_numpy(dtype=float), index=local_wall_index)
        s_local = s_local[~s_local.index.duplicated(keep="first")].sort_index()

        target_index = pd.date_range(f"{year}-01-01 00:00", periods=8760, freq="1h")
        aligned = s_local.reindex(target_index).interpolate(method="linear").bfill().ffill()
        arr = aligned.to_numpy(dtype=float)[:8760]
    else:
        arr = s.to_numpy(dtype=float)[:8760]

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if len(arr) < 8760:
        arr = np.pad(arr, (0, 8760 - len(arr)), mode="edge")
    return arr[:8760]


def fetch_unit_pv_profile(lat: float, lon: float, roof_type: str, direction: str) -> np.ndarray:
    """
    Returns an 8,760-element numpy array of hourly AC output (kW per 1 kWp installed)
    in Europe/Berlin local clock time from EU PVGIS. Caches results on disk.
    Raises RuntimeError if PVGIS cannot be reached or returns invalid data.
    """
    if roof_type == "flat":
        orientations = [(12, 90), (12, 270)]   # 12 deg East-West sawtooth
        dir_key = "ew_flat"
    elif direction == "south":
        orientations = [(35, 180)]             # 35 deg South (pvlib: 180 = South)
        dir_key = direction
    elif direction == "east_west":
        orientations = [(35, 90), (35, 270)]   # 35 deg split East & West
        dir_key = direction
    elif direction == "east":
        orientations = [(35, 90)]              # 35 deg East
        dir_key = direction
    elif direction == "west":
        orientations = [(35, 270)]             # 35 deg West
        dir_key = direction
    elif direction == "north":
        orientations = [(35, 0)]               # 35 deg North
        dir_key = direction
    else:
        raise ValueError(
            f"Invalid roof_type='{roof_type}' or direction='{direction}'. "
            "Choose 'south', 'east_west', 'east', 'west', or 'north'."
        )

    cache_key = f"berlin_v2_{round(lat, 2)}_{round(lon, 2)}_{roof_type}_{dir_key}"
    cache_hash = hashlib.md5(cache_key.encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"pv_{cache_hash}.npy"

    if cache_file.exists():
        cached = np.load(cache_file)
        if len(cached) == 8760 and np.isfinite(cached).all() and float(cached.sum()) > 100.0:
            return cached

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
            kw_series = data["P"] / 1000.0
            hourly_curves.append(_align_pvgis_to_local_year(kw_series, year=2023))

        profile = np.mean(hourly_curves, axis=0)
        if not np.isfinite(profile).all() or float(profile.sum()) <= 100.0:
            raise ValueError("PVGIS returned empty or invalid irradiance values.")

        np.save(cache_file, profile)
        return profile
    except Exception as exc:
        raise RuntimeError(
            f"Could not fetch real solar data from PVGIS right now ({exc}). "
            "Please wait a few seconds and try again."
        ) from exc


# ==============================================================================
# 4. BDEW H0_DYN 8,760-HOUR HOUSEHOLD LOAD & BATTERY SIMULATION
# ==============================================================================

def build_hourly_load(
    annual_kwh: float,
    year: int = 2023,
    daytime_home: bool = False,
    has_ev: bool = False,
    has_heat_pump: bool = False,
) -> np.ndarray:
    """
    Generates an 8,760-hour German residential demand curve (kWh/h) in local time
    using the BDEW dynamic household profile (h0_dyn) plus EV and heat pump load blocks.
    """
    e_slp = bdew.ElecSlp(year=year)
    slp_15min = e_slp.get_scaled_profiles({"h0_dyn": float(annual_kwh)})["h0_dyn"]

    hourly_series = slp_15min.resample("1h").mean()
    if len(hourly_series) == 8784:
        feb29 = (hourly_series.index.month == 2) & (hourly_series.index.day == 29)
        hourly_series = hourly_series[~feb29]

    load_kw = np.nan_to_num(hourly_series.to_numpy(dtype=float)[:8760], nan=0.0)
    if float(load_kw.sum()) <= 0.0:
        raise RuntimeError("Failed to generate BDEW h0_dyn household load profile.")
    load_kw = load_kw * (float(annual_kwh) / float(load_kw.sum()))

    hour_of_day = np.arange(8760) % 24

    # Shift 12% of base household load from evening/night into daytime (09:00–16:00)
    if daytime_home:
        day_mask = (hour_of_day >= 9) & (hour_of_day <= 16)
        shift_kwh = 0.12 * annual_kwh
        off_peak_total = float(load_kw[~day_mask].sum())
        if off_peak_total > shift_kwh:
            load_kw[~day_mask] *= (off_peak_total - shift_kwh) / off_peak_total
            load_kw[day_mask] += shift_kwh / day_mask.sum()

    # Add EV home charging (+2,800 kWh/yr) in realistic local charging windows
    if has_ev:
        if daytime_home:
            ev_mask = np.where((hour_of_day >= 11) & (hour_of_day <= 15), 1.0, 0.0)
        else:
            ev_mask = np.where((hour_of_day >= 17) & (hour_of_day <= 21), 1.0, 0.0)
        load_kw += ev_mask * (EV_ANNUAL_KWH / ev_mask.sum())

    # Add heat pump demand (+3,500 kWh/yr) weighted by German monthly heating demand (Jan..Dec)
    if has_heat_pump:
        monthly_hp_weights = np.array(
            [0.19, 0.17, 0.13, 0.07, 0.02, 0.00, 0.00, 0.00, 0.02, 0.08, 0.14, 0.18]
        )
        month_index = pd.date_range(f"{year}-01-01", periods=8760, freq="1h").month.to_numpy() - 1
        seasonal_weight = monthly_hp_weights[month_index]

        daily_weight = np.where((hour_of_day >= 10) & (hour_of_day <= 16), 1.35, 0.85)
        hp_shape = seasonal_weight * daily_weight
        load_kw += hp_shape * (HP_ANNUAL_KWH / hp_shape.sum())

    return np.nan_to_num(load_kw, nan=0.0, posinf=0.0, neginf=0.0)


def simulate_energy_flow(
    pv_kw: np.ndarray,
    load_kw: np.ndarray,
    battery_kwh: float = 0.0,
) -> tuple[dict, dict]:
    """
    Hourly energy balance with realistic LFP battery constraints:
    - Usable SoC window: 10% to 95% (85% usable capacity)
    - Max C-rate: 0.5C charge/discharge
    - One-way charge/discharge efficiency: 96% (~92.2% round-trip)
    """
    usable_cap = battery_kwh * 0.85
    max_power_kw = battery_kwh * 0.50
    eta = 0.96
    soc = usable_cap * 0.50

    n_hours = len(pv_kw)
    direct_arr = np.zeros(n_hours)
    batt_dis_arr = np.zeros(n_hours)
    export_arr = np.zeros(n_hours)
    import_arr = np.zeros(n_hours)
    soc_arr = np.zeros(n_hours)

    for i, (pv, load) in enumerate(zip(pv_kw, load_kw)):
        direct = min(pv, load)
        surplus = pv - direct
        deficit = load - direct

        exported = 0.0
        if surplus > 0.0:
            if usable_cap > 0.0 and soc < usable_cap:
                charge_in = min(surplus, max_power_kw, (usable_cap - soc) / eta)
                soc += charge_in * eta
                surplus -= charge_in
            exported = surplus

        discharged = 0.0
        if deficit > 0.0:
            if usable_cap > 0.0 and soc > 0.0:
                discharge_out = min(deficit, max_power_kw, soc * eta)
                soc -= discharge_out / eta
                discharged = discharge_out
                deficit -= discharge_out

        direct_arr[i] = direct
        batt_dis_arr[i] = discharged
        export_arr[i] = exported
        import_arr[i] = deficit
        soc_arr[i] = soc

    direct_self_use = float(direct_arr.sum())
    batt_discharge_to_load = float(batt_dis_arr.sum())
    grid_export = float(export_arr.sum())
    grid_import = float(import_arr.sum())
    total_pv = float(pv_kw.sum())
    total_load = float(load_kw.sum())
    total_self_use = direct_self_use + batt_discharge_to_load

    self_sufficiency_pct = (total_self_use / total_load * 100.0) if total_load > 0 else 0.0
    self_consumption_pct = (total_self_use / total_pv * 100.0) if total_pv > 0 else 0.0

    summary = {
        "battery_kwh": battery_kwh,
        "total_pv_kwh": round(total_pv, 1),
        "total_load_kwh": round(total_load, 1),
        "direct_self_use_kwh": round(direct_self_use, 1),
        "battery_self_use_kwh": round(batt_discharge_to_load, 1),
        "total_self_use_kwh": round(total_self_use, 1),
        "grid_export_kwh": round(grid_export, 1),
        "grid_import_kwh": round(grid_import, 1),
        "self_sufficiency_pct": round(self_sufficiency_pct, 1),
        "self_consumption_pct": round(self_consumption_pct, 1),
    }
    hourly_arrays = {
        "direct": direct_arr,
        "batt_dis": batt_dis_arr,
        "export": export_arr,
        "import": import_arr,
        "soc": soc_arr,
    }
    return summary, hourly_arrays


# ==============================================================================
# 5. FULL TECHNO-ECONOMIC FEASIBILITY PIPELINE
# ==============================================================================

def evaluate_scenario(
    energy: dict,
    pv_cost_low: float,
    pv_cost_high: float,
    grid_price_low: float,
    grid_price_high: float,
    eeg_rate: float,
) -> dict:
    batt_key = energy["battery_kwh"]
    if batt_key not in BATTERY_PRICES_EUR:
        batt_key = int(batt_key)
    batt_low, batt_high = BATTERY_PRICES_EUR[batt_key]

    capex_low = pv_cost_low + batt_low
    capex_high = pv_cost_high + batt_high

    self_use = energy["total_self_use_kwh"]
    export = energy["grid_export_kwh"]
    eeg_income = export * eeg_rate

    savings_low = (self_use * grid_price_low) + eeg_income
    savings_high = (self_use * grid_price_high) + eeg_income

    payback_low = round(capex_low / savings_high, 1) if savings_high > 0 else 99.0
    payback_high = round(capex_high / savings_low, 1) if savings_low > 0 else 99.0

    om_20yr = 1500.0 if batt_key == 0 else 2000.0
    profit_20yr_low = _safe_round_int((savings_low * 20.0) - capex_high - om_20yr)
    profit_20yr_high = _safe_round_int((savings_high * 20.0) - capex_low - om_20yr)

    return {
        **energy,
        "capex_low_eur": _safe_round_int(capex_low),
        "capex_high_eur": _safe_round_int(capex_high),
        "eeg_income_eur": _safe_round_int(eeg_income),
        "savings_low_eur": _safe_round_int(savings_low),
        "savings_high_eur": _safe_round_int(savings_high),
        "payback_low_yrs": payback_low,
        "payback_high_yrs": payback_high,
        "profit_20yr_low_eur": profit_20yr_low,
        "profit_20yr_high_eur": profit_20yr_high,
    }


def recommend_battery_size(scenarios: list[dict]) -> dict:
    """
    Evaluates each incremental battery step (0 -> 5 -> 10 -> 15 kWh) against the
    immediately preceding option so step-up cost is compared against step-up value.
    """
    best = scenarios[0]
    reason = "PV without battery offers the fastest payback for your current usage profile."

    for prev_sc, curr_sc in zip(scenarios[:-1], scenarios[1:]):
        step_capex = ((curr_sc["capex_low_eur"] + curr_sc["capex_high_eur"]) / 2.0) - (
            (prev_sc["capex_low_eur"] + prev_sc["capex_high_eur"]) / 2.0
        )
        step_savings = ((curr_sc["savings_low_eur"] + curr_sc["savings_high_eur"]) / 2.0) - (
            (prev_sc["savings_low_eur"] + prev_sc["savings_high_eur"]) / 2.0
        )
        step_payback = (step_capex / step_savings) if step_savings > 0 else 99.0
        step_gain_pct = curr_sc["self_sufficiency_pct"] - prev_sc["self_sufficiency_pct"]

        if step_payback <= 13.5 and step_gain_pct >= 4.0:
            best = curr_sc
            reason = (
                f"A {curr_sc['battery_kwh']} kWh battery lifts self-sufficiency to "
                f"{curr_sc['self_sufficiency_pct']}% (+{step_gain_pct:.1f} pp over {prev_sc['battery_kwh']} kWh) "
                f"with an incremental step payback of ~{step_payback:.1f} years."
            )
        else:
            break

    return {
        "recommended_battery_kwh": best["battery_kwh"],
        "reason": reason,
        "scenario": best,
    }


def run_feasibility_study(
    postal_code: str,
    roof_size_key: str | None = "medium",
    custom_roof_area_m2: float | None = None,
    roof_type: str = "slanted",
    direction: str = "south",
    panel_tier: str = "all_black",
    usage_mode: str = "kwh",
    annual_kwh: float | None = 3800.0,
    monthly_bill_eur: float | None = None,
    custom_grid_price_ct: float | None = None,
    monthly_grundpreis_eur: float = 12.50,
    daytime_home: bool = False,
    has_ev: bool = False,
    has_heat_pump: bool = False,
    ev_already_on_bill: bool = False,
    hp_already_on_bill: bool = False,
) -> dict:
    # 1. Location & electricity price resolution
    loc = resolve_location(postal_code)
    state_grid_low, state_grid_high = get_state_grid_band(loc["state"])

    if custom_grid_price_ct is not None and custom_grid_price_ct > 0:
        grid_low = grid_high = round(custom_grid_price_ct / 100.0, 4)
        grid_source = "user_contract"
    else:
        grid_low, grid_high = state_grid_low, state_grid_high
        grid_source = "state_benchmark"

    mid_grid_price = (grid_low + grid_high) / 2.0

    # 2. Estimate base annual kWh (avoid double-counting EV/HP if already included on bill)
    if usage_mode == "bill":
        if monthly_bill_eur is None or monthly_bill_eur <= monthly_grundpreis_eur:
            raise ValueError(
                f"Monthly bill must exceed the fixed base fee (€{monthly_grundpreis_eur:.2f}/mo)."
            )
        variable_monthly_eur = monthly_bill_eur - monthly_grundpreis_eur
        billed_annual_kwh = (variable_monthly_eur * 12.0) / mid_grid_price
        deduct_kwh = 0.0
        if has_ev and ev_already_on_bill:
            deduct_kwh += EV_ANNUAL_KWH
        if has_heat_pump and hp_already_on_bill:
            deduct_kwh += HP_ANNUAL_KWH
        base_annual_kwh = max(1000.0, billed_annual_kwh - deduct_kwh)
    else:
        if annual_kwh is None or annual_kwh <= 0:
            raise ValueError("Annual electricity consumption (kWh) must be greater than 0.")
        base_annual_kwh = float(annual_kwh)

    # 3. Roof & PV sizing
    roof = size_roof_system(
        roof_size_key=roof_size_key,
        custom_roof_area_m2=custom_roof_area_m2,
        roof_type=roof_type,
        panel_tier=panel_tier,
    )
    unit_pv = fetch_unit_pv_profile(loc["lat"], loc["lon"], roof_type, direction)
    pv_kw = np.nan_to_num(unit_pv * roof["system_kwp"], nan=0.0, posinf=0.0, neginf=0.0)

    # 4. BDEW h0_dyn hourly load profile
    load_kw = build_hourly_load(
        annual_kwh=base_annual_kwh,
        year=2023,
        daytime_home=daytime_home,
        has_ev=has_ev,
        has_heat_pump=has_heat_pump,
    )
    total_annual_load_kwh = float(load_kw.sum())
    annual_pv_yield_kwh = float(pv_kw.sum())

    # 5. Evaluate 0 / 5 / 10 / 15 kWh battery scenarios
    eeg_rate = calculate_eeg_rate(roof["system_kwp"])
    scenarios = []
    hourly_by_batt = {}

    for batt_kwh in BATTERY_PRICES_EUR:
        energy, hourly_arrays = simulate_energy_flow(pv_kw, load_kw, battery_kwh=float(batt_kwh))
        hourly_by_batt[float(batt_kwh)] = hourly_arrays
        evaluated = evaluate_scenario(
            energy=energy,
            pv_cost_low=roof["pv_cost_low_eur"],
            pv_cost_high=roof["pv_cost_high_eur"],
            grid_price_low=grid_low,
            grid_price_high=grid_high,
            eeg_rate=eeg_rate,
        )
        scenarios.append(evaluated)

    recommendation = recommend_battery_size(scenarios)
    rec_batt = float(recommendation["recommended_battery_kwh"])
    rec_hourly = hourly_by_batt[rec_batt]

    # 6. Build monthly balance & separate power (kW) vs. stored charge (kWh) 24h profiles
    idx = pd.date_range("2023-01-01", periods=8760, freq="1h")
    hourly_df = pd.DataFrame(
        {
            "PV Generation (kW)": pv_kw,
            "Household Load (kW)": load_kw,
            "Self-Used Solar (kWh)": rec_hourly["direct"] + rec_hourly["batt_dis"],
            "Grid Export (kWh)": rec_hourly["export"],
            "Grid Import (kWh)": rec_hourly["import"],
            "Battery Charge (kWh)": rec_hourly["soc"],
        },
        index=idx,
    )

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_df = hourly_df.groupby(hourly_df.index.month)[
        ["Self-Used Solar (kWh)", "Grid Export (kWh)", "Grid Import (kWh)"]
    ].sum().round(0)
    monthly_df.index = month_names

    power_cols = ["PV Generation (kW)", "Household Load (kW)"]

    summer_power_df = (
        hourly_df[hourly_df.index.month == 7]
        .groupby(hourly_df[hourly_df.index.month == 7].index.hour)[power_cols]
        .mean()
        .round(2)
    )
    summer_power_df.index.name = "Hour"

    winter_power_df = (
        hourly_df[hourly_df.index.month == 1]
        .groupby(hourly_df[hourly_df.index.month == 1].index.hour)[power_cols]
        .mean()
        .round(2)
    )
    winter_power_df.index.name = "Hour"

    summer_soc_df = (
        hourly_df[hourly_df.index.month == 7]
        .groupby(hourly_df[hourly_df.index.month == 7].index.hour)[["Battery Charge (kWh)"]]
        .mean()
        .round(2)
    )
    summer_soc_df.index.name = "Hour"

    winter_soc_df = (
        hourly_df[hourly_df.index.month == 1]
        .groupby(hourly_df[hourly_df.index.month == 1].index.hour)[["Battery Charge (kWh)"]]
        .mean()
        .round(2)
    )
    winter_soc_df.index.name = "Hour"

    spec_yield = (annual_pv_yield_kwh / roof["system_kwp"]) if roof["system_kwp"] > 0 else 0.0

    return {
        "location": {
            **loc,
            "grid_price_low_eur": grid_low,
            "grid_price_high_eur": grid_high,
            "grid_price_source": grid_source,
            "eeg_rate_ct": round(eeg_rate * 100.0, 2),
        },
        "roof": roof,
        "consumption": {
            "usage_mode": usage_mode,
            "base_annual_kwh": _safe_round_int(base_annual_kwh),
            "total_annual_load_kwh": _safe_round_int(total_annual_load_kwh),
            "annual_pv_yield_kwh": _safe_round_int(annual_pv_yield_kwh),
            "specific_yield_kwh_per_kwp": _safe_round_int(spec_yield),
        },
        "scenarios": scenarios,
        "recommendation": recommendation,
        "monthly_df": monthly_df,
        "summer_power_df": summer_power_df,
        "winter_power_df": winter_power_df,
        "summer_soc_df": summer_soc_df,
        "winter_soc_df": winter_soc_df,
    }
