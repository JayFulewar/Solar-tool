# ☀️ Solar Check (`solar-tool`)

**[Live Demo on Streamlit Cloud](https://solar-tool-lea9engx5uquwdzt3gn3xs.streamlit.app/)**

![Solar Check Dashboard Preview](Solar-tool/assets/dashboard_preview.png)

An open-source residential solar PV and LFP battery techno-economic feasibility tool for Germany—simulating 10 historical PVGIS SARAH-3 weather years (`87,600` hours) with calendar-aligned BDEW H0 household loads and marginal payback storage sizing.

---

## Key Features & 5-Stage Simulation Architecture

1. **Location & Roof Sizing (`Part A`):**
   - Resolves German 5-digit postal codes (`PLZ`) to coordinates and federal states via `pgeocode` and applies state-specific grid tariff defaults.
   - Packs `440 Wp` modules (`2.00 m²`) onto slanted (`80%` packing factor, `35°` tilt) or flat (`68%` packing factor, `12°` tilt) roofs across South or East/West orientations.
   - Fetches 10 years (`2014–2023`) of hourly PVGIS SARAH-3 solar irradiance and module temperature data aligned to `Europe/Berlin` wall-clock time (handling DST transitions cleanly).

2. **Household Load Synthesis (`Part B`):**
   - Generates 10 calendar-matched annual hourly load profiles (`87,600` hours) using standard single-household BDEW H0 seasonal and weekday/weekend weights scaled to annual consumption (`kWh/yr`), superimposed with deterministic-seed stochastic waking-hour (`07:00–22:00`) appliance peaks.

3. **8,760-Hour LFP Battery Dispatch (`Part C`):**
   - Evaluates candidate nominal battery tiers (`0, 5, 10, 15 kWh`) across all 10 weather years using a greedy self-consumption dispatch model (`85%` usable DoD, `0.5C` max charge/discharge rate, `96%` one-way / `92.16%` round-trip efficiency).
   - Verifies strict hourly energy conservation (`< 1e-5 kWh` tolerance) and selects the median weather year by grid import for representative monthly flow visualizations.

4. **20-Year Techno-Economic Valuation (`Part D`):**
   - Models 20-year cash flows in **real today's euros** (`0%` residential VAT under § 12 Abs. 3 UStG) across low, base, and high turnkey CapEx bands (`€1,150–€1,450/kWp` PV, base `€1,300/kWp`; `€450–€700/kWh` LFP battery, base `€550/kWh`; `+17%` flat-roof mounting adder).
   - Incorporates `0.4%/yr` compounded PV degradation, `0.8%/yr` PV O&M, a `€70/kWh` mid-life inverter/BMS reserve in Year 10, `3.0%` real discounting for NPV, and late-2026 German EEG pro-rata feed-in tariffs (`7.70 ct/kWh` up to `10 kWp`; `6.66 ct/kWh` above `10 kWp`).

5. **Marginal Payback Battery Sizing (`Part E`):**
   - Evaluates incremental storage steps (`0 → 5 → 10 → 15 kWh`) strictly on their **marginal payback** ($\Delta\text{CapEx} / \Delta\text{Avg Annual Net Cash Flow} \le 11.5\text{ yrs}$, accounting for the annualized Year-10 battery reserve) so high PV returns never subsidize an unprofitable battery upgrade.

---

## Validation & Benchmark Accuracy

The engine is benchmarked in [`validation/run_validation.py`](validation/run_validation.py) with full results recorded in [`validation/results.md`](validation/results.md):

| Benchmark | Metric | Result | Physical Explanation |
| :--- | :--- | :---: | :--- |
| **EU JRC PVGIS SARAH-3** (4 German cities) | Specific Yield MAPE | **`3.27%`** | `engine.py` models roof-mounted thermal rise (`mountingplace="building"`) over 2014–2023 vs. JRC's 2005–2023 free-standing reference (`~2–3%` lower yield). |
| **HTW Berlin *Unabhängigkeitsrechner*** | Self-Sufficiency MAE | **`6.61 pp`** | Expected positive offset (`+6.61 pp` bias) from hourly BDEW H0 load smoothing vs. 1-min empirical profiles and `92.2%` vs. `~84%` AC battery system RTE. *(Update this row after re-running `run_validation.py`.)* |
| **HTW Berlin *Qualitätsstandards* (2025)** | Transparency Audit | **5 / 5 Pass** | Explicit usable vs. nominal capacity, PV degradation, real euros (no tariff inflation), full parameter disclosure, and scope limits. |

---

## Scope & Boundary Conditions

- **Included:** Unshaded slanted or flat residential roofs, standard single-household electricity demand, 2026 German EEG pro-rata remuneration, and low/base/high turnkey market pricing.
- **Excluded:** 3D horizon/tree shading, existing meter cabinet (*Zählerschrank*) upgrade costs, electric vehicles (EVs), heat pumps, dynamic electricity tariffs, and electrochemical battery capacity fade over 20 years.

---

## Repository Structure

```text
solar-tool/
├── app.py                      # Streamlit interactive frontend & Altair visualizations
├── engine.py                   # 5-stage PVGIS, BDEW H0, dispatch, financial & sizing engine
├── requirements.txt            # Python package dependencies
├── validation/
│   ├── run_validation.py       # Automated PVGIS & HTW Berlin benchmark suite
│   └── results.md              # Verified validation report & error metrics
└── README.md
