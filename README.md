# Residential PV & Battery Feasibility Engine (Germany)

An 8,760-hour techno-economic simulation engine and interactive Streamlit application for sizing residential rooftop PV and LFP battery storage across Germany.

**[Live Demo](https://your-streamlit-app-link.streamlit.app)** *(replace with deployed URL)*

![Dashboard Preview](assets/dashboard_preview.png)

## Engineering Methodology

Unlike static annual rule-of-thumb calculators, this engine resolves hourly supply, demand, and battery state-of-charge (SoC) across a full 8,760-hour year in `Europe/Berlin` local wall-clock time:

1. **Location & Tariff Resolution (`resolve_location`, `get_state_grid_band`):**
   * Maps German 5-digit postal codes (`PLZ`) to coordinates and Bundesland via `pgeocode`.
   * Applies 2026 Bundesland residential retail tariff bands (`EUR/kWh`) or user contract rates (`Arbeitspreis` vs. fixed `Grundpreis`).
2. **Meteorological Yield (`fetch_unit_pv_profile`):**
   * Queries EU PVGIS hourly AC output (`10%` system loss) for slanted (`35°` South, East, West, East/West split, North) and flat (`12°` East/West sawtooth) arrays.
   * Aligns PVGIS UTC timestamps (`:10/:30` offsets) to `Europe/Berlin` local time with DST handling and local `.npy` disk caching.
3. **Demand Synthesis (`build_hourly_load`):**
   * Generates base residential load from BDEW dynamic standard load profiles (`h0_dyn`) via `oemof.demand`.
   * Supports daytime occupancy load shifting (`09:00–16:00`), EV charging blocks (`+2,800 kWh/yr`), and temperature-weighted seasonal heat-pump curves (`+3,500 kWh/yr`), with automatic bill deduplication when existing appliances are already reflected in a user's monthly payment (`Abschlag`).
4. **LFP Battery Dispatch (`simulate_energy_flow`):**
   * Enforces an `85%` usable capacity window (`10%–95%` SoC), `0.5C` maximum charge/discharge power limit, and `96%` one-way efficiency (`~92.2%` round-trip).
5. **Marginal Battery Sizing (`recommend_battery_size`):**
   * Evaluates `0 / 5 / 10 / 15 kWh` storage tiers using 2026 German statutory EEG partial feed-in rates (`7.70 ct/kWh` up to `10 kWp`; `6.66 ct/kWh` pro-rata above `10 kWp`) and 0% VAT turnkey CAPEX bands (`§ 12 Abs. 3 UStG`).
   * Sizes the battery based on **incremental step-up payback** (`0 → 5 → 10 → 15 kWh`) rather than blended system payback to prevent battery oversizing.

## Benchmark Example (`PLZ 90522`, Medium South Roof, 4,200 kWh Base + EV)

| Battery Size | Turnkey CAPEX (0% VAT) | Self-Sufficiency | Self-Consumption | Annual Savings | Simple Payback |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0 kWh (PV Only)** | €11,088 – €13,860 | 21.2% | 14.4% | €1,153 – €1,284 | 8.6 – 12.0 yrs |
| **5 kWh LFP** | €13,588 – €18,060 | 39.2% | 26.6% | €1,451 – €1,692 | 8.0 – 12.4 yrs |
| **10 kWh LFP** | €15,088 – €21,060 | 54.9% | 37.3% | €1,712 – €2,050 | 7.4 – 12.3 yrs |
| **15 kWh LFP** | €16,888 – €24,060 | 69.1% | 47.0% | €1,947 – €2,373 | 7.1 – 12.4 yrs |

## Scope & Modeling Assumptions

* **Residential VAT Scope:** Capped at `150 m²` (`≤ 30 kWp`) to remain within Germany's statutory 0% VAT eligibility threshold.
* **Dispatch Strategy:** Rule-based self-consumption maximization; dynamic time-of-use tariff arbitrage (`§ 14a EnWG`) and negative EPEX spot-price curtailment (*Solarspitzengesetz*) are outside current scope.
* **Long-Term Economics:** Assumes constant annual yield and flat real electricity prices over the 20-year EEG horizon, including fixed 20-year O&M provisions (`€1,500` PV-only / `€2,000` hybrid).

## Local Setup

```bash
git clone [https://github.com/JayFulewar/](https://github.com/JayFulewar/)<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
streamlit run app.py
