"""
Project settings in one place: folders, sites, event level, model horizons and random seed.

Every other module imports from here, so a change made here (for example the event level) is used everywhere.
The project root is found automatically: it is the folder that contains this `pm25/` package. In Databricks you
can also set the environment variable PM25_ROOT to the folder where the project was unpacked.
"""
import os

# ----------------------------------------------------------------------------- folders
ROOT = os.environ.get("PM25_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")
DASHBOARD = os.path.join(ROOT, "dashboard")

# one results folder per pipeline stage
OUT = {
    "acquisition": os.path.join(RESULTS, "01_data_acquisition"),
    "embedded": os.path.join(RESULTS, "02_embedded_processing"),
    "training": os.path.join(RESULTS, "03_model_training"),
    "evaluation": os.path.join(RESULTS, "04_model_evaluation"),
    "research": os.path.join(RESULTS, "05_research_questions"),
    "decision": os.path.join(RESULTS, "06_decision_making"),
    "twin": os.path.join(RESULTS, "07_digital_twin"),
}

# ----------------------------------------------------------------------------- constants
SEED = 42                     # every random step uses this seed, so results repeat exactly
EVENT_LEVEL = 20.0            # "high PM2.5 hour" at the World Trade Bridge: >= 20 ug/m3 (research level, not a health standard)
EARLY_WARNING_HORIZONS = [3, 6, 12, 24]   # the early-warning model forecasts these hours ahead
N_FOLDS = 5                   # time-ordered test blocks inside the test year
GAP_HOURS = 24                # hours left out between training and each test block (no leakage)
BOOT_REPS = 500               # paired block-bootstrap resamples for confidence intervals
BOOT_BLOCK = 168              # bootstrap block length (1 week) keeps neighbouring hours together

# ----------------------------------------------------------------------------- sites
SITES = {
    "world_trade_bridge": dict(
        name="World Trade Bridge (Laredo, TX)", folder="world_trade_bridge", tz="America/Chicago",
        years=(2024, 2025), test_year=2025, event_level=20.0, lat=27.60, lon=-99.55,
        monitor="TCEQ CAMS 313 (EPA 48-479-0313)", traffic="CBP average commercial wait (month x weekday x hour)"),
    "peace_bridge": dict(
        name="Peace Bridge (Buffalo, NY)", folder="peace_bridge", tz="America/New_York",
        years=(2014, 2015), test_year=2015, event_level=15.0, lat=42.91, lon=-78.90,
        monitor="NYSDEC near-road study, Busti Ave", traffic="real hourly truck counts (Peace Bridge Authority)"),
    "pacific_highway": dict(
        name="Pacific Highway (Blaine, WA)", folder="pacific_highway", tz="America/Los_Angeles",
        years=(2024, 2025), test_year=2025, event_level=10.0, lat=49.00, lon=-122.76,
        monitor="Washington Ecology, Blaine", traffic="real hourly truck counts + measured wait (Cascade Gateway)"),
}
WTB = SITES["world_trade_bridge"]
TZ = WTB["tz"]


def ensure(path):
    """Create a folder if needed and return it."""
    os.makedirs(path, exist_ok=True)
    return path
