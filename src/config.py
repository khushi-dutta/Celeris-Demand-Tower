"""Configuration constants and canonical schemas for Celeris Automobili Control Tower."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "student_data"
OUTPUT_DIR = ROOT_DIR / "outputs"

TRAIN_START = "2019-01"
TRAIN_END = "2026-10"
TEST_START = "2026-11"
TEST_END = "2028-05"
FORECAST_HORIZON = 19

CANONICAL_REGIONS = [
    "North America",
    "Europe",
    "Asia Pacific",
    "India",
    "Latin America",
    "Middle East & Africa",
]

REGION_ALIASES = {
    "north america": "North America",
    "n. america": "North America",
    "na": "North America",
    "europe": "Europe",
    "eu": "Europe",
    "asia pacific": "Asia Pacific",
    "asia-pacific": "Asia Pacific",
    "apac": "Asia Pacific",
    "india": "India",
    "latin america": "Latin America",
    "latin-america": "Latin America",
    "latam": "Latin America",
    "middle east & africa": "Middle East & Africa",
    "middle east and africa": "Middle East & Africa",
    "me&a": "Middle East & Africa",
    "mea": "Middle East & Africa",
}

CANONICAL_CHANNELS = [
    "Direct OEM",
    "Tier-1 Distributor",
    "Aftermarket",
    "Export",
]

CHANNEL_ALIASES = {
    "direct oem": "Direct OEM",
    "direct-oem": "Direct OEM",
    "oem direct": "Direct OEM",
    "tier-1 distributor": "Tier-1 Distributor",
    "tier 1 distributor": "Tier-1 Distributor",
    "t1 distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket",
    "after-market": "Aftermarket",
    "export": "Export",
}

CANONICAL_CUSTOMERS = [
    "Apex Tier One",
    "Atlas Mideast Components",
    "Crestline Manufacturing",
    "Falcon Gulf Motors",
    "Helios Auto Parts",
    "Kestrel Mobility",
    "Meridian Assembly",
    "Nexon Motor Group",
    "Orion Driveline",
    "Quantum Drive Systems",
    "Solaris Automotive",
    "Vantara Auto",
]

MACRO_FEATURES = [
    "ISM_Manufacturing_PMI",
    "Auto_Production_YoY_Pct",
    "Vehicle_Inventory_Days",
    "Raw_Material_Cost_Index",
    "New_Vehicle_Orders_Index",
    "Industrial_Util_Rate_Pct",
    "Fuel_Price_Index",
    "EV_Adoption_Index",
]
