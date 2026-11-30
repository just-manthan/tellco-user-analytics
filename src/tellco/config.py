"""Central configuration: column names, application groups and defaults.

Every module imports column names from here so that a schema change only
needs to be made in one place.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Identifier / categorical columns
# --------------------------------------------------------------------------- #
BEARER_ID = "Bearer Id"
MSISDN = "MSISDN/Number"
IMSI = "IMSI"
IMEI = "IMEI"
START = "Start"
END = "End"
LAST_LOCATION = "Last Location Name"
HANDSET_MANUFACTURER = "Handset Manufacturer"
HANDSET_TYPE = "Handset Type"

DURATION_MS = "Dur. (ms)"
TOTAL_DL = "Total DL (Bytes)"
TOTAL_UL = "Total UL (Bytes)"

# Network experience columns (Task 3)
TCP_DL = "TCP DL Retrans. Vol (Bytes)"
TCP_UL = "TCP UL Retrans. Vol (Bytes)"
RTT_DL = "Avg RTT DL (ms)"
RTT_UL = "Avg RTT UL (ms)"
TP_DL = "Avg Bearer TP DL (kbps)"
TP_UL = "Avg Bearer TP UL (kbps)"

ID_COLUMNS = [BEARER_ID, MSISDN, IMSI, IMEI]
CATEGORICAL_COLUMNS = [LAST_LOCATION, HANDSET_MANUFACTURER, HANDSET_TYPE]
DATETIME_COLUMNS = [START, END]

# --------------------------------------------------------------------------- #
# Applications tracked in the xDR (Task 1.1)
# --------------------------------------------------------------------------- #
APPLICATIONS = {
    "Social Media": ("Social Media DL (Bytes)", "Social Media UL (Bytes)"),
    "Google": ("Google DL (Bytes)", "Google UL (Bytes)"),
    "Email": ("Email DL (Bytes)", "Email UL (Bytes)"),
    "Youtube": ("Youtube DL (Bytes)", "Youtube UL (Bytes)"),
    "Netflix": ("Netflix DL (Bytes)", "Netflix UL (Bytes)"),
    "Gaming": ("Gaming DL (Bytes)", "Gaming UL (Bytes)"),
    "Other": ("Other DL (Bytes)", "Other UL (Bytes)"),
}
APP_NAMES = list(APPLICATIONS)

# The raw file has used slightly different spellings across releases.  The
# loader normalises any of these aliases onto the canonical names above.
COLUMN_ALIASES = {
    "bearer id": BEARER_ID,
    "Bearer id": BEARER_ID,
    "MSISDN": MSISDN,
    "YouTube DL (Bytes)": "Youtube DL (Bytes)",
    "YouTube UL (Bytes)": "Youtube UL (Bytes)",
    "Other DL": "Other DL (Bytes)",
    "Other UL": "Other UL (Bytes)",
}

# --------------------------------------------------------------------------- #
# Full raw schema (55 columns) – used by the synthetic generator & validator
# --------------------------------------------------------------------------- #
RAW_COLUMNS = [
    BEARER_ID, START, "Start ms", END, "End ms", DURATION_MS, IMSI, MSISDN, IMEI,
    LAST_LOCATION, RTT_DL, RTT_UL, TP_DL, TP_UL, TCP_DL, TCP_UL,
    "DL TP < 50 Kbps (%)", "50 Kbps < DL TP < 250 Kbps (%)",
    "250 Kbps < DL TP < 1 Mbps (%)", "DL TP > 1 Mbps (%)",
    "UL TP < 10 Kbps (%)", "10 Kbps < UL TP < 50 Kbps (%)",
    "50 Kbps < UL TP < 300 Kbps (%)", "UL TP > 300 Kbps (%)",
    "HTTP DL (Bytes)", "HTTP UL (Bytes)",
    "Activity Duration DL (ms)", "Activity Duration UL (ms)", "Dur. (ms).1",
    HANDSET_MANUFACTURER, HANDSET_TYPE,
    "Nb of sec with 125000B < Vol DL", "Nb of sec with 1250B < Vol UL < 6250B",
    "Nb of sec with 31250B < Vol DL < 125000B", "Nb of sec with 37500B < Vol UL",
    "Nb of sec with 6250B < Vol DL < 31250B", "Nb of sec with 6250B < Vol UL < 37500B",
    "Nb of sec with Vol DL < 6250B", "Nb of sec with Vol UL < 1250B",
    *[c for pair in APPLICATIONS.values() for c in pair],
    TOTAL_DL, TOTAL_UL,
]

REQUIRED_COLUMNS = [
    BEARER_ID, MSISDN, DURATION_MS, HANDSET_MANUFACTURER, HANDSET_TYPE,
    TOTAL_DL, TOTAL_UL, TCP_DL, TCP_UL, RTT_DL, RTT_UL, TP_DL, TP_UL,
    *[c for pair in APPLICATIONS.values() for c in pair],
]

# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
UNDEFINED_LABEL = "undefined"
# Huawei B5xx / E5xxx models are 4G home routers / mobile hotspots, not phones
ROUTER_PATTERN = r"Huawei (B5\d\d|E5\d\d\d)"

# Outputs are written relative to the current working directory (the repo root
# when run from a clone) unless TELLCO_HOME is set.
PROJECT_ROOT = Path(os.environ.get("TELLCO_HOME", Path.cwd()))
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_FEATURE_STORE = PROJECT_ROOT / "feature_store" / "features.db"
DEFAULT_RAW_DATA = PROJECT_ROOT / "data" / "raw" / "telcom_data.xlsx"
