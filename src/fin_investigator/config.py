"""Configuration defaults and constants for FinInvestigator."""

from pathlib import Path

DEFAULT_DB_PATH = Path("data/fin_investigator.duckdb")
DEFAULT_SEED = 42
DEFAULT_FDR_ALPHA = 0.05
DEFAULT_UBO_THRESHOLD = 0.25
DEFAULT_REWIRING_ITERATIONS = 100
DEFAULT_PERMUTATIONS = 200

# Nigrini (2012) Mean Absolute Deviation (MAD) conformity bands
BENFORD_MAD_BANDS = {
    "first_digit": [
        (0.006, "Close conformity"),
        (0.012, "Acceptable conformity"),
        (0.015, "Marginally acceptable conformity"),
        (float("inf"), "Nonconformity"),
    ],
    "second_digit": [
        (0.008, "Close conformity"),
        (0.010, "Acceptable conformity"),
        (0.012, "Marginally acceptable conformity"),
        (float("inf"), "Nonconformity"),
    ],
    "first_two_digits": [
        (0.0012, "Close conformity"),
        (0.0018, "Acceptable conformity"),
        (0.0022, "Marginally acceptable conformity"),
        (float("inf"), "Nonconformity"),
    ],
}
