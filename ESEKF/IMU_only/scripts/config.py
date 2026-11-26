import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # imu_only/

RAW_IMU_RECS_DIR = PROJECT_ROOT.parent / "csv_files_of_neon_recordings"
OUTPUT_DIR = PROJECT_ROOT / "out"
FILTER_OUTPUT_FILE = OUTPUT_DIR / "plottable_filter_output.csv"

# dilled functions, discrete time (used by the filter) and continuous time (observability)
DISCRETE_FILTER_FUNCS_FILE = OUTPUT_DIR / "discrete_filter_funcs.pkl"
CONTINUOUS_FILTER_FUNCS_FILE = OUTPUT_DIR / "continuous_filter_funcs.pkl"

# files the dilled filter functions are derived from, if one of them changes,
# both pkl are outdated and dill_kinematics_and_matrices.py has to run again
FILTER_FUNCS_SOURCES = [
    PROJECT_ROOT / "modules" / "definitions" / "constants.py",
    PROJECT_ROOT / "modules" / "definitions" / "esekf_defs.py",
    PROJECT_ROOT / "modules" / "definitions" / "math_helper_funcs.py",
    PROJECT_ROOT / "modules" / "definitions" / "imu_kinematics_sym.py",
    PROJECT_ROOT / "modules" / "definitions" / "speaker_kinematics_sym.py",
    PROJECT_ROOT / "scripts" / "dill_kinematics_and_matrices.py",
]

# make `import modules` work everywhere that imports this config
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
