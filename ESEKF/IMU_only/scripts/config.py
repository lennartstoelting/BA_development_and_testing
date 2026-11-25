import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # imu_only/

RAW_imu_RECS_DIR = PROJECT_ROOT.parent / "csv_files_of_neon_recordings"
OUTPUT_DIR = PROJECT_ROOT / "out"
FILTER_OUTPUT_FILE = OUTPUT_DIR / "plottable_filter_output.csv"

FILTER_FUNCS_FILE = OUTPUT_DIR / "filter_funcs_imu_only.pkl"
DYNAMIC_FILTER_FUNCS_FILE = OUTPUT_DIR / "filter_funcs_dynamic.pkl"

# files the dilled filter functions are derived from, if one of them changes,
# the pkl is outdated and dill_kinematics_and_matrices.py has to run again
FILTER_FUNCS_SOURCES = [
    PROJECT_ROOT / "modules" / "constants.py",
    PROJECT_ROOT / "modules" / "esekf_defs.py",
    PROJECT_ROOT / "modules" / "math_helper_funcs.py",
    PROJECT_ROOT / "modules" / "imu_kinematics_sym.py",
    PROJECT_ROOT / "modules" / "speaker_kinematics_sym.py",
    PROJECT_ROOT / "scripts" / "dill_kinematics_and_matrices.py",
]

# make `import modules` work everywhere that imports this config
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
