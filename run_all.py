"""Re-create every submission file from data/variant_0, then check the formats.

Usage (from the repository root, with the venv active):  python run_all.py
"""
import runpy
import sys

for script in ["src/part_a_churn.py", "src/part_b_usage.py", "src/part_c_messages.py"]:
    print(f"\n===== {script} =====")
    runpy.run_path(script, run_name="__main__")

sys.path.insert(0, "src")
from check_outputs import check  # noqa: E402

print("\n===== format check =====")
raise SystemExit(0 if check() else 1)
