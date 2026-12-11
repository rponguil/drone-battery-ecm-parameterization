"""Build scripts/run_nb04.py from notebooks/04_battery_model.ipynb (run from the repository root).

Cells are extracted from the notebook JSON, never re-typed, so the script cannot
drift from the notebook it claims to run.
"""
import json

nb = json.load(open("notebooks/04_battery_model.ipynb"))
parts = ["import os\nos.chdir('notebooks')\nimport matplotlib\nmatplotlib.use('Agg')\n"]
for c in nb["cells"]:
    if c["cell_type"] == "code":
        parts.append("".join(c["source"]))
parts.append("\nprint('NB04_DONE', flush=True)\n")
open("scripts/run_nb04.py", "w").write("\n\n".join(parts))
print("wrote scripts/run_nb04.py")
