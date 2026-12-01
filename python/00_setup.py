# %% Install packages (run once in a terminal)
# python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
# pip install -r requirements.txt
# python generate_data.py          # writes the shared CSVs to ./data

# %% Check the environment
import importlib
import sys
from pathlib import Path

PACKAGES = ["pandas", "numpy", "scipy", "statsmodels", "sklearn", "matplotlib",
            "lifelines", "linearmodels", "statsforecast", "xgboost", "simpy", "pandera"]
print("Python", sys.version.split()[0])
for name in PACKAGES:
    try:
        mod = importlib.import_module(name)
        print(f"  ok  {name:14s} {getattr(mod, '__version__', '')}")
    except ImportError:
        print(f"  --  {name:14s} missing: pip install {name}")

# %% Project conventions used by every script
DATA = Path("data")  # shared CSVs (same files the R scripts read)
OUT = Path("output")  # figures and tables written here
OUT.mkdir(exist_ok=True)
SEED = 2026  # set seeds so results are reproducible
print("Data files:", sorted(p.name for p in DATA.glob("*.csv")))
