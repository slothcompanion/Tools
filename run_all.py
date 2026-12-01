"""Run every Python module in order, stopping at the first failure."""

import subprocess, sys
from pathlib import Path

scripts = sorted(Path("python").glob("[0-9][0-9]_*.py"))
for s in scripts:
    print(f"\n=== {s.name}")
    subprocess.run([sys.executable, str(s)], check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q", "python/tests"], check=True)
