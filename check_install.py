"""Quick self-check: run `python check_install.py` inside the venv before anything else.
Checks Python/MuJoCo/NumPy versions and runs the baseline walker for 24 steps (~15 s)."""
import json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ok = True
print(f"Python {sys.version.split()[0]}", "OK" if sys.version_info[:2] >= (3, 12) else "-> please use Python 3.12 or 3.13")
try:
    import mujoco, numpy
    print(f"mujoco {mujoco.__version__}", "OK" if mujoco.__version__ == "3.15.0" else "-> expected 3.15.0")
    print(f"numpy  {numpy.__version__}", "OK" if numpy.__version__ == "2.5.4" else "-> expected 2.5.4 (others usually fine)")
except ImportError as e:
    sys.exit(f"Missing package ({e}). Run: python -m pip install -r requirements.txt")

out = HERE / "my_baseline.json"
subprocess.run([sys.executable, str(HERE / "walker" / "planar_walk_live.py"), "--headless", "--steps", "24",
                "--metrics", str(out)], check=True, stdout=subprocess.DEVNULL)
mine = json.loads(out.read_text(encoding="utf-8"))
ref = json.loads((HERE / "expected_output" / "baseline_planar_walk_live_24steps.json").read_text(encoding="utf-8"))
for key in ["measured_touchdowns", "measured_steady_speed_m_s", "forward_displacement_m", "saturated_timesteps"]:
    a, b = mine[key], ref[key]
    same = abs(a - b) < 1e-3 * max(1, abs(b))
    ok &= same
    print(f"  {key:28s} yours {a:<10.4f} expected {b:<10.4f} {'OK' if same else 'DIFFERENT'}")
print("\nAll good: your setup reproduces our result." if ok else "\nSomething differs, see README section 'If results differ'.")
