"""Smoke test: the in-process wrapper must reproduce the CLI's 150 / 14 Hz."""
import sys
from pathlib import Path as _P; import os as _os
ROOT = _P(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); _os.chdir(ROOT)
from flyfea.brain.fly import FlyJudge

fly = FlyJudge()
print(f"network loaded in {fly.load_s:.1f} s: {fly.net.n:,} neurons, "
      f"{len(fly.sugar)} sugar, {len(fly.bitter)} bitter, MN9 idx {fly.mn9.tolist()}")

a = fly.poke(150, 0, trials=5, seed=0, tag="phase2_sugar")
print(f"sugar only     : MN9 R={a.mn9_r:6.1f} Hz  L={a.mn9_l:6.1f} Hz  ({a.wall_s:.1f} s)")
b = fly.poke(150, 150, trials=5, seed=0, tag="phase2_sugar_bitter")
print(f"sugar + bitter : MN9 R={b.mn9_r:6.1f} Hz  L={b.mn9_l:6.1f} Hz  ({b.wall_s:.1f} s)")

ok = abs(a.mn9_r - 150.0) < 5 and abs(b.mn9_r - 14.4) < 5
print("GATE:", "PASS" if ok else "FAIL")
