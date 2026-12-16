"""Build the submission archive dist/Team10_Egyptian_Real_Estate.zip.

Run from the project root after the final edits:  python docs/make_zip.py
Leaves out the virtual environment, caches and the unused backup dataset.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", ".claude", "__pycache__", ".ipynb_checkpoints", "dist", ".git"}
SKIP = {Path("data/raw/egyptian_listings"), Path("models/_tmp_size.joblib")}
TOP = "Egyptian_Real_Estate_Price_Intelligence"
out = ROOT / "dist" / "Team10_Egyptian_Real_Estate.zip"
out.parent.mkdir(exist_ok=True)

n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if p.is_dir() or any(part in SKIP_DIRS for part in rel.parts) or any(rel == s or s in rel.parents for s in SKIP):
            continue
        z.write(p, f"{TOP}/{rel.as_posix()}")
        n += 1
print(f"wrote {out} ({n} files, {out.stat().st_size / 1e6:.1f} MB)")
