from pathlib import Path
p=Path("/kaggle/input/datasets")
for a in sorted(p.rglob("*")):
    print(a, a.stat().st_size if a.is_file() else "(dir)")
