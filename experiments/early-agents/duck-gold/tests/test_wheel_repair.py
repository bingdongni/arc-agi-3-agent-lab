"""Test the wheel-repair logic against a simulated truncated dataset."""
import os, sys, tempfile
from pathlib import Path

TEST_DIR = Path(tempfile.mkdtemp())
wheels = TEST_DIR / "input" / "ds" / "wheels"
wheels.mkdir(parents=True)
# simulate the truncated pybase64 (no .whl suffix)
truncated = wheels / "pybase64-1.4.3-cp312-cp312-manylinux1_x86_64.manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_"
truncated.write_bytes(b"PK fake wheel content")
# a normal wheel stays untouched
(wheels / "aiosignal-1.4.0-py3-none-any.whl").write_bytes(b"PK other")

# repair logic (mirrors notebook cell, with TEST_DIR substituted for /kaggle)
def repair(root_input: Path, fixed_dir: Path):
    fixed_dir.mkdir(parents=True, exist_ok=True)
    repaired = []
    for wheels_dir in root_input.rglob("wheels"):
        if not wheels_dir.is_dir():
            continue
        for f in wheels_dir.iterdir():
            if not f.is_file() or f.suffix == ".whl":
                continue
            name = f.name
            if "-" not in name:
                continue
            parts = name.split("-")
            if len(parts) < 3:
                continue
            dist_ver = "-".join(parts[:2])
            pyabi = "-".join(parts[2:4]) if len(parts) >= 4 else parts[2]
            plat = parts[4].split(".")[0] if len(parts) >= 5 else "manylinux_2_17_x86_64"
            new_name = f"{dist_ver}-{pyabi}-{plat}.whl"
            link = fixed_dir / new_name
            link.unlink(missing_ok=True)
            try:
                link.symlink_to(f)
            except OSError:
                import shutil
                shutil.copy2(f, link)
            repaired.append(new_name)
    return repaired

fixed = TEST_DIR / "working" / "wheels-fixed"
result = repair(TEST_DIR / "input", fixed)
print("repaired:", result)
assert result == ["pybase64-1.4.3-cp312-cp312-manylinux1_x86_64.whl"], result
target = fixed / result[0]
assert target.exists()
assert target.read_bytes() == b"PK fake wheel content"

# validate the wheel filename parses per PEP 427
from packaging.utils import parse_wheel_filename
dist, ver, build, tags = parse_wheel_filename(result[0])
print("parsed wheel:", dist, ver, {t.platform for t in tags})
print("wheel repair test PASSED")
