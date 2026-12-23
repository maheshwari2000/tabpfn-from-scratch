python - <<'PY'
from pathlib import Path

path = Path("data/raw/PS_20174392719_1491204439457_log.csv")

# Read original file
content = path.read_bytes()

# Find the actual PaySim CSV header
header = b"step,type,amount,nameOrig"
start = content.find(header)

if start == -1:
    raise ValueError("PaySim header not found. No changes made.")

# Preserve the original file
backup = path.with_suffix(".csv.backup")
backup.write_bytes(content)

# Keep only the actual CSV, starting at its header
path.write_bytes(content[start:])

print(f"Recovered CSV. Original backed up at: {backup}")
PY