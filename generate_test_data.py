"""
Generate 5 test Excel datasets for BAOS AI QA validation.
Each dataset represents a different operational scenario.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import random

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BERTH_CODES = ["NCQ1", "NCQ2", "NCQ3", "NCQ4", "NCQ5", "WQ1", "WQ2", "WQ3",
               "DBT1", "DBT2", "CBT1", "CBT2", "ROMBT1", "ROMBT2"]
TERMINALS = {
    "NCQ1": ("NCQ", "North Coal Quay"), "NCQ2": ("NCQ", "North Coal Quay"),
    "NCQ3": ("NCQ", "North Coal Quay"), "NCQ4": ("NCQ", "North Coal Quay"),
    "NCQ5": ("NCQ", "North Coal Quay"),
    "WQ1": ("WQ", "West Quay"), "WQ2": ("WQ", "West Quay"), "WQ3": ("WQ", "West Quay"),
    "DBT1": ("DBT", "Dry Bulk Terminal"), "DBT2": ("DBT", "Dry Bulk Terminal"),
    "CBT1": ("CBT", "Container Berth Terminal"), "CBT2": ("CBT", "Container Berth Terminal"),
    "ROMBT1": ("ROMBT", "RO-RO Multi Berth"), "ROMBT2": ("ROMBT", "RO-RO Multi Berth"),
}
VESSEL_TYPES = ["BULK CARRIER", "CONTAINER", "TANKER", "GENERAL CARGO", "RO-RO"]
CARGO_TYPES = ["COAL", "IRON ORE", "CONTAINER", "CRUDE OIL", "FERTILIZER",
               "GENERAL", "CEMENT", "GRAIN", "STEEL", "VEHICLES"]

random.seed(42)


def make_base_row(idx, berth_code, eosp_dt, vessel_type=None, loa=None, draft=None):
    """Create a single port-call record with native Python types."""
    tc, tn = TERMINALS[berth_code]
    vt = vessel_type or random.choice(VESSEL_TYPES)
    ct = random.choice(CARGO_TYPES)

    loa_val = loa if loa is not None else round(random.uniform(120, 280), 1)
    draft_val = draft if draft is not None else round(random.uniform(6, 14), 1)
    dwt_val = int(random.uniform(15000, 80000))

    pilot_wait_h = max(0.5, random.expovariate(1/3))
    pilot_to_berth_h = random.uniform(0.5, 2.0)
    berth_occ_h = max(4.0, random.lognormvariate(3.0, 0.5))
    unberth_h = random.uniform(0.5, 2.0)

    pob = eosp_dt + timedelta(hours=pilot_wait_h)
    all_fast = pob + timedelta(hours=pilot_to_berth_h)
    last_line = all_fast + timedelta(hours=berth_occ_h)
    cosp = last_line + timedelta(hours=unberth_h)

    return {
        "PortCode": "INCH",
        "Port": "Chennai",
        "TerminalCode": tc,
        "Terminal": tn,
        "BerthCode": berth_code,
        "Berth": berth_code,
        "IMO": f"IMO{9000000 + idx}",
        "VesselName": f"MV TEST VESSEL {idx:03d}",
        "VesselType": vt,
        "LOA": round(float(loa_val), 1),
        "ADraught": round(float(draft_val), 1),
        "DDraught": round(float(draft_val) - random.uniform(0, 1), 1),
        "DWT": dwt_val,
        "CargoType": ct,
        "CargoTons": int(random.uniform(5000, 60000)),
        "EOSP": eosp_dt.strftime("%Y-%m-%d %H:%M"),
        "POB": pob.strftime("%Y-%m-%d %H:%M"),
        "ALL FAST": all_fast.strftime("%Y-%m-%d %H:%M"),
        "LAST LINE": last_line.strftime("%Y-%m-%d %H:%M"),
        "COSP": cosp.strftime("%Y-%m-%d %H:%M"),
    }


# ═══════════ Dataset 1: Normal Operations ════════════════════════════════════
print("Generating Dataset 1: Normal Operations...")
rows = []
base_date = datetime(2025, 7, 1, 6, 0)
for i in range(200):
    berth = random.choice(BERTH_CODES)
    eosp = base_date + timedelta(hours=random.uniform(0, 180 * 24))
    rows.append(make_base_row(i, berth, eosp))
df1 = pd.DataFrame(rows)
df1.to_excel(os.path.join(OUTPUT_DIR, "dataset_1_normal_ops.xlsx"), index=False)

# ═══════════ Dataset 2: Congestion Scenario ═══════════════════════════════════
print("Generating Dataset 2: Congestion Scenario...")
rows = []
base_date = datetime(2025, 8, 1, 0, 0)
for i in range(300):
    berth = random.choice(BERTH_CODES[:8])
    day_offset = random.choice([0, 1, 2, 3, 4])
    hour_offset = random.uniform(0, 18)
    eosp = base_date + timedelta(days=day_offset, hours=hour_offset)
    rows.append(make_base_row(i + 1000, berth, eosp))
df2 = pd.DataFrame(rows)
df2.to_excel(os.path.join(OUTPUT_DIR, "dataset_2_congestion.xlsx"), index=False)

# ═══════════ Dataset 3: Large Draft Constraint ════════════════════════════════
print("Generating Dataset 3: Large Draft Constraint...")
rows = []
base_date = datetime(2025, 9, 1, 6, 0)
for i in range(150):
    berth = random.choice(BERTH_CODES)
    eosp = base_date + timedelta(hours=random.uniform(0, 90 * 24))
    if random.random() < 0.4:
        draft = round(random.uniform(12.5, 16.0), 1)
        loa = round(random.uniform(220, 320), 1)
        vt = random.choice(["BULK CARRIER", "TANKER"])
    else:
        draft = round(random.uniform(6, 11), 1)
        loa = round(random.uniform(120, 220), 1)
        vt = None
    rows.append(make_base_row(i + 2000, berth, eosp, vessel_type=vt, loa=loa, draft=draft))
df3 = pd.DataFrame(rows)
df3.to_excel(os.path.join(OUTPUT_DIR, "dataset_3_large_draft.xlsx"), index=False)

# ═══════════ Dataset 4: Equipment Constraint ═════════════════════════════════
print("Generating Dataset 4: Equipment Constraint...")
rows = []
base_date = datetime(2025, 10, 1, 6, 0)
for i in range(180):
    eosp = base_date + timedelta(hours=random.uniform(0, 120 * 24))
    if random.random() < 0.3:
        vt = random.choice(["RO-RO", "CONTAINER"])
        berth = random.choice(["ROMBT1", "ROMBT2"]) if vt == "RO-RO" else random.choice(["CBT1", "CBT2"])
    else:
        berth = random.choice(BERTH_CODES[:10])
        vt = random.choice(["BULK CARRIER", "TANKER", "GENERAL CARGO"])
    rows.append(make_base_row(i + 3000, berth, eosp, vessel_type=vt))
df4 = pd.DataFrame(rows)
df4.to_excel(os.path.join(OUTPUT_DIR, "dataset_4_equipment_constraint.xlsx"), index=False)

# ═══════════ Dataset 5: Mixed Priority ════════════════════════════════════════
print("Generating Dataset 5: Mixed Priority...")
rows = []
base_date = datetime(2025, 11, 1, 6, 0)
priorities = ["HIGH", "MEDIUM", "LOW"]
weights = [0.2, 0.5, 0.3]
for i in range(250):
    berth = random.choice(BERTH_CODES)
    eosp = base_date + timedelta(hours=random.uniform(0, 150 * 24))
    row = make_base_row(i + 4000, berth, eosp)
    priority = random.choices(priorities, weights=weights, k=1)[0]
    row["Priority"] = priority
    row["ContractRank"] = {"HIGH": 1, "MEDIUM": 2, "LOW": 3}[priority]
    if priority == "HIGH":
        row["DemurrageCostPerHr"] = int(random.uniform(500, 5000))
    else:
        row["DemurrageCostPerHr"] = int(random.uniform(100, 1500))
    rows.append(row)
df5 = pd.DataFrame(rows)
df5.to_excel(os.path.join(OUTPUT_DIR, "dataset_5_mixed_priority.xlsx"), index=False)

print(f"\n✅ All 5 datasets generated in: {OUTPUT_DIR}")
print(f"   dataset_1_normal_ops.xlsx           — {len(df1)} records")
print(f"   dataset_2_congestion.xlsx           — {len(df2)} records")
print(f"   dataset_3_large_draft.xlsx          — {len(df3)} records")
print(f"   dataset_4_equipment_constraint.xlsx — {len(df4)} records")
print(f"   dataset_5_mixed_priority.xlsx       — {len(df5)} records")
