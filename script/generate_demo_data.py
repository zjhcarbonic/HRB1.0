#!/usr/bin/env python3
"""Generate small demo dataset for GS-agent_improve project."""
import pandas as pd
import numpy as np
import os
import random

random.seed(42)
np.random.seed(42)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEMO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo_data")
os.makedirs(DEMO_DIR, exist_ok=True)

# Parameters
N_HYBRID = 200         # hybrid samples
N_MALE = 20            # male parents
N_FEMALE = 20          # female parents
N_MARKERS = 1000       # genetic markers
N_PREDICT = 20         # new prediction samples

# Generate marker IDs
marker_ids = [f"G_{random.randint(10000, 999999)}" for _ in range(N_MARKERS)]

# Generate sample IDs
hybrid_ids = [f"HYB_{i+1:03d}" for i in range(N_HYBRID)]
male_ids = [f"MALE_{i+1:03d}" for i in range(N_MALE)]
female_ids = [f"FEM_{i+1:03d}" for i in range(N_FEMALE)]
predict_ids = [f"PRED_{i+1:03d}" for i in range(N_PREDICT)]

# Allele codes
alleles = ["A", "T", "C", "G", "R", "Y", "S", "W", "K", "M"]

def generate_genotype(sample_ids, marker_ids, missing_rate=0.05):
    """Generate genotype data."""
    data = []
    for sid in sample_ids:
        row = [sid]
        for _ in marker_ids:
            if random.random() < missing_rate:
                row.append("N")
            else:
                row.append(random.choice(alleles[:4]))
        data.append(row)
    return pd.DataFrame(data, columns=["sample_id"] + marker_ids)

def generate_new_genotype(sample_ids, marker_ids, missing_rate=0.05):
    """Generate new prediction genotype data (E_* markers)."""
    e_markers = [f"E_{mid.split('_')[1]}" for mid in marker_ids]
    data = []
    for sid in sample_ids:
        row = [sid]
        for _ in marker_ids:
            if random.random() < missing_rate:
                row.append("N")
            else:
                row.append(random.choice(alleles[:4]))
        data.append(row)
    return pd.DataFrame(data, columns=["sample_id"] + e_markers)

# 1. Generate hybrid genotype (3355_F1_gwas.txt format)
print("Generating hybrid genotype...")
hybrid_geno = generate_genotype(hybrid_ids, marker_ids)
hybrid_geno.to_csv(os.path.join(DEMO_DIR, "demo_hybrid_genotype.txt"), sep="\t", index=False)
print(f"  -> {len(hybrid_ids)} samples, {N_MARKERS} markers")

# 2. Generate male parent genotype
print("Generating male parent genotype...")
male_geno = generate_genotype(male_ids, marker_ids)
male_geno.to_csv(os.path.join(DEMO_DIR, "demo_male_genotype.txt"), sep="\t", index=False)
print(f"  -> {len(male_ids)} samples, {N_MARKERS} markers")

# 3. Generate female parent genotype
print("Generating female parent genotype...")
female_geno = generate_genotype(female_ids, marker_ids)
female_geno.to_csv(os.path.join(DEMO_DIR, "demo_female_genotype.txt"), sep="\t", index=False)
print(f"  -> {len(female_ids)} samples, {N_MARKERS} markers")

# 4. Generate new prediction genotype
print("Generating new prediction genotype...")
predict_geno = generate_new_genotype(predict_ids, marker_ids)
predict_geno.to_csv(os.path.join(DEMO_DIR, "demo_new_predict_genotype.txt"), sep="\t", index=False)
print(f"  -> {len(predict_ids)} samples, {N_MARKERS} markers")

# 5. Generate phenotype data (3355_F1_traits.xlsx format)
print("Generating phenotype data...")
traits = ["PH", "Effect_spike", "Increase_Ckratio", "TKW", "GrainRate", "Vegetative_Stages", "Grain_number"]
pheno_rows = []
for i, sid in enumerate(hybrid_ids):
    male_id = male_ids[i % len(male_ids)]
    female_id = female_ids[i % len(female_ids)]
    row = {
        "year": 2024,
        "location": "Demo",
        "sample_code": f"DEMO_{i+1}",
        "sample_id": sid,
        "female_parent": female_id,
        "female_parent_group": "K12",
        "male_parent": male_id,
        "male_parent_group": "K10",
        "PH": round(np.random.uniform(80, 130), 1),
        "Effect_spike": round(np.random.uniform(15, 35), 2),
        "Increase_Ckratio": round(np.random.uniform(0, 30), 2),
        "yield_per": round(np.random.uniform(20, 40), 2),
        "TKW": round(np.random.uniform(22, 35), 1),
        "actual_TKW": round(np.random.uniform(22, 35), 1),
        "GrainRate": round(np.random.uniform(70, 95), 1),
        "Vegetative_Stages": round(np.random.uniform(80, 120), 1),
        "Grain_number": round(np.random.uniform(100, 250), 0),
        "Grain_length": round(np.random.uniform(5.0, 8.0), 2),
        "Grain_width": round(np.random.uniform(2.0, 4.0), 2),
        "Len_VS_Width": round(np.random.uniform(1.5, 3.5), 2),
    }
    pheno_rows.append(row)
pheno_df = pd.DataFrame(pheno_rows)
pheno_df.to_excel(os.path.join(DEMO_DIR, "demo_phenotypes.xlsx"), index=False)
print(f"  -> {len(hybrid_ids)} samples, {len(traits)} traits")

# 6. Generate environment data (3355_F1_temp.xlsx format)
print("Generating environment data...")
env_cols = ["sample_code", "sample_id"] + [f"D_{i}" for i in range(-15, 11)] + [f"N_{i}" for i in range(-15, 11)]
env_rows = []
for i, sid in enumerate(hybrid_ids):
    row = {"sample_code": f"DEMO_{i+1}", "sample_id": sid}
    for col in env_cols[2:]:
        row[col] = round(np.random.uniform(15, 40), 0)
    env_rows.append(row)
env_df = pd.DataFrame(env_rows, columns=env_cols)
env_df.to_excel(os.path.join(DEMO_DIR, "demo_environment.xlsx"), index=False)
print(f"  -> {len(hybrid_ids)} samples, {len(env_cols)-2} environment factors")

# 7. Generate temp_3400.xlsx format environment data
print("Generating temp_3400 format environment data...")
env2_cols = ["sample_id"] + [f"D_{i}" for i in range(-15, 11)] + [f"N_{i}" for i in range(-15, 11)]
env2_rows = []
for sid in hybrid_ids + predict_ids:
    row = {"sample_id": sid.replace("/", "_")}
    for col in env2_cols[1:]:
        row[col] = round(np.random.uniform(15, 40), 0)
    env2_rows.append(row)
env2_df = pd.DataFrame(env2_rows, columns=env2_cols)
env2_df.to_excel(os.path.join(DEMO_DIR, "demo_temp_3400.xlsx"), index=False)
print(f"  -> {len(hybrid_ids) + len(predict_ids)} samples, {len(env2_cols)-1} factors")

print("\nAll demo data generated successfully!")
print(f"Demo directory: {DEMO_DIR}")
for f in sorted(os.listdir(DEMO_DIR)):
    size = os.path.getsize(os.path.join(DEMO_DIR, f))
    print(f"  {f}: {size/1024:.1f} KB")