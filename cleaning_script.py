import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

RAW_CSV = "diabetic_data.csv"          
CLEAN_CSV = "diabetic_data_clean.csv"  
CLEAN_REPORT = "cleaning_report.csv"
DROP_COL_MISSING_THRESH = 0.7  # drop cols with >70% missing
NUMERIC_IMPUTE_METHOD = "median"

df = pd.read_csv(RAW_CSV, low_memory=False)
orig_rows = len(df)
print(f"Loaded {orig_rows} rows, {len(df.columns)} columns")

# Replace common missing markers with NaN
df.replace("?", pd.NA, inplace=True)
df.replace("", pd.NA, inplace=True)

missing_pct = df.isna().mean().sort_values(ascending=False)
missing_pct.to_csv(CLEAN_REPORT)
print("Saved missing% report to", CLEAN_REPORT)

# Drop columns with too many missing values
to_drop = missing_pct[missing_pct > DROP_COL_MISSING_THRESH].index.tolist()
if to_drop:
    print(f"Dropping {len(to_drop)} columns (>{int(DROP_COL_MISSING_THRESH*100)}% missing): {to_drop}")
    df.drop(columns=to_drop, inplace=True)

# Drop exact duplicate rows
before_dup = len(df)
df.drop_duplicates(inplace=True)
print(f"Dropped {before_dup - len(df)} duplicate rows")

if "gender" in df.columns:
    df["gender"] = df["gender"].astype(str).str.strip()
    df["gender"] = df["gender"].replace({
        "Female": "F", "Male": "M",
        "female": "F", "male": "M",
        "None": pd.NA
    })
   
    df.loc[~df["gender"].isin(["F", "M"]), "gender"] = pd.NA
    before_gender = len(df)
    df = df[df["gender"].notna()]
    print(f"Dropped {before_gender - len(df)} rows with invalid gender")

# Convert age ranges to numeric midpoint 
if "age" in df.columns:
    ages = df["age"].astype(str).str.extract(r"(\d+)-(\d+)")
    if ages.shape[1] == 2:
        df["age_mid"] = ages.astype(float).mean(axis=1)
    else:
        df["age_mid"] = pd.NA

numeric_cols_guess = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses"
]
numeric_cols = [c for c in numeric_cols_guess if c in df.columns]
for c in numeric_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")
    if NUMERIC_IMPUTE_METHOD == "median":
        med = df[c].median()
        df[c].fillna(med, inplace=True)

cat_cols_guess = ["race", "A1Cresult", "max_glu_serum", "change", "diabetesMed"]
cat_cols = [c for c in cat_cols_guess if c in df.columns]
for c in cat_cols:
    if df[c].isna().any():
        try:
            mode = df[c].mode(dropna=True).iloc[0]
            df[c].fillna(mode, inplace=True)
        except Exception:
            pass

if "readmitted" in df.columns:
    df["readmitted_flag"] = df["readmitted"].apply(lambda x: 0 if str(x).strip().upper() == "NO" else 1)
    # If you want to distinguish <30 vs >30, you can create another column:
    df["readmitted_short"] = df["readmitted"].apply(lambda x: 1 if str(x).strip() == "<30" else 0)


if "readmitted_flag" in df.columns:
    before = len(df)
    df = df[df["readmitted_flag"].notna()]
    print(f"Dropped {before - len(df)} rows with missing target")

final_missing = df.isna().sum().sort_values(ascending=False)
print("Top missing after cleaning:\n", final_missing.head(10))

df.to_csv(CLEAN_CSV, index=False)
print(f"Saved cleaned dataset to {CLEAN_CSV} ({len(df)} rows)")


