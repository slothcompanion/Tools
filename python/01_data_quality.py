# %% Load and profile
import pandas as pd
import pandera.pandas as pa

df = pd.read_csv("data/customers.csv", parse_dates=["signup_date"])
print(df.shape)
print(df.dtypes)
profile = pd.DataFrame(
    {
        "missing": df.isna().sum(),
        "pct_missing": (df.isna().mean() * 100).round(2),
        "distinct": df.nunique(),
    }
)
print(profile)

# %% Rule-based quality checks (completeness, validity, uniqueness)
checks = {
    "duplicate customer_id": int(df["customer_id"].duplicated().sum()),
    "missing monthly_spend": int(df["monthly_spend"].isna().sum()),
    "negative monthly_spend": int((df["monthly_spend"] < 0).sum()),
    "nps outside -100..100": int((~df["nps"].between(-100, 100)).sum()),
    "signup in the future": int((df["signup_date"] > pd.Timestamp.today()).sum()),
}
print(pd.Series(checks, name="failing_rows"))

# %% Declarative schema validation (fails loudly, lists every bad row)
schema = pa.DataFrameSchema(
    {
        "customer_id": pa.Column(str, unique=True),
        "segment": pa.Column(str, pa.Check.isin(["Consumer", "SMB", "Enterprise"])),
        "monthly_spend": pa.Column(float, pa.Check.ge(0), nullable=False),
        "nps": pa.Column(int, pa.Check.in_range(-100, 100)),
        "churned": pa.Column(int, pa.Check.isin([0, 1])),
    }
)
try:
    schema.validate(df, lazy=True)
except pa.errors.SchemaErrors as err:
    print(err.failure_cases[["column", "check", "failure_case"]].head(10))

# %% Clean, and log what changed (keep an audit trail)
clean = (
    df.drop_duplicates("customer_id")
    .assign(monthly_spend=lambda d: d["monthly_spend"].where(d["monthly_spend"] >= 0))
    .dropna(subset=["monthly_spend"])
)
print(f"Rows: {len(df)} -> {len(clean)} ({len(df) - len(clean)} removed)")
clean.to_csv("data/customers_clean.csv", index=False)
