import pandas as pd

LB = '='*100

def p(obj):
    print(obj)
    print(LB)

raw = pd.read_csv("preprocessing/messy_tickets.csv", dtype=str, keep_default_na=False)
data = pd.read_csv("preprocessing/messy_tickets.csv")

p(f"Raw NA: \n {raw.isna().sum()}")
p(f"Data NA: \n {data.isna().sum()}")

p(f"Raw Count: \n {raw.nunique()}")