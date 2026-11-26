import time
from pathlib import Path

import pandas as pd

from revpilot.data.synthetic import generate
from revpilot.ingest import demo, olist, telco, xeducation

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
t0 = time.time()
f = olist.load(Path("data/raw"))
print("olist load s", round(time.time() - t0, 1))
print("leads", f.leads.shape, "account_months", f.account_months.shape, "sales", f.extra_tables["olist_sales"].shape)
print(f.leads.head(2).T)
print(f.monthly.to_string())
print(f.segment_monthly.head())
for n in f.quality_notes:
    print("-", n)
print(f.periods)
d = demo.funnel(generate())
print("demo", d.leads.shape, d.account_months.shape)
print(d.monthly.tail(5).to_string())
x, notes = xeducation.load(Path("data/raw"))
print(x.lead_source.value_counts().head(8).to_dict(), notes)
tc, notes = telco.load(Path("data/raw"))
print(tc.shape, notes)
