# The shared dataset: TicketTagger eval set

> [all functions](README.md)

Every file in this folder uses this one dataset, so results are comparable from file to file. It's a small **support-ticket classification eval set**, the kind you build in **S1/S5 (TicketTagger)**: each row is one model prediction for one ticket.

## Load it

```python
import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 45)

df = pd.read_csv("tickets.csv")      # 32 rows — see 00_dataset.md
teams = pd.read_csv("teams.csv")     # 4-row lookup table (label → team, SLA)
```

`tickets.csv` and `teams.csv` are in this folder. `make_dataset.py` (below) rebuilds them.

## Columns

| Column | Meaning |
|---|---|
| `ticket_id` | ticket ID (`T001`–`T030`) |
| `created_at` | timestamp as text (`2026-11-01 09:12`); parse with `pd.to_datetime` |
| `channel` | `email`, `chat`, `facebook` |
| `lang` | `en` or `banglish` (romanized Bangla) |
| `text` | the ticket text |
| `gold` | human label: `account`, `billing`, `delivery`, `technical`, or **missing** (not yet labelled) |
| `pred` | model prediction |
| `confidence` | model confidence 0–1 |
| `model` | `tfidf` (classic baseline) or `llm` |
| `latency_ms` | request latency; **missing** once (timeout) |
| `tokens` | LLM tokens used (0 for tfidf) |
| `cost_usd` | request cost (0 for tfidf) |
| `tags` | pipe-separated tags (`refund\|urgent`), **missing** for 4 tickets |

## Built-in traps (on purpose)

| Trap | Where | Shown in |
|---|---|---|
| Exact duplicate row | T007 appears twice | `drop_duplicates`, `merge(validate=)` |
| Same ticket, two models | T015 scored by tfidf **and** llm | `drop_duplicates(subset=, keep=)`, `merge` |
| Unlabelled rows | `gold` missing for T025, T030 | `dropna`, `value_counts(dropna=)`, `groupby(dropna=)` |
| Missing number | `latency_ms` missing for T021 | `fillna`, `sort_values(na_position=)` |
| Missing tags | 4 rows | `str.split`, `explode` |
| Lookup gap | `teams` has no `technical` row but has an unused `returns` row | `merge(how=)` |

## Fact sheet (computed, for checking your own results)

- 32 rows · 31 unique rows · 30 unique ticket IDs
- missing values: {'gold': 2, 'latency_ms': 1, 'tags': 4}
- models: {'llm': 17, 'tfidf': 15} · languages: {'en': 21, 'banglish': 11} · channels: {'email': 13, 'chat': 11, 'facebook': 8}
- labelled rows: 30, correct: 24 (accuracy 0.800)
- per model: llm 14/16, tfidf 10/14

## Full table

```
   ticket_id        created_at   channel      lang                                       text       gold       pred  confidence  model  latency_ms  tokens  cost_usd                     tags
0       T001  2026-11-01 09:12     email        en         Refund not received for order 1043    billing    billing        0.92  tfidf        12.0       0   0.00000            refund|urgent
1       T002  2026-11-01 10:05      chat  banglish                amar parcel ekhono ashe nai   delivery   delivery        0.81    llm       640.0     210   0.00042                     late
2       T003  2026-11-01 14:40  facebook  banglish         password reset link kaj kortese na    account    account        0.77    llm       710.0     230   0.00046                    login
3       T004  2026-11-02 08:55     email        en           App crashes when I open the cart  technical  technical        0.88  tfidf         9.0       0   0.00000                crash|app
4       T005  2026-11-02 11:20      chat        en                Charged twice for one order    billing    billing        0.95  tfidf        11.0       0   0.00000  refund|duplicate-charge
5       T006  2026-11-02 16:03  facebook  banglish            delivery charge eto beshi keno?    billing   delivery        0.55  tfidf        10.0       0   0.00000                  pricing
6       T007  2026-11-03 09:30     email        en             Cannot log in after the update    account    account        0.83    llm       690.0     220   0.00044                login|app
7       T007  2026-11-03 09:30     email        en             Cannot log in after the update    account    account        0.83    llm       690.0     220   0.00044                login|app
8       T008  2026-11-03 12:15      chat  banglish                    order cancel korte chai    billing    billing        0.62    llm       760.0     240   0.00048                      NaN
9       T009  2026-11-03 18:45     email        en  Package marked delivered but not received   delivery   delivery        0.90    llm       820.0     260   0.00052              late|urgent
10      T010  2026-11-04 10:10  facebook        en                        Where is my order??   delivery   delivery        0.86  tfidf         8.0       0   0.00000                     late
11      T011  2026-11-04 13:25      chat  banglish                   bkash payment fail hoise    billing  technical        0.48  tfidf        12.0       0   0.00000                  payment
12      T012  2026-11-04 15:50     email        en                   Please delete my account    account    account        0.91  tfidf         9.0       0   0.00000                      NaN
13      T013  2026-11-05 09:05      chat        en              Checkout page shows error 500  technical  technical        0.93    llm       680.0     215   0.00043           error-code|app
14      T014  2026-11-05 11:40  facebook  banglish           product vul ashche, change korbo   delivery    billing        0.51    llm       900.0     280   0.00056               wrong-item
15      T015  2026-11-05 17:20     email        en                    Invoice amount is wrong    billing    billing        0.87  tfidf        10.0       0   0.00000                  invoice
16      T015  2026-11-05 17:20     email        en                    Invoice amount is wrong    billing    billing        0.94    llm       700.0     225   0.00045                  invoice
17      T016  2026-11-06 08:30      chat        en                          OTP never arrives    account  technical        0.58  tfidf        11.0       0   0.00000                login|otp
18      T017  2026-11-06 10:45     email  banglish                     rider phone dhorche na   delivery   delivery        0.79    llm       650.0     205   0.00041                     late
19      T018  2026-11-06 14:00  facebook        en                  Discount code not applied    billing    billing        0.74  tfidf         9.0       0   0.00000                  pricing
20      T019  2026-11-07 09:50      chat  banglish                         app e login hoy na    account    account        0.69    llm       730.0     235   0.00047                login|app
21      T020  2026-11-07 12:35     email        en                       Item arrived damaged   delivery   delivery        0.89  tfidf        10.0       0   0.00000        wrong-item|urgent
22      T021  2026-11-07 19:10      chat        en                    Site is very slow today  technical  technical        0.66    llm         NaN     190   0.00038                      app
23      T022  2026-11-08 08:20  facebook  banglish                      taka ferot pabo kobe?    billing    billing        0.72    llm       770.0     245   0.00049                   refund
24      T023  2026-11-08 11:55     email        en            Need to change my email address    account    account        0.84  tfidf         8.0       0   0.00000                      NaN
25      T024  2026-11-08 16:40      chat        en                 Payment page keeps loading  technical    billing        0.53  tfidf        11.0       0   0.00000                  payment
26      T025  2026-11-09 09:15     email        en                           Courier was rude        NaN   delivery        0.71    llm       690.0     220   0.00044                      NaN
27      T026  2026-11-09 13:30  facebook  banglish                      cash on delivery ase?    billing    billing        0.60    llm       740.0     238   0.00048                  pricing
28      T027  2026-11-09 18:05      chat        en               Error code ERR_4031 on login  technical    account        0.57    llm       810.0     255   0.00051         error-code|login
29      T028  2026-11-10 10:00     email        en         Refund still pending after 10 days    billing    billing        0.96  tfidf        12.0       0   0.00000            refund|urgent
30      T029  2026-11-10 12:45      chat  banglish                amar account lock hoye gese    account    account        0.82    llm       700.0     228   0.00046                    login
31      T030  2026-11-10 15:30  facebook        en                Tracking number not working        NaN  technical        0.64  tfidf         9.0       0   0.00000                     late
```

## `teams` lookup table

```
      label       team  sla_hours
0   billing    Finance         24
1  delivery  Logistics         48
2   account    Support         12
3   returns  Warehouse         72
```

## make_dataset.py

```python
"""Build the shared TicketTagger eval dataset used by every pandas reference file.

32 rows = 30 unique tickets + 1 exact duplicate (T007) + 1 re-run of T015 by a second model.
Run:  python make_dataset.py   → writes tickets.csv and teams.csv next to this script.
"""
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["ticket_id", "created_at", "channel", "lang", "text", "gold", "pred",
        "confidence", "model", "latency_ms", "tokens", "cost_usd", "tags"]

N = np.nan
ROWS = [
    ("T001", "2026-11-01 09:12", "email",    "en",       "Refund not received for order 1043",        "billing",   "billing",   0.92, "tfidf", 12,  0,   0.0,     "refund|urgent"),
    ("T002", "2026-11-01 10:05", "chat",     "banglish", "amar parcel ekhono ashe nai",               "delivery",  "delivery",  0.81, "llm",   640, 210, 0.00042, "late"),
    ("T003", "2026-11-01 14:40", "facebook", "banglish", "password reset link kaj kortese na",        "account",   "account",   0.77, "llm",   710, 230, 0.00046, "login"),
    ("T004", "2026-11-02 08:55", "email",    "en",       "App crashes when I open the cart",          "technical", "technical", 0.88, "tfidf", 9,   0,   0.0,     "crash|app"),
    ("T005", "2026-11-02 11:20", "chat",     "en",       "Charged twice for one order",               "billing",   "billing",   0.95, "tfidf", 11,  0,   0.0,     "refund|duplicate-charge"),
    ("T006", "2026-11-02 16:03", "facebook", "banglish", "delivery charge eto beshi keno?",           "billing",   "delivery",  0.55, "tfidf", 10,  0,   0.0,     "pricing"),
    ("T007", "2026-11-03 09:30", "email",    "en",       "Cannot log in after the update",            "account",   "account",   0.83, "llm",   690, 220, 0.00044, "login|app"),
    ("T007", "2026-11-03 09:30", "email",    "en",       "Cannot log in after the update",            "account",   "account",   0.83, "llm",   690, 220, 0.00044, "login|app"),
    ("T008", "2026-11-03 12:15", "chat",     "banglish", "order cancel korte chai",                   "billing",   "billing",   0.62, "llm",   760, 240, 0.00048, N),
    ("T009", "2026-11-03 18:45", "email",    "en",       "Package marked delivered but not received", "delivery",  "delivery",  0.90, "llm",   820, 260, 0.00052, "late|urgent"),
    ("T010", "2026-11-04 10:10", "facebook", "en",       "Where is my order??",                       "delivery",  "delivery",  0.86, "tfidf", 8,   0,   0.0,     "late"),
    ("T011", "2026-11-04 13:25", "chat",     "banglish", "bkash payment fail hoise",                  "billing",   "technical", 0.48, "tfidf", 12,  0,   0.0,     "payment"),
    ("T012", "2026-11-04 15:50", "email",    "en",       "Please delete my account",                  "account",   "account",   0.91, "tfidf", 9,   0,   0.0,     N),
    ("T013", "2026-11-05 09:05", "chat",     "en",       "Checkout page shows error 500",             "technical", "technical", 0.93, "llm",   680, 215, 0.00043, "error-code|app"),
    ("T014", "2026-11-05 11:40", "facebook", "banglish", "product vul ashche, change korbo",          "delivery",  "billing",   0.51, "llm",   900, 280, 0.00056, "wrong-item"),
    ("T015", "2026-11-05 17:20", "email",    "en",       "Invoice amount is wrong",                   "billing",   "billing",   0.87, "tfidf", 10,  0,   0.0,     "invoice"),
    ("T015", "2026-11-05 17:20", "email",    "en",       "Invoice amount is wrong",                   "billing",   "billing",   0.94, "llm",   700, 225, 0.00045, "invoice"),
    ("T016", "2026-11-06 08:30", "chat",     "en",       "OTP never arrives",                         "account",   "technical", 0.58, "tfidf", 11,  0,   0.0,     "login|otp"),
    ("T017", "2026-11-06 10:45", "email",    "banglish", "rider phone dhorche na",                    "delivery",  "delivery",  0.79, "llm",   650, 205, 0.00041, "late"),
    ("T018", "2026-11-06 14:00", "facebook", "en",       "Discount code not applied",                 "billing",   "billing",   0.74, "tfidf", 9,   0,   0.0,     "pricing"),
    ("T019", "2026-11-07 09:50", "chat",     "banglish", "app e login hoy na",                        "account",   "account",   0.69, "llm",   730, 235, 0.00047, "login|app"),
    ("T020", "2026-11-07 12:35", "email",    "en",       "Item arrived damaged",                      "delivery",  "delivery",  0.89, "tfidf", 10,  0,   0.0,     "wrong-item|urgent"),
    ("T021", "2026-11-07 19:10", "chat",     "en",       "Site is very slow today",                   "technical", "technical", 0.66, "llm",   N,   190, 0.00038, "app"),
    ("T022", "2026-11-08 08:20", "facebook", "banglish", "taka ferot pabo kobe?",                     "billing",   "billing",   0.72, "llm",   770, 245, 0.00049, "refund"),
    ("T023", "2026-11-08 11:55", "email",    "en",       "Need to change my email address",           "account",   "account",   0.84, "tfidf", 8,   0,   0.0,     N),
    ("T024", "2026-11-08 16:40", "chat",     "en",       "Payment page keeps loading",                "technical", "billing",   0.53, "tfidf", 11,  0,   0.0,     "payment"),
    ("T025", "2026-11-09 09:15", "email",    "en",       "Courier was rude",                          N,           "delivery",  0.71, "llm",   690, 220, 0.00044, N),
    ("T026", "2026-11-09 13:30", "facebook", "banglish", "cash on delivery ase?",                     "billing",   "billing",   0.60, "llm",   740, 238, 0.00048, "pricing"),
    ("T027", "2026-11-09 18:05", "chat",     "en",       "Error code ERR_4031 on login",              "technical", "account",   0.57, "llm",   810, 255, 0.00051, "error-code|login"),
    ("T028", "2026-11-10 10:00", "email",    "en",       "Refund still pending after 10 days",        "billing",   "billing",   0.96, "tfidf", 12,  0,   0.0,     "refund|urgent"),
    ("T029", "2026-11-10 12:45", "chat",     "banglish", "amar account lock hoye gese",               "account",   "account",   0.82, "llm",   700, 228, 0.00046, "login"),
    ("T030", "2026-11-10 15:30", "facebook", "en",       "Tracking number not working",               N,           "technical", 0.64, "tfidf", 9,   0,   0.0,     "late"),
]

TEAMS = pd.DataFrame({
    "label":     ["billing", "delivery", "account", "returns"],
    "team":      ["Finance", "Logistics", "Support", "Warehouse"],
    "sla_hours": [24, 48, 12, 72],
})


def build() -> pd.DataFrame:
    return pd.DataFrame(ROWS, columns=COLS)


if __name__ == "__main__":
    here = Path(__file__).parent
    build().to_csv(here / "tickets.csv", index=False)
    TEAMS.to_csv(here / "teams.csv", index=False)
    print("wrote tickets.csv and teams.csv")

```
