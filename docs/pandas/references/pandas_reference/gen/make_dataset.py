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
