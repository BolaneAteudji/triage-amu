"""Recalcule service_ok dans reports/ sans rappeler Gemini. À lancer depuis la racine du repo."""
import pandas as pd

d = pd.read_csv("reports/results.csv")
# pandas lit « aucun service » comme NaN : on le compare explicitement
d["service_ok"] = d["service"].fillna("aucun") == d["expected_service"].fillna("aucun")
d.to_csv("reports/results.csv", index=False)
s = pd.read_csv("reports/summary.csv", index_col=[0, 1])
s["service_acc"] = d.groupby(["set", "system"])["service_ok"].mean().round(3)
s.to_csv("reports/summary.csv")
print(s[["service_acc", "action_acc"]])