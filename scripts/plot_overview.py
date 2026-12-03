"""Quick overview plot of the IGI monthly series -> reports/igi_overview.png"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
w = pd.read_csv(ROOT / "data/processed/igi_monthly.csv", index_col=0, parse_dates=True)
x = pd.read_csv(ROOT / "data/processed/exog_monthly.csv", index_col=0, parse_dates=True)
(ROOT / "reports").mkdir(exist_ok=True)

DOM, INTL = "#2a6fdb", "#e0782a"
fig, ax = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
panels = [("passengers", "Passengers (millions)", 1e6),
          ("aircraft_movements", "Aircraft movements (thousands)", 1e3),
          ("freight_tonnes", "Freight (thousand tonnes)", 1e3)]
for a, (m, title, k) in zip(ax, panels):
    a.plot(w.index, w[f"{m}_domestic"] / k, color=DOM, lw=1.6, label="Domestic")
    a.plot(w.index, w[f"{m}_international"] / k, color=INTL, lw=1.6, label="International")
    a.set_title(title, loc="left", fontsize=11)
for a in ax:
    a.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2022-03-01"), color="grey", alpha=0.12, lw=0)
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", alpha=0.3)
ax[0].legend(frameon=False, loc="upper left")
ax[0].text(pd.Timestamp("2020-04-01"), ax[0].get_ylim()[1] * 0.9, "COVID period", fontsize=9, color="grey")
f = x.loc[w.index.min():w.index.max(), "fog_hours_lt1000m"]
ax[3].bar(f.index, f, width=25, color="#7a7a7a")
ax[3].set_title("Fog hours at VIDP (visibility < 1000 m)", loc="left", fontsize=11)
fig.suptitle("IGI Airport, Delhi — monthly traffic (AAI) and fog (METAR), 2016–2026", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(ROOT / "reports/igi_overview.png", dpi=130)
print("saved reports/igi_overview.png")
