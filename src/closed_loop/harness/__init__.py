"""Public-data test harness (Team 3 sections 11.4 and 12.5).

Runs the frozen model on public wearable recordings (WESAD, PPG-DaLiA, other
Empatica E4 exports) and reports results per dataset, per person and per
condition, never pooled. The datasets are not in this repo; download them
yourself and check each licence first (Team 3 11.4).

What a pass can show and what it cannot: see docs/TESTING.md. A pass means
"ready for the pilot", never "detects panic": no public dataset holds a
recorded panic attack.
"""

from . import datasets  # noqa: E402,F401  (registers the long-wear dataset loaders)
