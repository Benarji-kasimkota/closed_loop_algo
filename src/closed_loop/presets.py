"""Named gate presets (Phase B day 4, Dec 30).

The PI has not yet chosen between Team 3's limit of 1 unneeded offer a week and the
apps' 1 a day. Each preset is a named set of settings for that limit, so the harness
can score both on the same recordings and the device can ship either one.

A preset is a mapping:

    {"label": "...", "target_offers_per_week": 1.0, "status": "...",
     "settings": {"two_check.gate_hr_z": 2.0, ...}}

Settings are named the same way as in docs/PARAMETERS.md ("section.field"). Team 3 can
send new numbers as a JSON file of the same shape (``load_presets``) without a code change.

The numbers are Team 3's day 4 settings: modelled, not yet tested on data. The default
config is still v0.2's gate; a preset has to be chosen (``apply_preset``) to use them.
"""
from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import fields, replace
from pathlib import Path

from .config import Config, all_parameter_names

TEAM3 = "Team 3, Phase B day 4 (Dec 30): modelled, untested"

GATE_PRESETS: dict[str, dict] = {
    "one_a_week": {
        "label": "1 unneeded offer a week (Team 3)",
        "target_offers_per_week": 1.0,
        "startup_week_max_gate_openings": 0,
        "status": TEAM3 + "; tuned so the start-up week has zero gate openings",
        "team3_estimate": "about 1 unneeded offer a week; catches 10-20% of attacks",
        "settings": {
            "two_check.gate_min_rise_bpm": 20.0,
            "two_check.gate_hr_z": 3.0,
            "two_check.gate_window_s": 600.0,
            "two_check.gate_share": 0.8,
            "two_check.gate_no_steps_before_s": 900.0,
            "two_check.gate_needs_awake": True,
            "two_check.offers_per_week_for_alpha": 1.0,
            "action.max_gentle_offers_per_week": 1,
            "action.wearer_pacer_button": True,
            # Pan-Tompkins inputs (Dec 31, modelled): Team 3 runs the daily preset silently to
            # list possible episodes for the evening check; Team 1 sets the per-person
            # threshold halfway between ordinary surges and confirmed episodes
            "labels.shadow_gate_preset": "one_a_day",
            "adaptive.position": 0.5,
        },
    },
    "one_a_day": {
        "label": "1 unneeded offer a day (apps, e.g. Sense2Stop)",
        "target_offers_per_week": 7.0,
        "startup_week_max_gate_openings": 7,
        "status": TEAM3 + "; tuned to 7 or fewer gate openings in the start-up week",
        "team3_estimate": "about 7 unneeded offers a week; catches 25-35% of attacks",
        "settings": {
            "two_check.gate_min_rise_bpm": 12.0,
            "two_check.gate_hr_z": 2.0,
            "two_check.gate_window_s": 300.0,
            "two_check.gate_share": 0.8,
            "two_check.gate_no_steps_before_s": 600.0,
            "two_check.gate_needs_awake": True,
            "two_check.offers_per_week_for_alpha": 7.0,
            "action.max_gentle_offers_per_week": 7,
            "action.wearer_pacer_button": True,
            "adaptive.position": 0.25,
        },
    },
}

# Team 2, Phase B day 4: breathing cue v0.1, lab only. Apply with apply_preset like a gate preset.
BREATHING_CUE_V0_1: dict = {
    "label": "Team 2 breathing cue v0.1 (lab only)",
    "target_offers_per_week": 1.0,  # not a gate preset; the field is only required by the format
    "status": "Team 2, Phase B day 4 (Dec 30), sensing doc section 14; lab only",
    "settings": {
        "action.pacer_mode": "ramp",
        "action.pacer_target_bpm": 6.0,
        "action.pacer_step_bpm_per_min": 1.0,
        "action.pacer_floor_bpm": 5.5,
        "action.pacer_start_below_frac": 0.3,
        "action.pacer_start_default_bpm": 10.0,
        "action.pacer_turn_gap_ms": 300.0,
        "action.pacer_min_minutes": 5.0,
        "action.cue_monitor": "stop",
        "action.pause_pulse_scoring_during_cue": True,
    },
}


def hours_needed_for(target_offers_per_week: float, waking_hours_per_week: float = 112.0) -> float:
    """Waking hours with zero unneeded offers that show the rate is under the target with
    95% confidence (rule of three: 3 / rate). 336 h for 1 a week, 48 h for 1 a day."""
    if target_offers_per_week <= 0:
        return math.inf
    return 3.0 * waking_hours_per_week / target_offers_per_week


def _field_type(cfg: Config, name: str):
    section, key = name.split(".", 1)
    sub = getattr(cfg, section)
    for f in fields(sub):
        if f.name == key:
            return getattr(sub, key)
    raise KeyError(name)


def validate_preset(name: str, preset: dict, cfg: Config | None = None) -> None:
    cfg = cfg or Config()
    if not isinstance(preset, dict) or not isinstance(preset.get("settings"), dict):
        raise ValueError(f"preset {name!r} needs a 'settings' mapping")
    target = preset.get("target_offers_per_week")
    if not isinstance(target, (int, float)) or isinstance(target, bool) or target <= 0:
        raise ValueError(f"preset {name!r} needs a positive 'target_offers_per_week'")
    known = set(all_parameter_names(cfg))
    for key, value in preset["settings"].items():
        if key not in known:
            raise ValueError(f"preset {name!r}: unknown setting {key!r} (see docs/PARAMETERS.md)")
        current = _field_type(cfg, key)
        if current is None:  # optional number, e.g. gate_window_s
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"preset {name!r}: {key} must be a number or null")
        elif isinstance(current, bool) or isinstance(value, bool):
            if not (isinstance(current, bool) and isinstance(value, bool)):
                raise ValueError(f"preset {name!r}: {key} must be true or false")
        elif isinstance(current, (int, float)) and value is not None and not isinstance(value, (int, float)):
            raise ValueError(f"preset {name!r}: {key} must be a number")
        elif isinstance(current, str) and not isinstance(value, str):
            raise ValueError(f"preset {name!r}: {key} must be text")


def apply_preset(cfg: Config, preset: dict) -> Config:
    """Return a copy of cfg with the preset's settings applied."""
    validate_preset(preset.get("label", "preset"), preset, cfg)
    by_section: dict[str, dict] = {}
    for key, value in preset["settings"].items():
        section, field_name = key.split(".", 1)
        current = _field_type(cfg, key)
        if isinstance(current, float) and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        by_section.setdefault(section, {})[field_name] = value
    out = cfg
    for section, changes in by_section.items():
        out = replace(out, **{section: replace(getattr(out, section), **changes)})
    return out


def get_preset(name: str, presets: dict | None = None) -> dict:
    presets = GATE_PRESETS if presets is None else presets
    if name not in presets:
        raise KeyError(f"no gate preset {name!r}; known: {', '.join(sorted(presets))}")
    return presets[name]


def load_presets(path: str | Path, base: dict | None = None) -> dict:
    """Read presets from JSON. Presets in the file replace built-in ones of the same name;
    the rest of the built-ins stay. Keys starting with '_' (notes) are ignored."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("presets file must hold a mapping of preset names")
    out = deepcopy(GATE_PRESETS if base is None else base)
    for name, preset in data.items():
        if name.startswith("_"):
            continue
        validate_preset(name, preset)
        out[name] = preset
    return out
