"""country.yaml: everything a new country or lab supplies, as data. Paths are relative to the profile file."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


class ProfileError(ValueError):
    pass


KNOWN = {"country", "pack", "grid_code_file", "tag_map", "sample_registers_csv", "canonical_points", "hil", "physics", "protection", "data", "output_dir"}


@dataclass
class CountryProfile:
    country: str
    pack: str
    base_dir: str
    raw: dict = field(default_factory=dict)

    def path(self, key_or_rel: str) -> str:
        p = key_or_rel
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.base_dir, p))

    def get(self, key, default=None):
        return self.raw.get(key, default)

    @property
    def out_dir(self) -> str:
        d = self.path(self.raw.get("output_dir", "onboarding_out"))
        os.makedirs(d, exist_ok=True)
        return d


def load(path: str) -> CountryProfile:
    import yaml
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    if not isinstance(d, dict):
        raise ProfileError("profile must be a YAML mapping")
    bad = set(d) - KNOWN
    if bad:
        raise ProfileError(f"unknown profile keys {sorted(bad)}")
    for k in ("country", "pack"):
        if k not in d:
            raise ProfileError(f"profile missing '{k}'")
    return CountryProfile(str(d["country"]), str(d["pack"]), os.path.dirname(os.path.abspath(path)), d)
