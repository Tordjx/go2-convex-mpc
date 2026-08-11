"""Configuration loading.

default.yaml holds every parameter and doubles as the schema: a user file or a
--set override may only touch keys that already exist there, so a typo raises
instead of being silently ignored.
"""
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).with_name("default.yaml")


class Section:
    """Nested read-only config with attribute access: cfg.mpc.weights.pos."""

    def __init__(self, data: dict):
        self.__dict__.update(
            {k: Section(v) if isinstance(v, dict) else v for k, v in data.items()})

    def __getattr__(self, name):          # only reached when the key is absent
        raise AttributeError(f"no config key {name!r}; see {DEFAULT_PATH.name}")

    def __repr__(self):
        return f"Section({', '.join(sorted(self.__dict__))})"

    def as_dict(self):
        return {k: v.as_dict() if isinstance(v, Section) else v
                for k, v in self.__dict__.items()}


def _merge(base: dict, extra: dict, path: str = "") -> dict:
    """Recursive update, rejecting keys that are not already in base."""
    for key, value in extra.items():
        where = f"{path}{key}"
        if key not in base:
            raise KeyError(f"unknown config key {where!r}")
        if isinstance(base[key], dict) != isinstance(value, dict):
            raise TypeError(f"config key {where!r} has the wrong shape")
        if isinstance(value, dict):
            _merge(base[key], value, f"{where}.")
        else:
            base[key] = value
    return base


def _nest(dotted: str, value):
    """'mpc.weights.force=1e-4' -> {'mpc': {'weights': {'force': 0.0001}}}"""
    out = parsed = yaml.safe_load(value)      # gives ints/floats/bools/lists/None
    for key in reversed(dotted.split(".")):
        out = {key: out}
    del parsed
    return out


def load(path=None, overrides=()) -> Section:
    """default.yaml, then an optional user file, then --set key=value overrides."""
    data = yaml.safe_load(DEFAULT_PATH.read_text())
    if path is not None:
        _merge(data, yaml.safe_load(Path(path).read_text()) or {})
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        dotted, _, value = item.partition("=")
        _merge(data, _nest(dotted.strip(), value.strip()))
    return Section(data)
