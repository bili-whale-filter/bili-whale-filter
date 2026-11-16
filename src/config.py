"""Configuration loader for settings.yaml and anchor_rules.json."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_RULES_PATH = PROJECT_ROOT / "config" / "anchor_rules.json"
LEGACY_YAML_RULES_PATH = PROJECT_ROOT / "config" / "anchor_rules.yaml"


def resolve_project_path(path: Path | str) -> Path:
    """Resolve `path` relative to PROJECT_ROOT when not already absolute."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _sanitize_raw_cookie_line(raw_yaml_text: str) -> str:
    """Fix unescaped inner quotes when a user pastes raw F12 Cookie into `cookie: "..."`."""
    fixed_lines: list[str] = []
    for line in raw_yaml_text.splitlines():
        m = re.match(r'^(\s*cookie:\s*)"(.+)"(\s*(?:#.*)?)$', line)
        if m:
            prefix, inner, suffix = m.groups()
            inner_escaped = re.sub(r'(?<!\\)"', r'\\"', inner)
            fixed_lines.append(f'{prefix}"{inner_escaped}"{suffix}')
        else:
            fixed_lines.append(line)
    return "\n".join(fixed_lines)


def load_yaml(path: Path | str) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    raw_text = file_path.read_text(encoding="utf-8")
    try:
        return yaml.safe_load(raw_text) or {}
    except yaml.YAMLError:
        sanitized = _sanitize_raw_cookie_line(raw_text)
        return yaml.safe_load(sanitized) or {}


def load_settings(path: Path | str | None = None) -> dict[str, Any]:
    target = DEFAULT_SETTINGS_PATH if path is None else Path(path)
    if not target.exists():
        if target == DEFAULT_SETTINGS_PATH:
            raise FileNotFoundError(
                f"配置文件不存在: {target}。请先复制 config/settings.example.yaml 为 config/settings.yaml 后再运行。"
            )
        raise FileNotFoundError(f"Configuration file not found: {target}")

    settings = load_yaml(target)
    bili_cfg = settings.setdefault("bilibili", {})

    # Allow environment variables to override sensitive cookie credentials
    if os.environ.get("BILI_COOKIE"):
        bili_cfg["cookie"] = os.environ["BILI_COOKIE"]
    if os.environ.get("BILI_SESSDATA"):
        bili_cfg["sessdata"] = os.environ["BILI_SESSDATA"]
    if os.environ.get("BILI_JCT"):
        bili_cfg["bili_jct"] = os.environ["BILI_JCT"]
    if os.environ.get("BILI_BUVID3"):
        bili_cfg["buvid3"] = os.environ["BILI_BUVID3"]

    return settings


def load_anchor_rules(path: Path | str | None = None) -> dict[str, Any]:
    if path is None:
        target = DEFAULT_RULES_PATH if DEFAULT_RULES_PATH.exists() else LEGACY_YAML_RULES_PATH
    else:
        target = Path(path)
        if not target.exists() and target == DEFAULT_RULES_PATH and LEGACY_YAML_RULES_PATH.exists():
            target = LEGACY_YAML_RULES_PATH

    if not target.exists():
        raise FileNotFoundError(f"Anchor rules file not found: {target}")

    if target.suffix.lower() in (".yaml", ".yml"):
        return load_yaml(target)
    return json.loads(target.read_text(encoding="utf-8")) or {}
