"""Shared DLC engine fixtures for tests."""

from __future__ import annotations

import json
from pathlib import Path

from src.core.runtime_manager import QUANTIZE_NAME, RuntimeManager


def install_ready_runtime(tmp_path: Path) -> RuntimeManager:
    """Create a fake extracted DLC folder and import it."""
    engine_dir = tmp_path / "FMzozEngine"
    engine_dir.mkdir(parents=True, exist_ok=True)
    (engine_dir / QUANTIZE_NAME).write_bytes(b"MZfake")
    (engine_dir / "runtime_manifest.json").write_text(
        json.dumps(
            {
                "name": "FMzoz Test Engine DLC",
                "version": "2.1.0-test",
                "components": ["llama.cpp", "python_runtime"],
            }
        ),
        encoding="utf-8",
    )
    manager = RuntimeManager(
        state_path=tmp_path / "configs" / "real_runtime.json"
    )
    assert manager.import_engine_dir(engine_dir) is True
    return manager
