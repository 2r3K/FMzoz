"""Helpers for async lab model scanning in UI tests."""

from __future__ import annotations

import time

from PySide6.QtWidgets import QApplication

from src.ui.widgets.lab_panel import LabPanel


def wait_for_lab_scan(
    app: QApplication, panel: LabPanel, timeout: float = 8.0
) -> None:
    """Wait until the background model scan finished."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        worker = getattr(panel, "_scan_worker", None)
        if worker is None:
            return
        time.sleep(0.01)
    raise AssertionError("等待实验室模型扫描超时")
