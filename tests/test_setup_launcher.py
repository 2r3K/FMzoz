r"""极简解压启动器测试（不真正启动 FMzoz）。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from src.core.setup_launcher import is_extracted_payload, main


def _payload(tmp_path: Path) -> Path:
    root = tmp_path / "FMzoz"
    (root / "_internal").mkdir(parents=True)
    (root / "FMzoz.exe").write_bytes(b"MZ")
    return root


def test_requires_complete_extracted_payload(tmp_path: Path) -> None:
    root = tmp_path / "incomplete"
    root.mkdir()
    assert is_extracted_payload(root) is False

    (root / "FMzoz.exe").write_bytes(b"MZ")
    assert is_extracted_payload(root) is False

    (root / "_internal").mkdir()
    assert is_extracted_payload(root) is True


def test_missing_payload_shows_message_without_launch(tmp_path: Path) -> None:
    errors: list[str] = []
    launched: list[object] = []

    code = main(
        tmp_path,
        shortcut_func=lambda _exe: True,
        launcher=lambda *args: launched.append(args),
        error_func=errors.append,
    )

    assert code == 2
    assert errors and "完整解压" in errors[0]
    assert launched == []


def test_valid_payload_launches_and_creates_shortcut(tmp_path: Path) -> None:
    root = _payload(tmp_path)
    launched: list[tuple[Path, Path]] = []
    shortcuts: list[Path] = []

    def launcher(exe: Path, base: Path):
        launched.append((exe, base))
        return SimpleNamespace(pid=123)

    code = main(
        root,
        shortcut_func=lambda exe: shortcuts.append(exe) or True,
        launcher=launcher,
        error_func=lambda _message: None,
    )

    assert code == 0
    assert launched == [(root / "FMzoz.exe", root)]
    assert shortcuts == [root / "FMzoz.exe"]


def test_launch_failure_returns_error(tmp_path: Path) -> None:
    root = _payload(tmp_path)
    errors: list[str] = []

    code = main(
        root,
        shortcut_func=lambda _exe: True,
        launcher=lambda *args: None,
        error_func=errors.append,
    )

    assert code == 1
    assert errors and "启动失败" in errors[0]
