"""V2.0.0 向量微调 UI：引导文案、Batch Size、Mock 日志与真实模式测试。"""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.core.fine_tuner import EMBEDDING_FINETUNE_GUIDE  # noqa: E402
from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.quantizer import QuantizerEngine  # noqa: E402
from src.ui.widgets.lab_panel import LabPanel  # noqa: E402
from tests.lab_helpers import wait_for_lab_scan  # noqa: E402
from tests.runtime_helpers import install_ready_runtime  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


class FakeLibrary:
    def __init__(self, root: Path, models: list[SimpleNamespace]) -> None:
        self._root = root
        self._models = models
        self.manual_dirs = ()

    def library_root(self) -> Path:
        return self._root

    def scan_all(self):
        return list(self._models)


def _write(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _setup(tmp_path: Path, *, runtime_ready: bool = False):
    models = tmp_path / "models"
    model = _write(models / "bge-m3.gguf", b"m" * 4096)
    corpus = tmp_path / "corpus"
    _write(corpus / "knowledge.jsonl", b'{"text": "hello"}\n')
    output = tmp_path / "embeddings"
    library = FakeLibrary(
        models,
        [SimpleNamespace(name="bge-m3", path=model)],
    )
    panel = LabPanel(
        library,
        quantizer=QuantizerEngine(duration_seconds=0.0),
        embedding_duration_seconds=0.0,
        runtime_manager=(
            install_ready_runtime(tmp_path) if runtime_ready else None
        ),
    )
    return panel, model, corpus, output


def test_embedding_entry_guide_batch_and_defaults(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, corpus, output = _setup(tmp_path)

    assert panel.open_embedding_button.text() == "📐 向量微调"
    panel.show_embedding_finetuner()
    wait_for_lab_scan(app, panel)
    app.processEvents()
    assert panel.page_stack.currentWidget() is panel.embedding_page
    assert panel.embedding_guide_label.isHidden() is False
    assert panel.embedding_guide_label.text() == EMBEDDING_FINETUNE_GUIDE
    assert panel.embedding_guide_label.objectName() == "labEmbeddingGuide"
    assert "不会改变模型的对话能力" in panel.embedding_guide_label.text()
    assert "本地知识库检索时更精准" in panel.embedding_guide_label.text()

    assert [
        panel.embedding_batch_combo.itemData(i)
        for i in range(panel.embedding_batch_combo.count())
    ] == [4, 8, 16, 32]
    assert panel.embedding_batch_combo.currentText() == "8"
    assert panel.embedding_epochs_spin.value() == 3
    assert panel.embedding_start_button.isEnabled() is False

    panel.embedding_model_combo.setCurrentIndex(
        panel.embedding_model_combo.findData(str(model))
    )
    panel.embedding_dataset_edit.setText(str(corpus))
    panel.embedding_output_edit.setText(str(output))
    app.processEvents()
    assert panel.embedding_start_button.isEnabled() is True
    assert panel.embedding_start_button.text() == "📐 开始向量微调"
    panel.close()


def test_mock_embedding_streams_logs_and_writes_bin(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, corpus, output = _setup(tmp_path)
    panel.show_embedding_finetuner()
    wait_for_lab_scan(app, panel)
    panel.embedding_model_combo.setCurrentIndex(
        panel.embedding_model_combo.findData(str(model))
    )
    panel.embedding_dataset_edit.setText(str(corpus))
    panel.embedding_output_edit.setText(str(output))
    panel.embedding_batch_combo.setCurrentIndex(
        panel.embedding_batch_combo.findData(16)
    )
    panel.embedding_epochs_spin.setValue(3)
    app.processEvents()

    panel.embedding_start_button.click()
    _wait(
        app,
        lambda: panel.embedding_last_output is not None
        and panel._embedding_worker is None,
    )

    result = panel.embedding_last_output
    assert result is not None
    assert result == output / "bge-m3-custom-embedding.bin"
    assert result.is_file()
    assert result.stat().st_size == 64 * 1024
    assert panel.embedding_progress.value() == 100
    assert panel.embedding_percent.text() == "100%"
    assert panel.embedding_success_label.isHidden() is False
    assert "向量微调完成" in panel.embedding_success_label.text()

    log = panel.embedding_log_edit.toPlainText()
    assert "Vector fine-tuning mode: 演示模拟" in log
    assert "[INFO] Loading embedding model: bge-m3..." in log
    assert "Constructing triplet dataset from .jsonl/.txt..." in log
    assert "[INFO] Epoch 1/3 | Cosine Loss: 0.124" in log
    assert "[INFO] Batch 16/16" in log
    assert "[INFO] Saving fine-tuned embedding to " in log
    assert "bge-m3-custom-embedding.bin" in log
    assert log.splitlines()[-1].endswith(
        "[INFO] Embedding fine-tuning completed. "
        "You can use this in the Local Knowledge Base."
    )
    panel.close()


def test_mid_tier_embedding_reports_not_implemented(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, corpus, output = _setup(
        tmp_path, runtime_ready=True
    )
    panel.set_hardware(
        HardwareInfo(
            ram_total_gb=32.0,
            vram_total_gb=8.0,
            has_cuda=True,
            has_nvidia_gpu=True,
            gpu_name="RTX 4060",
        )
    )
    panel.show_embedding_finetuner()
    wait_for_lab_scan(app, panel)
    panel.embedding_model_combo.setCurrentIndex(
        panel.embedding_model_combo.findData(str(model))
    )
    panel.embedding_dataset_edit.setText(str(corpus))
    panel.embedding_output_edit.setText(str(output))
    app.processEvents()
    assert panel.embedding_mode_badge.text() == "REAL MODE · TIER MID"

    panel.embedding_start_button.click()
    _wait(app, lambda: panel._embedding_worker is None)

    assert panel.embedding_last_output is None
    log = panel.embedding_log_edit.toPlainText()
    assert "sentence-transformers" in log
    assert "MultipleNegativesRankingLoss" in log
    assert "CosineSimilarityLoss" in log
    assert panel.embedding_success_label.isHidden() is False
    assert "失败" in panel.embedding_success_label.text()
    assert not list(output.glob("*.bin"))
    panel.close()


def test_empty_corpus_blocks_embedding_start(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, _corpus, output = _setup(tmp_path)
    empty = tmp_path / "empty-corpus"
    empty.mkdir()
    panel.show_embedding_finetuner()
    wait_for_lab_scan(app, panel)
    panel.embedding_model_combo.setCurrentIndex(
        panel.embedding_model_combo.findData(str(model))
    )
    panel.embedding_dataset_edit.setText(str(empty))
    panel.embedding_output_edit.setText(str(output))
    app.processEvents()

    assert panel.embedding_error_label.isHidden() is False
    assert "未找到 .jsonl" in panel.embedding_error_label.text()
    assert panel.embedding_start_button.isEnabled() is False
    panel.close()


def _wait(app: QApplication, predicate, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待向量微调后台任务结束超时")
