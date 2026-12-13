"""V2.0.0 向量微调 Mock 任务、参数校验与真实接口预留测试。"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from src.core.fine_tuner import (
    EMBEDDING_BATCH_SIZES,
    EMBEDDING_FINETUNE_GUIDE,
    EmbeddingFineTuneCancelled,
    EmbeddingFineTuneError,
    EmbeddingFineTuningJob,
    MODE_MOCK,
    MODE_REAL,
)


def _write(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    _write(root / "knowledge.jsonl", b'{"text": "hello"}\n')
    _write(root / "notes.txt", b"sample")
    return root


def test_mock_embedding_logs_and_writes_bin(tmp_path: Path) -> None:
    model = _write(
        tmp_path / "models" / "bge-m3.gguf", b"m" * 4096
    )
    output_dir = tmp_path / "output"
    logs: list[str] = []
    progress: list[int] = []
    job = EmbeddingFineTuningJob(
        base_embedding_model=str(model),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(output_dir),
        batch_size=8,
        epochs=3,
        mode=MODE_MOCK,
        duration_seconds=0.0,
    )

    result = job.run(
        on_progress=lambda percent, message: (
            progress.append(percent),
            logs.append(message) if message else None,
        )
    )

    expected = output_dir / "bge-m3-custom-embedding.bin"
    assert result == expected
    assert result.is_file()
    assert result.stat().st_size == 64 * 1024
    data = result.read_bytes()
    assert data.startswith(b"FMZEMB")
    assert b"FMZOZ_SIMULATED_EMBEDDING" in data
    assert b"batch_size=8" in data
    assert progress[0] == 0 and progress[-1] == 100

    assert logs[0] == "[INFO] Loading embedding model: bge-m3..."
    joined = "\n".join(logs)
    assert (
        "[INFO] Constructing triplet dataset from .jsonl/.txt..."
        in joined
    )
    assert "[INFO] Epoch 1/3 | Cosine Loss: 0.124" in joined
    assert "[INFO] Epoch 3/3 | Cosine Loss: 0.061" in joined
    assert "[INFO] Computing Cosine Similarity Loss" in joined
    assert "[INFO] Saving fine-tuned embedding to " in joined
    assert "bge-m3-custom-embedding.bin" in joined
    assert logs[-1] == (
        "[INFO] Embedding fine-tuning completed. "
        "You can use this in the Local Knowledge Base."
    )


def test_batch_size_and_epochs_are_reflected_in_logs(
    tmp_path: Path,
) -> None:
    model = _write(tmp_path / "models" / "BAAI-bge-large-zh.gguf")
    logs: list[str] = []
    result = EmbeddingFineTuningJob(
        base_embedding_model=str(model),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(tmp_path / "out"),
        batch_size=16,
        epochs=2,
        duration_seconds=0.0,
    ).run(
        on_progress=lambda percent, message: (
            logs.append(message) if message else None
        )
    )

    assert result.name == "baai-bge-large-zh-custom-embedding.bin"
    joined = "\n".join(logs)
    assert "Loading embedding model: baai-bge-large-zh..." in joined
    assert "[INFO] Batch 16/16" in joined
    assert "[INFO] Epoch 1/2 | Cosine Loss: 0.124" in joined
    assert "[INFO] Epoch 2/2 | Cosine Loss: 0.089" in joined
    assert EMBEDDING_FINETUNE_GUIDE.startswith("💡 向量微调")
    assert "本地知识库" in EMBEDDING_FINETUNE_GUIDE


def test_real_mode_raises_not_implemented_with_sentence_transformers(
    tmp_path: Path,
) -> None:
    model = _write(tmp_path / "bge-m3.gguf")
    job = EmbeddingFineTuningJob(
        base_embedding_model=str(model),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(tmp_path / "out"),
        batch_size=8,
        epochs=3,
        mode=MODE_REAL,
        duration_seconds=0.0,
    )

    with pytest.raises(NotImplementedError) as caught:
        job.run()
    message = str(caught.value)
    assert "sentence-transformers" in message
    assert "MultipleNegativesRankingLoss" in message
    assert "CosineSimilarityLoss" in message
    assert "未来版本" in message
    assert not list((tmp_path / "out").glob("*.bin"))


def test_invalid_batch_size_dataset_and_epochs_are_rejected(
    tmp_path: Path,
) -> None:
    model = _write(tmp_path / "bge-m3.gguf")
    dataset = _dataset(tmp_path)
    with pytest.raises(EmbeddingFineTuneError, match="batch_size"):
        EmbeddingFineTuningJob(
            base_embedding_model=str(model),
            dataset_dir=str(dataset),
            output_dir=str(tmp_path / "out1"),
            batch_size=12,
        ).run()
    empty = tmp_path / "empty-corpus"
    empty.mkdir()
    with pytest.raises(EmbeddingFineTuneError, match="未找到 .jsonl"):
        EmbeddingFineTuningJob(
            base_embedding_model=str(model),
            dataset_dir=str(empty),
            output_dir=str(tmp_path / "out2"),
        ).run()
    with pytest.raises(EmbeddingFineTuneError, match="epochs"):
        EmbeddingFineTuningJob(
            base_embedding_model=str(model),
            dataset_dir=str(dataset),
            output_dir=str(tmp_path / "out3"),
            epochs=0,
        ).run()
    assert EMBEDDING_BATCH_SIZES == (4, 8, 16, 32)


def test_cancel_prevents_output_file(tmp_path: Path) -> None:
    model = _write(tmp_path / "bge-m3.gguf")
    cancel = threading.Event()
    cancel.set()
    output_dir = tmp_path / "cancel"
    job = EmbeddingFineTuningJob(
        base_embedding_model=str(model),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(output_dir),
        batch_size=8,
        epochs=3,
        duration_seconds=0.0,
    )

    with pytest.raises(EmbeddingFineTuneCancelled):
        job.run(cancel_event=cancel)

    assert not list(output_dir.glob("*.bin"))
