"""Regression tests for security fixes in scripts and embedding backends."""

from __future__ import annotations

import importlib.util
import io
import logging
import sys
import tarfile
import types
import zipfile
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_safe_extract_rejects_zip_slip(tmp_path: Path) -> None:
    dl = _load_script("download_dataset", "scripts/download_dataset.py")

    bad_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")

    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(ValueError, match="Unsafe archive member path"):
        dl._safe_extract(bad_zip, dest)
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_rejects_tar_slip_and_links(tmp_path: Path) -> None:
    dl = _load_script("download_dataset", "scripts/download_dataset.py")

    bad_tar = tmp_path / "slip.tar"
    with tarfile.open(bad_tar, "w") as tf:
        data = b"boom"
        info = tarfile.TarInfo("../escape.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(ValueError, match="Unsafe archive member path"):
        dl._safe_extract(bad_tar, dest)
    assert not (tmp_path / "escape.txt").exists()

    link_tar = tmp_path / "link.tar"
    with tarfile.open(link_tar, "w") as tf:
        info = tarfile.TarInfo("evil_link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)

    with pytest.raises(ValueError, match="Refusing link"):
        dl._safe_extract(link_tar, dest)


def test_safe_extract_allows_safe_zip_and_tar(tmp_path: Path) -> None:
    dl = _load_script("download_dataset", "scripts/download_dataset.py")

    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("sub/postings.csv", "job_id\n1\n")

    zip_dest = tmp_path / "zip_out"
    zip_dest.mkdir()
    dl._safe_extract(good_zip, zip_dest)
    assert (zip_dest / "sub" / "postings.csv").read_text(encoding="utf-8") == "job_id\n1\n"

    good_tar = tmp_path / "good.tar"
    with tarfile.open(good_tar, "w") as tf:
        data = b"job_id\n2\n"
        info = tarfile.TarInfo("sub/postings.csv")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    tar_dest = tmp_path / "tar_out"
    tar_dest.mkdir()
    dl._safe_extract(good_tar, tar_dest)
    assert (tar_dest / "sub" / "postings.csv").read_text(encoding="utf-8") == "job_id\n2\n"


def test_llm_labeler_uses_header_not_query_param_and_redacts_errors(monkeypatch, caplog) -> None:
    labeler = _load_script("llm_labeler", "scripts/llm_labeler.py")
    secret = "SUPER_SECRET_GEMINI_KEY_12345"
    captured: dict = {}

    class _FakeResponse:
        status_code = 200

        def json(self):
            return {
                "candidates": [
                    {"content": {"parts": [{"text": '{"label": "HARD_SKILL"}'}]}}
                ]
            }

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        return _FakeResponse()

    monkeypatch.setattr(labeler.requests, "post", fake_post)
    result = labeler.call_gemini_api(
        api_key=secret,
        model="gemini-1.5-flash",
        prompt="Python",
        system_instruction="Classify.",
    )
    assert result == {"label": "HARD_SKILL"}
    assert secret not in captured["url"]
    assert "?key=" not in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == secret

    # Verify errors do not leak secret into logs
    def failing_post(url, headers=None, json=None, timeout=None):
        raise RuntimeError(f"boom with {secret}")

    monkeypatch.setattr(labeler.requests, "post", failing_post)
    monkeypatch.setattr(labeler.time, "sleep", lambda _: None)
    with caplog.at_level(logging.ERROR, logger="llm_labeler"):
        with pytest.raises(RuntimeError):
            labeler.call_gemini_api(
                api_key=secret,
                model="gemini-1.5-flash",
                prompt="Python",
                system_instruction="Classify.",
            )
    assert secret not in caplog.text


def test_qwen3_backend_does_not_enable_trust_remote_code(monkeypatch) -> None:
    captured_kwargs: dict = {}

    class _DummySentenceTransformer:
        def __init__(self, *args, **kwargs):
            captured_kwargs.update(kwargs)

        def get_sentence_embedding_dimension(self):
            return 4

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = _DummySentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    from jobsrec.embeddings.qwen3 import Qwen3EmbeddingBackend

    Qwen3EmbeddingBackend(model_name="Qwen/Qwen3-Embedding-0.6B", device="cpu")
    assert captured_kwargs.get("trust_remote_code", False) is False
