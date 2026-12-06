"""The embedding library is chosen by what the model declares, not only by
which library happens to import.

When ``import sentence_transformers`` fails in the running process, the
embedder used to hand ANY model to model2vec. A dense sentence-transformers
model then died inside model2vec with a bare tensor-file error that hid the
real cause (the missing library). Each test builds its own model files.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from app.core.rag import embeddings


def _model_dir(tmp_path, name, files):
    d = tmp_path / name
    d.mkdir()
    for f in files:
        (d / f).write_text("{}", encoding="utf-8")
    return str(d)


def _hub_cache(tmp_path, monkeypatch, repo_id, files):
    """A local Hugging Face cache holding ``files`` for ``repo_id``."""
    from huggingface_hub import constants

    cache = tmp_path / "hub"
    repo = cache / ("models--" + repo_id.replace("/", "--"))
    snap = repo / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("abc123", encoding="utf-8")
    for f in files:
        (snap / f).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))


@pytest.fixture
def st_missing(monkeypatch):
    err = ImportError("simulated: a dependency of sentence-transformers failed")
    monkeypatch.setattr(embeddings, "_sentence_transformers_import_error", lambda: err)
    monkeypatch.setattr(embeddings, "_has_sentence_transformers", lambda: False)
    monkeypatch.setattr(embeddings, "_has_model2vec", lambda: True)
    return err


# ── declares_sentence_transformers ───────────────────────────────────────────

@pytest.mark.parametrize("declaration", embeddings.SENTENCE_TRANSFORMERS_DECLARATIONS)
def test_a_local_model_with_a_declaration_file_declares_the_format(tmp_path, declaration):
    d = _model_dir(tmp_path, "dense", ["config.json", "model.safetensors", declaration])
    assert embeddings.declares_sentence_transformers(d) is True


@pytest.mark.parametrize("files", [
    ["config.json", "model.safetensors", "tokenizer.json"],
    [],
])
def test_a_local_model_without_one_does_not(tmp_path, files):
    d = _model_dir(tmp_path, "static", files)
    assert embeddings.declares_sentence_transformers(d) is False


@pytest.mark.parametrize("declaration", embeddings.SENTENCE_TRANSFORMERS_DECLARATIONS)
def test_a_cached_hub_model_with_a_declaration_file_declares_the_format(
    tmp_path, monkeypatch, declaration
):
    _hub_cache(tmp_path, monkeypatch, "org-a/dense-x", ["config.json", declaration])
    assert embeddings.declares_sentence_transformers("org-a/dense-x") is True


@pytest.mark.parametrize("repo_id", ["org-b/static-y", "org-b/not-cached-at-all"])
def test_a_hub_model_not_declared_in_the_cache_does_not(tmp_path, monkeypatch, repo_id):
    _hub_cache(tmp_path, monkeypatch, "org-b/static-y", ["config.json", "model.safetensors"])
    assert embeddings.declares_sentence_transformers(repo_id) is False


@pytest.mark.parametrize("name", ["not a valid//repo id", ""])
def test_a_name_that_is_neither_a_dir_nor_a_hub_id_declares_nothing(name):
    assert embeddings.declares_sentence_transformers(name) is False


# ── choose_backend ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("files", [["modules.json"], ["config.json"]])
def test_an_importable_sentence_transformers_loads_every_model(tmp_path, monkeypatch, files):
    monkeypatch.setattr(embeddings, "_has_sentence_transformers", lambda: True)
    d = _model_dir(tmp_path, "m", files)
    assert embeddings.choose_backend(d) == "sentence_transformers"


@pytest.mark.parametrize("declaration", embeddings.SENTENCE_TRANSFORMERS_DECLARATIONS)
def test_a_declared_model_is_never_handed_to_model2vec(tmp_path, st_missing, declaration):
    d = _model_dir(tmp_path, "dense", ["model.safetensors", declaration])
    with pytest.raises(RuntimeError) as info:
        embeddings.choose_backend(d)
    msg = str(info.value)
    assert "declares the sentence-transformers format" in msg
    assert "simulated: a dependency of sentence-transformers failed" in msg


@pytest.mark.parametrize("files", [["model.safetensors"], ["config.json", "tokenizer.json"]])
def test_an_undeclared_model_still_falls_to_model2vec(tmp_path, st_missing, files):
    d = _model_dir(tmp_path, "static", files)
    assert embeddings.choose_backend(d) == "model2vec"


@pytest.mark.parametrize("files", [["config.json"], ["model.safetensors"]])
def test_no_library_at_all_is_the_no_backend_error(tmp_path, monkeypatch, files):
    monkeypatch.setattr(embeddings, "_has_sentence_transformers", lambda: False)
    monkeypatch.setattr(embeddings, "_has_model2vec", lambda: False)
    d = _model_dir(tmp_path, "m", files)
    with pytest.raises(RuntimeError, match="No semantic embedding backend"):
        embeddings.choose_backend(d)


# ── Embedder.__init__: model2vec failure names the missing library ───────────

def _stub_model2vec(monkeypatch, from_pretrained):
    mod = types.ModuleType("model2vec")
    mod.StaticModel = types.SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(sys.modules, "model2vec", mod)


@pytest.mark.parametrize("raised", [
    ValueError("File does not contain tensor embeddings"),
    OSError("no file named model.safetensors"),
])
def test_a_model2vec_load_failure_names_the_missing_library(tmp_path, monkeypatch, st_missing, raised):
    def _boom(name):
        raise raised
    _stub_model2vec(monkeypatch, _boom)
    d = _model_dir(tmp_path, "undeclared", ["model.safetensors"])
    with pytest.raises(RuntimeError) as info:
        embeddings.Embedder(model_name=d)
    msg = str(info.value)
    assert "model2vec could not load" in msg
    assert str(raised) in msg
    assert "sentence-transformers was not available" in msg
    assert info.value.__cause__ is raised


@pytest.mark.parametrize("width", [8, 16])
def test_a_model2vec_model_that_loads_is_used(tmp_path, monkeypatch, st_missing, width):
    class _Static:
        def encode(self, texts):
            return np.ones((len(texts), width), dtype=np.float32)
    _stub_model2vec(monkeypatch, lambda name: _Static())
    d = _model_dir(tmp_path, "static", ["model.safetensors"])
    emb = embeddings.Embedder(model_name=d)
    assert emb.backend == "model2vec"
    assert emb.dim == width


def test_the_import_probe_reports_the_import_error_it_saw(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import -> ImportError
    err = embeddings._sentence_transformers_import_error()
    assert isinstance(err, ImportError)
    assert embeddings._has_sentence_transformers() is False
    stub = types.ModuleType("sentence_transformers")
    monkeypatch.setitem(sys.modules, "sentence_transformers", stub)
    assert embeddings._sentence_transformers_import_error() is None
    assert embeddings._has_sentence_transformers() is True


@pytest.mark.parametrize("text", ["simulated: torch DLL failed", "simulated: tokenizers too old"])
def test_a_failed_import_is_logged_with_its_own_traceback(monkeypatch, caplog, text):
    err = ImportError(text)
    monkeypatch.setattr(embeddings, "_sentence_transformers_import_error", lambda: err)
    with caplog.at_level("WARNING", logger=embeddings.logger.name):
        assert embeddings._has_sentence_transformers() is False
    hits = [r for r in caplog.records if "sentence-transformers import unavailable" in r.getMessage()]
    assert hits and hits[-1].exc_info and hits[-1].exc_info[1] is err


def test_an_importable_library_logs_no_warning(monkeypatch, caplog):
    monkeypatch.setattr(embeddings, "_sentence_transformers_import_error", lambda: None)
    with caplog.at_level("WARNING", logger=embeddings.logger.name):
        assert embeddings._has_sentence_transformers() is True
    assert not [r for r in caplog.records if "import unavailable" in r.getMessage()]


@pytest.mark.parametrize("texts", [["alpha"], ["beta", "gamma"]])
def test_the_fake_name_never_reaches_a_library(monkeypatch, texts):
    """Embedder.__init__ answers "fake" itself; no backend is consulted."""
    def _no(*_a, **_k):
        raise AssertionError("a library was consulted for the fake embedder")
    monkeypatch.setattr(embeddings, "choose_backend", _no)
    emb = embeddings.Embedder(model_name="fake")
    assert emb.backend == "fake"
    assert emb.encode(texts).shape == (len(texts), emb.dim)


@pytest.mark.parametrize("shape", [(4,), (1, 2, 3)])
def test_a_probe_of_the_wrong_shape_is_refused(tmp_path, monkeypatch, st_missing, shape):
    class _Odd:
        def encode(self, texts):
            return np.ones(shape, dtype=np.float32)
    _stub_model2vec(monkeypatch, lambda name: _Odd())
    d = _model_dir(tmp_path, "odd", ["model.safetensors"])
    with pytest.raises(RuntimeError, match="unexpected probe shape"):
        embeddings.Embedder(model_name=d)
