"""Registry size resolution (Ollama manifests), performance confidence, card layout.

No numeric scoring is involved. Network access is always mocked.
"""

from __future__ import annotations

import json

import pytest

from ai_model_detector import display, registry
from ai_model_detector.registry import (
    _manifest_url,
    _parse_manifest_size_gb,
    resolve_sizes,
)
from ai_model_detector.scorer import Confidence, RAMFit, evaluate_model

from .hardware_fixtures import make_model
from .test_apple_silicon_and_provenance import profile_m_series

GB = 1024**3
MODEL_T = "application/vnd.ollama.image.model"
PROJ_T = "application/vnd.ollama.image.projector"


def manifest(*layers: tuple[str, int]) -> str:
    return json.dumps(
        {
            "schemaVersion": 2,
            "config": {"mediaType": "application/vnd.docker.container.image.v1+json", "size": 500},
            "layers": [{"mediaType": t, "size": n, "digest": "sha256:x"} for t, n in layers],
        }
    )


# ── manifest parsing ───────────────────────────────────────────────────────────


def test_manifest_sums_weight_layers_only():
    text = manifest(
        (MODEL_T, int(4.0 * GB)),
        (PROJ_T, int(0.5 * GB)),
        ("application/vnd.ollama.image.template", 1500),
        ("application/vnd.ollama.image.license", 11000),
    )
    assert _parse_manifest_size_gb(text) == pytest.approx(4.5, abs=0.001)


def test_manifest_without_weights_stays_unknown():
    assert _parse_manifest_size_gb(manifest(("application/vnd.ollama.image.template", 1500))) is None


def test_manifest_with_tiny_model_layer_stays_unknown():
    """Remote-hosted tags ship a stub, not weights; never present them as a tiny model."""
    assert _parse_manifest_size_gb(manifest((MODEL_T, 2048))) is None


@pytest.mark.parametrize("bad", ["", "not json", "[]", '{"layers": "nope"}', '{"layers": [1, 2]}'])
def test_malformed_manifest_is_unknown_not_a_crash(bad):
    assert _parse_manifest_size_gb(bad) is None


def test_manifest_url_for_library_and_namespaced_models():
    assert _manifest_url("llama3.2", "3b") == "https://registry.ollama.ai/v2/library/llama3.2/manifests/3b"
    assert _manifest_url("someone/model", "7b") == "https://registry.ollama.ai/v2/someone/model/manifests/7b"


# ── resolve_sizes ──────────────────────────────────────────────────────────────


def _fake_registry(monkeypatch, responses: dict[str, str | None]):
    calls: list[str] = []

    def fake_get(url, params=None, timeout=0, *, quiet=False, headers=None):
        calls.append(url)
        assert headers and "manifest" in headers.get("Accept", "")
        return responses.get(url)

    monkeypatch.setattr(registry, "_http_get", fake_get)
    return calls


def test_resolve_sizes_fills_only_unknown_pullable_models(monkeypatch):
    unknown = make_model("qwen3", "8b-q4_k_m", quantization="q4_k_m")
    cloud = make_model("glm-5.3", "cloud")
    sized = make_model("llama3.2", "3b", size_gb=2.0, quantization="q4_k_m")
    hf = make_model("org/model-gguf", "latest", ollama_pullable=False)
    failing = make_model("ghost", "1b")
    calls = _fake_registry(
        monkeypatch,
        {
            _manifest_url("qwen3", "8b-q4_k_m"): manifest((MODEL_T, int(4.9 * GB))),
            _manifest_url("ghost", "1b"): None,
        },
    )

    n = resolve_sizes([unknown, cloud, sized, hf, failing])

    assert n == 1
    assert unknown.size_gb == pytest.approx(4.9, abs=0.001)
    assert unknown.size_source == "registry_manifest"
    assert unknown.ram_required_gb == pytest.approx(round(4.9 * 1.25, 1), abs=0.11)
    assert sized.size_gb == 2.0 and sized.size_source == "unknown"  # untouched
    assert cloud.size_gb == 0 and hf.size_gb == 0 and failing.size_gb == 0
    assert _manifest_url("glm-5.3", "cloud") not in calls  # cloud tags never queried
    assert not any("model-gguf" in c for c in calls)  # HF models never queried


def test_resolved_size_turns_unknown_into_a_real_verdict():
    profile = profile_m_series(available_gb=30.0)
    model = make_model("qwen3", "8b-q4_k_m", quantization="q4_k_m")
    assert evaluate_model(model, profile).ram_fit == RAMFit.UNKNOWN
    model.size_gb = 4.9
    model.ram_required_gb = 6.1
    assert evaluate_model(model, profile).ram_fit == RAMFit.FITS


def test_unresolvable_model_never_becomes_fits(monkeypatch):
    model = make_model("ghost", "1b", quantization="q4_k_m")
    _fake_registry(monkeypatch, {})
    resolve_sizes([model])
    assert evaluate_model(model, profile_m_series()).ram_fit == RAMFit.UNKNOWN


def test_fetch_registry_resolves_sizes_by_default_and_can_opt_out(monkeypatch):
    def build():
        return [make_model("qwen3", "8b", quantization="q4_k_m")]

    seen = {"resolve": 0}
    monkeypatch.setattr(registry, "_fetch_ollama_library", build)
    monkeypatch.setattr(registry, "_fetch_local_ollama_models", lambda: [])
    monkeypatch.setattr(registry, "_fetch_hf_popular_models", lambda: [])
    monkeypatch.setattr(registry, "_fetch_known_issues", lambda: {})
    monkeypatch.setattr(registry, "resolve_sizes", lambda models, **k: seen.__setitem__("resolve", seen["resolve"] + 1) or 0)

    registry.fetch_registry(include_hf=False)
    assert seen["resolve"] == 1
    registry.fetch_registry(include_hf=False, resolve_model_sizes=False)
    assert seen["resolve"] == 1


# ── performance confidence ─────────────────────────────────────────────────────


def test_speed_estimate_is_low_confidence_when_size_unknown():
    model = make_model("molmo3", "4b", quantization="q4_0")  # size unknown, only name hints ~4B
    result = evaluate_model(model, profile_m_series())
    assert result.estimated_tps > 0
    assert result.tps_confidence == Confidence.LOW


def test_speed_estimate_keeps_accelerator_confidence_when_size_known():
    model = make_model("qwen3", "8b-q4_k_m", size_gb=4.9, quantization="q4_k_m")
    result = evaluate_model(model, profile_m_series())
    assert result.tps_confidence != Confidence.LOW


# ── card layout ────────────────────────────────────────────────────────────────

LONG = (
    "Evidence: UNVERIFIED (incomplete size/RAM metadata); missing: disk/weight size, "
    "stated RAM requirement; ~2B params; accel=metal_apple; perf=estimated"
)


@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("cols", [60, 80, 140])
def test_every_card_row_has_the_same_visible_width(monkeypatch, capsys, color, cols):
    monkeypatch.setattr(display.shutil, "get_terminal_size", lambda fallback=(100, 24): type("S", (), {"columns": cols})())
    monkeypatch.setattr(display, "_COLOR_ENABLED", color)
    display._print_card(
        "#1  molmo3:4b  UNKNOWN",
        [display._dim("Size:") + " size unknown  " + LONG, display._dim("short")],
        "yellow",
    )
    rows = [r for r in capsys.readouterr().out.splitlines() if r.strip()]
    widths = {display._visible_len(r) for r in rows}
    assert len(widths) == 1, f"ragged card: {sorted(widths)}"
    assert max(widths) <= cols


def test_long_line_is_wrapped_not_truncated(monkeypatch, capsys):
    monkeypatch.setattr(display.shutil, "get_terminal_size", lambda fallback=(100, 24): type("S", (), {"columns": 70})())
    monkeypatch.setattr(display, "_COLOR_ENABLED", False)
    display._print_card("t", [LONG], "dim")
    out = capsys.readouterr().out
    for word in ("disk/weight", "accel=metal_apple", "perf=estimated"):
        assert word in out


# ── cloud-hosted tags are not local candidates ─────────────────────────────────


@pytest.mark.parametrize("tag", ["cloud", "Cloud", "480b-cloud", "120b-cloud", "q4_k_m-cloud"])
def test_cloud_tags_are_detected(tag):
    assert registry._is_remote_tag(tag)


@pytest.mark.parametrize("tag", ["3b", "8b-q4_k_m", "latest", "cloudy", "scloud", "cloud-7b"])
def test_local_tags_are_not_flagged(tag):
    assert not registry._is_remote_tag(tag)


def test_rank_models_never_returns_cloud_hosted_models():
    from ai_model_detector.scorer import rank_models

    remote = make_model("glm-5.3", "cloud", size_gb=1.0, quantization="q4_k_m")
    remote.remote_hosted = True
    local = make_model("qwen3", "8b-q4_k_m", size_gb=4.9, quantization="q4_k_m")
    ranked = rank_models([remote, local], profile_m_series(), top_n=10)
    assert [r.model.full_tag for r in ranked] == ["qwen3:8b-q4_k_m"]


def test_cli_notes_how_many_cloud_tags_were_excluded():
    from ai_model_detector.cli import _remote_note

    a = make_model("a", "cloud")
    a.remote_hosted = True
    b = make_model("b", "120b-cloud")
    b.remote_hosted = True
    c = make_model("c", "3b")
    assert "2 cloud-hosted tag(s) excluded" in _remote_note([a, b, c])
    assert _remote_note([c]) is None
