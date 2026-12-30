"""Regression tests from the Apple M5 Pro (48 GB) report.

Covers: reclaimable-RAM measurement, Metal working-set budget, ARM CPUs not being
judged on AVX, runtime status when Ollama is absent, quantization provenance, and
the quiet local-Ollama probe. No numeric scoring is involved anywhere.
"""

from __future__ import annotations

import logging

from ai_model_detector import registry
from ai_model_detector.registry import (
    _infer_quantization,
    _infer_quantization_with_source,
)
from ai_model_detector.scanner import (
    CPUProfile,
    DiskProfile,
    GPUDevice,
    RAMProfile,
    SystemProfile,
    _metal_working_set_gb,
    _parse_vm_stat_available,
)
from ai_model_detector.scorer import RAMFit, available_budget_gb, evaluate_model

from .hardware_fixtures import make_model, profile_intel_mac_8gb

VM_STAT_SAMPLE = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               50000.
Pages active:                            400000.
Pages inactive:                          300000.
Pages speculative:                        10000.
Pages purgeable:                          20000.
"""


def profile_m_series(
    total_gb: float = 48.0,
    available_gb: float = 30.0,
    gpu_budget_gb: float | None = 36.0,
    ollama_installed: bool = True,
) -> SystemProfile:
    """Apple Silicon profile shaped like what the scanner reports."""
    return SystemProfile(
        os_name="Darwin",
        os_version="27.3.0",
        os_arch="arm64",
        cpu=CPUProfile(
            brand="Apple M5 Pro",
            cores_physical=18,
            cores_logical=18,
            frequency_max_mhz=0.0,
            architecture="arm64",
            supports_avx=False,
            supports_avx2=False,
            supports_avx512=False,
            supports_f16c=False,
            arm_features=["NEON", "FP16", "DotProd"],
        ),
        ram=RAMProfile(
            total_gb=total_gb,
            available_gb=available_gb,
            speed_mhz=None,
            gpu_budget_gb=gpu_budget_gb,
        ),
        gpus=[
            GPUDevice(
                name="Apple M5 Pro",
                vram_gb=0.0,
                driver_version=None,
                metal_support=True,
                cuda_version=None,
                rocm_version=None,
                vulkan_support=False,
                is_integrated=True,
            )
        ],
        disk=DiskProfile(free_gb=700.0, total_gb=926.0, mount="/"),
        ollama_installed=ollama_installed,
        ollama_version="0.34.2" if ollama_installed else None,
        metal_available=True,
        source="test_fixture",
    )


# ── 1. reclaimable RAM / Metal budget ──────────────────────────────────────────


def test_vm_stat_counts_reclaimable_memory_not_just_free():
    got = _parse_vm_stat_available(VM_STAT_SAMPLE, 16384)
    assert got == (50000 + 300000 + 10000) * 16384  # free + inactive + speculative
    free_only = 50000 * 16384
    assert got > free_only * 5, "inactive pages must count as reclaimable"


def test_vm_stat_does_not_double_count_purgeable():
    with_purgeable = _parse_vm_stat_available(VM_STAT_SAMPLE, 16384)
    assert with_purgeable == 360000 * 16384


def test_vm_stat_garbage_returns_zero():
    assert _parse_vm_stat_available("not vm_stat output", 4096) == 0


def test_metal_budget_defaults_scale_with_ram(monkeypatch):
    monkeypatch.setattr("ai_model_detector.scanner._sysctl_int", lambda name: None)
    assert _metal_working_set_gb(48.0) == 36.0  # 3/4 above 36 GB
    assert abs(_metal_working_set_gb(16.0) - 10.67) < 0.01  # 2/3 at or below 36 GB


def test_metal_budget_honors_wired_limit_override(monkeypatch):
    monkeypatch.setattr(
        "ai_model_detector.scanner._sysctl_int",
        lambda name: 20480 if name == "iogpu.wired_limit_mb" else None,
    )
    assert _metal_working_set_gb(48.0) == 20.0


def test_budget_is_capped_by_metal_limit():
    assert available_budget_gb(profile_m_series(available_gb=30.0, gpu_budget_gb=36.0)) == 30.0
    assert available_budget_gb(profile_m_series(available_gb=44.0, gpu_budget_gb=36.0)) == 36.0
    assert available_budget_gb(profile_intel_mac_8gb()) == 2.4  # no cap off Apple Silicon


def test_known_small_model_fits_on_48gb_mac_with_realistic_available_ram():
    model = make_model("qwen3", "8b-q4_k_m", size_gb=4.9, quantization="q4_k_m")
    result = evaluate_model(model, profile_m_series(available_gb=30.0))
    assert result.ram_fit == RAMFit.FITS


def test_same_model_was_wrongly_blocked_by_free_pages_only_measurement():
    """Documents the original bug: a 0.8 GB 'available' reading can't fit a 4.9 GB model."""
    model = make_model("qwen3", "8b-q4_k_m", size_gb=4.9, quantization="q4_k_m")
    result = evaluate_model(model, profile_m_series(available_gb=0.8))
    assert result.ram_fit != RAMFit.FITS


def test_model_larger_than_metal_budget_is_not_fits():
    model = make_model("huge", "70b-q4_k_m", size_gb=40.0, quantization="q4_k_m")
    result = evaluate_model(model, profile_m_series(available_gb=44.0, gpu_budget_gb=36.0))
    assert result.ram_fit != RAMFit.FITS


# ── 2. ARM CPUs are not judged on AVX ──────────────────────────────────────────


def test_arm_cpu_gets_no_avx_warning():
    model = make_model("qwen3", "8b-q4_k_m", size_gb=4.9, quantization="q4_k_m")
    result = evaluate_model(model, profile_m_series())
    assert not any("AVX" in w and "No AVX" in w for w in result.warnings)
    assert any("ARM CPU" in e for e in result.explanation)


def test_x86_cpu_without_avx_still_warns():
    profile = profile_intel_mac_8gb()
    profile.cpu.supports_avx = False
    profile.cpu.supports_avx2 = False
    model = make_model("llama3.2", "3b", size_gb=2.0, quantization="q4_k_m")
    result = evaluate_model(model, profile)
    assert any("AVX" in w for w in result.warnings)


# ── 3. runtime status when Ollama is absent ────────────────────────────────────


def test_runtime_unverified_when_ollama_not_installed():
    model = make_model("qwen3", "8b-q4_k_m", size_gb=4.9, quantization="q4_k_m")
    result = evaluate_model(model, profile_m_series(ollama_installed=False))
    assert result.ollama_installed is False
    assert any("Runtime unverified" in w for w in result.warnings)
    assert result.installable  # pullability is a separate fact


def test_runtime_note_not_shown_as_unverified_when_ollama_present():
    model = make_model("qwen3", "8b-q4_k_m", size_gb=4.9, quantization="q4_k_m")
    result = evaluate_model(model, profile_m_series(ollama_installed=True))
    assert result.ollama_installed is True
    assert not any("Runtime unverified" in w for w in result.warnings)


# ── 4. local Ollama probe is quiet ─────────────────────────────────────────────


def test_local_probe_skipped_when_ollama_not_installed(monkeypatch):
    monkeypatch.setattr(registry.shutil, "which", lambda name: None)

    def boom(*a, **k):
        raise AssertionError("must not query localhost when Ollama is absent")

    monkeypatch.setattr(registry, "_http_get", boom)
    assert registry._fetch_local_ollama_models() == []


def test_quiet_http_failure_logs_at_debug_not_warning(caplog):
    with caplog.at_level(logging.DEBUG, logger=registry.logger.name):
        assert registry._http_get("http://127.0.0.1:9/x", timeout=1, quiet=True) is None
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_loud_http_failure_still_warns(caplog):
    with caplog.at_level(logging.DEBUG, logger=registry.logger.name):
        assert registry._http_get("http://127.0.0.1:9/x", timeout=1) is None
    assert [r for r in caplog.records if r.levelno == logging.WARNING]


# ── 6. quantization formats and provenance ─────────────────────────────────────


def test_nvfp4_is_not_mislabelled_as_q4_0():
    assert _infer_quantization_with_source("2b-nvfp4") == ("nvfp4", "tag")


def test_bf16_is_not_shadowed_by_f16():
    assert _infer_quantization("7b-bf16") == "bf16"


def test_explicit_quant_in_tag_is_marked_as_stated():
    assert _infer_quantization_with_source("2b-q4_K_M") == ("q4_k_m", "tag")


def test_size_only_tag_is_marked_as_assumed_default():
    assert _infer_quantization_with_source("2b") == ("q4_0", "inferred_default")


def test_no_signal_is_unknown():
    assert _infer_quantization_with_source("latest") == ("unknown", "unknown")


def test_new_quant_formats_have_size_heuristics():
    from ai_model_detector.scorer import _bytes_per_param

    for q in ("nvfp4", "mxfp4", "fp8", "int8", "int4", "fp16"):
        assert _bytes_per_param(q) != _bytes_per_param("unknown") or q == "unknown"
