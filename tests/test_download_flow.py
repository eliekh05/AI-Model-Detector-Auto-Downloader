"""Download flow: cancel/failure messaging, progress frames, exact installed check, quant tags."""

from __future__ import annotations

import subprocess

import pytest

from ai_model_detector import cli, downloader
from ai_model_detector.downloader import (
    DownloadResult,
    _FrameFilter,
    _model_listed,
    _progress_frames,
    pull_model,
)
from ai_model_detector.registry import _infer_quantization_with_source
from ai_model_detector.scorer import _bytes_per_param

# What `ollama pull` really emits when piped: several frames joined by cursor codes.
RAW = (
    "\x1b[?2026h\x1b[?25l\x1b[1Gpulling manifest ⠋ \x1b[K\x1b[?25h\x1b[?2026l"
    "\x1b[?2026h\x1b[?25l\x1b[1Gpulling manifest ⠙ \x1b[K\x1b[?25h\x1b[?2026l"
    "\x1b[?2026h\x1b[?25l\x1b[A\x1b[1Gpulling manifest \x1b[K\n"
    "pulling model:   0% ▕          ▏  464 B/ 19 GB\x1b[K\n"
)


# ── progress frames ────────────────────────────────────────────────────────────


def test_frames_are_split_not_concatenated():
    frames = _progress_frames(RAW)
    assert frames[0] == "pulling manifest ⠋"
    assert frames[1] == "pulling manifest ⠙"
    assert any(f.startswith("pulling model:") for f in frames)
    assert all("\x1b" not in f for f in frames)
    assert not any("⠋" in f and "⠙" in f for f in frames), "frames must not run together"


def test_filter_shows_each_status_once_and_throttles_progress():
    flt = _FrameFilter()
    shown = [f for f in _progress_frames(RAW) if flt.accept(f)]
    assert sum(f.startswith("pulling manifest") for f in shown) == 1
    bar = "pulling model:  {p:>2}% ▕ x ▏ 1 GB/ 19 GB"
    fresh = _FrameFilter()  # the RAW sample above already consumed the 0% frame
    emitted = [p for p in range(0, 101) if fresh.accept(bar.format(p=p))]
    assert emitted[0] == 0 and emitted[-1] == 100
    assert len(emitted) <= 23  # roughly every 5%, not 101 lines


# ── pull_model outcomes ────────────────────────────────────────────────────────


@pytest.fixture
def with_ollama(monkeypatch):
    monkeypatch.setattr(downloader.shutil, "which", lambda name: "/usr/bin/ollama")
    monkeypatch.setattr(downloader, "_ollama_model_exists", lambda tag: False)


def test_passthrough_success(monkeypatch, with_ollama):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0))
    result, _ = pull_model("qwen3:8b", passthrough=True)
    assert result == DownloadResult.SUCCESS


def test_passthrough_failure_has_exit_code(monkeypatch, with_ollama):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1))
    result, msg = pull_model("nope:1b", passthrough=True)
    assert result == DownloadResult.PULL_FAILED and "code 1" in msg


def test_ctrl_c_in_passthrough_is_cancelled(monkeypatch, with_ollama):
    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "run", interrupted)
    result, msg = pull_model("qwen3:8b", passthrough=True)
    assert result == DownloadResult.CANCELLED and "cancelled" in msg.lower()


def test_child_sigint_exit_code_is_cancelled(monkeypatch, with_ollama):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 130))
    assert pull_model("qwen3:8b", passthrough=True)[0] == DownloadResult.CANCELLED


def test_passthrough_is_auto_chosen_only_in_a_terminal_without_callback(monkeypatch, with_ollama):
    seen = {}
    monkeypatch.setattr(downloader, "_pull_passthrough", lambda tag: seen.setdefault("pt", (DownloadResult.SUCCESS, "")))
    monkeypatch.setattr(downloader.sys.stdout, "isatty", lambda: True, raising=False)
    pull_model("a:1b")
    assert "pt" in seen


# ── CLI closing message ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (DownloadResult.SUCCESS, "m:1b"),
        (DownloadResult.ALREADY_EXISTS, "m:1b"),
        (DownloadResult.CANCELLED, None),
        (DownloadResult.PULL_FAILED, None),
        (DownloadResult.OLLAMA_MISSING, None),
    ],
)
def test_confirm_and_pull_reports_installed_only_on_success(monkeypatch, result, expected):
    monkeypatch.setattr(cli, "start_ollama_serve", lambda: None)
    monkeypatch.setattr(cli, "pull_model", lambda tag, on_output=None: (result, "msg"))
    monkeypatch.setattr(cli, "print_download_result", lambda r, m: None)
    assert cli._confirm_and_pull("m:1b") == expected


def test_done_message_names_the_model_and_is_silent_otherwise(capsys):
    cli._print_done(None)
    assert capsys.readouterr().out == ""
    cli._print_done("muse-glimmer-1.5:30b")
    out = capsys.readouterr().out
    assert "ollama run" in out and "muse-glimmer-1.5:30b" in out and "<model>" not in out


# ── exact installed-model check ────────────────────────────────────────────────

LIST_OUT = """NAME                ID        SIZE    MODIFIED
llama3.2:3b         abc       2.0 GB  2 days ago
qwen3:latest        def       5.2 GB  1 week ago
hf.co/org/m:Q4_K_M  ghi       4.0 GB  3 days ago
"""


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("llama3.2:3b", True),
        ("llama3.2:1b", False),  # same model, different tag
        ("llama3", False),  # substring of an installed name
        ("qwen3", True),  # bare name means :latest
        ("qwen3:8b", False),
        ("hf.co/org/m:Q4_K_M", True),
    ],
)
def test_installed_check_is_exact(tag, expected):
    assert _model_listed(LIST_OUT, tag) is expected


# ── quantization tokens seen in the wild ───────────────────────────────────────


@pytest.mark.parametrize(
    ("tag", "quant"),
    [
        ("30b-q4_K", "q4_k"),
        ("27b-q2_0", "q2_0"),
        ("8b-q5_1", "q5_1"),
        ("8b-q4_K_M", "q4_k_m"),
        ("7b-iq2_xxs", "iq2_xxs"),
        ("7b-bf16", "bf16"),
        ("2b-nvfp4", "nvfp4"),
    ],
)
def test_quantization_stated_in_tag_is_read_not_assumed(tag, quant):
    assert _infer_quantization_with_source(tag) == (quant, "tag")


def test_size_only_tags_are_still_marked_assumed():
    assert _infer_quantization_with_source("30b") == ("q4_0", "inferred_default")


def test_unlisted_gguf_quant_gets_a_bits_based_size_heuristic():
    assert _bytes_per_param("q2_0") < _bytes_per_param("q4_0") < _bytes_per_param("q5_1") < _bytes_per_param("q8_0")
