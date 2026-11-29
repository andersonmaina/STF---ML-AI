"""
Unit tests for Presets, Project Pipeline Runner, and CLI commands.
"""

import pytest

from core.cli import build_parser
from core.project.preset import preset_manager
from core.project.runner import PipelineRunner


def test_preset_manager_xauusd():
    presets = preset_manager.list_presets()
    assert "XAUUSD" in presets

    xau = preset_manager.load_preset("XAUUSD")
    assert xau.symbol == "XAUUSD"
    assert xau.contract_size == 100.0
    assert xau.default_timeframe == "M15"
    assert "Asian" in xau.sessions
    assert "London" in xau.sessions
    assert "NewYork" in xau.sessions


def test_pipeline_runner_end_to_end():
    preset = preset_manager.load_preset("XAUUSD")
    runner = PipelineRunner()
    result = runner.run_from_preset(preset)

    assert result.duration_sec > 0
    assert result.backtest is not None
    assert result.backtest.metrics is not None
    assert len(result.backtest.equity_curve) >= 1


def test_cli_parser():
    parser = build_parser()
    args_run = parser.parse_args(["run-preset", "--preset", "XAUUSD"])
    assert args_run.command == "run-preset"
    assert args_run.preset == "XAUUSD"

    args_gen = parser.parse_args(["generate-data", "--symbol", "XAUUSD", "--bars", "500"])
    assert args_gen.command == "generate-data"
    assert args_gen.bars == 500
