"""GUI wiring builds without launching a server, and the --list-models CLI fast-path works
(it must NOT load models — the _CLI_INFO guard)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
def test_build_ui_constructs_a_blocks(app_module):
    import gradio as gr
    demo = app_module.build_ui()              # builds the analyze tab + the review tab, no launch
    assert isinstance(demo, gr.Blocks)


def test_list_models_cli_exits_clean_without_loading_models():
    env = {**os.environ, "PYTHONPATH": str(ROOT), "DET_DEVICE": "cpu", "GUI_DEVICE": "cpu"}
    r = subprocess.run([sys.executable, "-m", "src.gui.app", "--list-models"],
                       cwd=str(ROOT), capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0
    assert "current" in r.stdout                # the GLASS_MODELS registry is printed
