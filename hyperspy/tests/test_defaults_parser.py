# -*- coding: utf-8 -*-
# Copyright 2007-2026 The HyperSpy developers
#
# This file is part of HyperSpy.
#
# HyperSpy is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# HyperSpy is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with HyperSpy. If not, see <https://www.gnu.org/licenses/#GPL>.

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("config_text", "expected_modifiers"),
    [
        (
            "[Plot]\nplatform_shortcuts = macos\n",
            {
                "modifier_dims_01": "shift",
                "modifier_dims_23": "alt+shift",
                "modifier_dims_45": "ctrl+shift",
            },
        ),
        (
            "[Plot]\nplatform_shortcuts = macos\nmodifier_dims_01 = ctrl\n",
            {
                "modifier_dims_01": "ctrl",
                "modifier_dims_23": "alt+shift",
                "modifier_dims_45": "ctrl+shift",
            },
        ),
        (
            "[Plot]\nplatform_shortcuts = macos\nobsolete_option = bad\n",
            {
                "modifier_dims_01": "shift",
                "modifier_dims_23": "alt+shift",
                "modifier_dims_45": "ctrl+shift",
            },
        ),
        (
            "[Plot]\nplatform_shortcuts = macos\nmodifier_dims_01 = ctrl\nobsolete_option = bad\n",
            {
                "modifier_dims_01": "ctrl",
                "modifier_dims_23": "alt+shift",
                "modifier_dims_45": "ctrl+shift",
            },
        ),
    ],
    ids=[
        "preset-only",
        "explicit-modifier-override",
        "preset-after-rewrite",
        "explicit-override-after-rewrite",
    ],
)
def test_platform_preset_loading_precedence(tmp_path, config_text, expected_modifiers):
    config_dir = tmp_path / ".hyperspy"
    config_dir.mkdir()
    (config_dir / "hyperspyrc").write_text(config_text)
    code = (
        "import json\n"
        "from hyperspy.defaults_parser import preferences\n"
        "names = ('modifier_dims_01', 'modifier_dims_23', 'modifier_dims_45')\n"
        "print(json.dumps({name: getattr(preferences.Plot, name) for name in names}))\n"
    )
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).parents[2],
            env={
                **os.environ,
                "HOME": str(tmp_path),
                "USERPROFILE": str(tmp_path),
            },
            check=True,
            capture_output=True,
            text=True,
        )

        assert json.loads(result.stdout) == expected_modifiers


@pytest.mark.parametrize(
    "force_rewrite", [False, True], ids=["generated", "generated-rewrite"]
)
def test_generated_config_allows_changing_preset(tmp_path, force_rewrite):
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
    }
    code = (
        "import json\n"
        "from hyperspy.defaults_parser import preferences\n"
        "names = ('modifier_dims_01', 'modifier_dims_23', 'modifier_dims_45')\n"
        "print(json.dumps({name: getattr(preferences.Plot, name) for name in names}))\n"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[2],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    config_file = tmp_path / ".hyperspy" / "hyperspyrc"
    target_preset = "standard" if sys.platform == "darwin" else "macos"
    replacement = f"platform_shortcuts = {target_preset}"
    if force_rewrite:
        replacement += "\nobsolete_option = bad"
    config_file.write_text(
        config_file.read_text().replace("platform_shortcuts = auto", replacement)
    )
    expected = (
        {
            "modifier_dims_01": "shift",
            "modifier_dims_23": "ctrl",
            "modifier_dims_45": "alt",
        }
        if target_preset == "standard"
        else {
            "modifier_dims_01": "shift",
            "modifier_dims_23": "alt+shift",
            "modifier_dims_45": "ctrl+shift",
        }
    )

    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).parents[2],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

        assert json.loads(result.stdout) == expected


def test_preferences_save_keeps_only_custom_modifier(tmp_path):
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
    }
    save_code = (
        "from hyperspy.defaults_parser import preferences\n"
        "preferences.Plot.platform_shortcuts = 'macos'\n"
        "preferences.Plot.modifier_dims_01 = 'ctrl'\n"
        "preferences.save()\n"
    )
    subprocess.run(
        [sys.executable, "-c", save_code],
        cwd=Path(__file__).parents[2],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    config_text = (tmp_path / ".hyperspy" / "hyperspyrc").read_text()
    assert "modifier_dims_01 = ctrl" in config_text
    assert "modifier_dims_23" not in config_text
    assert "modifier_dims_45" not in config_text

    load_code = (
        "import json\n"
        "from hyperspy.defaults_parser import preferences\n"
        "names = ('modifier_dims_01', 'modifier_dims_23', 'modifier_dims_45')\n"
        "print(json.dumps({name: getattr(preferences.Plot, name) for name in names}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", load_code],
        cwd=Path(__file__).parents[2],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == {
        "modifier_dims_01": "ctrl",
        "modifier_dims_23": "alt+shift",
        "modifier_dims_45": "ctrl+shift",
    }


def test_reset_shortcuts_and_save_restores_defaults(tmp_path):
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
    }
    save_code = (
        "from hyperspy.defaults_parser import preferences\n"
        "p = preferences.Plot\n"
        "p.key_toggle_log = 'g'\n"
        "p.modifier_dims_01 = 'ctrl'\n"
        "p.cmap_signal = 'magma'\n"
        "preferences.save()\n"
        "p.reset_shortcuts()\n"
        "preferences.save()\n"
    )
    subprocess.run(
        [sys.executable, "-c", save_code],
        cwd=Path(__file__).parents[2],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    config_text = (tmp_path / ".hyperspy" / "hyperspyrc").read_text()
    assert "platform_shortcuts = auto" in config_text
    assert "modifier_dims_" not in config_text
    assert "key_toggle_log = l" in config_text
    assert "cmap_signal = magma" in config_text

    code = (
        "import json\n"
        "from hyperspy.defaults_parser import preferences\n"
        "names = ('platform_shortcuts', 'modifier_dims_01', 'modifier_dims_23', "
        "'modifier_dims_45', 'key_toggle_log', 'cmap_signal')\n"
        "print(json.dumps({name: getattr(preferences.Plot, name) for name in names}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[2],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    expected = (
        {
            "platform_shortcuts": "auto",
            "modifier_dims_01": "shift",
            "modifier_dims_23": "alt+shift",
            "modifier_dims_45": "ctrl+shift",
            "key_toggle_log": "l",
            "cmap_signal": "magma",
        }
        if sys.platform == "darwin"
        else {
            "platform_shortcuts": "auto",
            "modifier_dims_01": "shift",
            "modifier_dims_23": "ctrl",
            "modifier_dims_45": "alt",
            "key_toggle_log": "l",
            "cmap_signal": "magma",
        }
    )
    assert json.loads(result.stdout) == expected


def test_default_modifiers_match_platform_defaults(tmp_path):
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
    }
    code = (
        "import json\n"
        "from hyperspy.defaults_parser import preferences\n"
        "names = ('modifier_dims_01', 'modifier_dims_23', 'modifier_dims_45')\n"
        "print(json.dumps({name: getattr(preferences.Plot, name) for name in names}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[2],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    expected = (
        {
            "modifier_dims_01": "shift",
            "modifier_dims_23": "alt+shift",
            "modifier_dims_45": "ctrl+shift",
        }
        if sys.platform == "darwin"
        else {
            "modifier_dims_01": "shift",
            "modifier_dims_23": "ctrl",
            "modifier_dims_45": "alt",
        }
    )
    assert json.loads(result.stdout) == expected
