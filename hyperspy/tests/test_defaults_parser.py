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


def _environment(tmp_path):
    return {
        **os.environ,
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
    }


def _read_shortcuts(tmp_path, names):
    code = (
        "import json\n"
        "from hyperspy.defaults_parser import preferences\n"
        f"names = {tuple(names)!r}\n"
        "print(json.dumps({name: getattr(preferences.Plot, name) for name in names}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[2],
        env=_environment(tmp_path),
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def test_generated_config_allows_changing_navigation_keys(tmp_path):
    names = (
        "key_navigation_left",
        "key_navigation_dimension_right",
    )
    assert _read_shortcuts(tmp_path, names) == {
        "key_navigation_left": "shift+left",
        "key_navigation_dimension_right": "ctrl+shift+right",
    }

    config_file = tmp_path / ".hyperspy" / "hyperspyrc"
    config_text = config_file.read_text()
    assert "key_navigation_left = shift+left" in config_text
    config_file.write_text(
        config_text.replace(
            "key_navigation_left = shift+left",
            "key_navigation_left = alt+left",
        )
    )

    expected = {
        "key_navigation_left": "alt+left",
        "key_navigation_dimension_right": "ctrl+shift+right",
    }
    for _ in range(2):
        assert _read_shortcuts(tmp_path, names) == expected


def test_config_rewrite_preserves_navigation_changes(tmp_path):
    names = (
        "key_navigation_left",
        "key_navigation_dimension_right",
    )
    config_dir = tmp_path / ".hyperspy"
    config_dir.mkdir()
    (config_dir / "hyperspyrc").write_text(
        "[Plot]\n"
        "key_navigation_left = alt+left\n"
        "key_navigation_dimension_right = alt+shift+right\n"
        "obsolete_option = bad\n"
    )
    expected = {
        "key_navigation_left": "alt+left",
        "key_navigation_dimension_right": "alt+shift+right",
    }
    for _ in range(2):
        assert _read_shortcuts(tmp_path, names) == expected
    config_text = (config_dir / "hyperspyrc").read_text()
    assert "obsolete_option" not in config_text


def test_preferences_save_roundtrips_navigation_keys(tmp_path):
    save_code = (
        "from hyperspy.defaults_parser import preferences\n"
        "preferences.Plot.key_navigation_left = 'alt+left'\n"
        "preferences.Plot.key_navigation_dimension_down = 'alt+shift+down'\n"
        "preferences.save()\n"
    )
    subprocess.run(
        [sys.executable, "-c", save_code],
        cwd=Path(__file__).parents[2],
        env=_environment(tmp_path),
        check=True,
        capture_output=True,
        text=True,
    )

    config_text = (tmp_path / ".hyperspy" / "hyperspyrc").read_text()
    assert "key_navigation_left = alt+left" in config_text
    assert "key_navigation_dimension_down = alt+shift+down" in config_text

    names = (
        "key_navigation_left",
        "key_navigation_dimension_down",
    )
    assert _read_shortcuts(tmp_path, names) == {
        "key_navigation_left": "alt+left",
        "key_navigation_dimension_down": "alt+shift+down",
    }


@pytest.mark.parametrize("obsolete_option", [False, True])
def test_reset_shortcuts_and_save_restores_defaults(tmp_path, obsolete_option):
    save_code = (
        "from hyperspy.defaults_parser import preferences\n"
        "p = preferences.Plot\n"
        "p.key_toggle_log = 'g'\n"
        "p.key_navigation_left = 'h'\n"
        "p.key_navigation_dimension_left = 'g'\n"
        "p.cmap_signal = 'magma'\n"
        "preferences.save()\n"
        "p.reset_shortcuts()\n"
        "preferences.save()\n"
    )
    if obsolete_option:
        config_dir = tmp_path / ".hyperspy"
        config_dir.mkdir()
        (config_dir / "hyperspyrc").write_text("[Plot]\nobsolete_option = bad\n")
    subprocess.run(
        [sys.executable, "-c", save_code],
        cwd=Path(__file__).parents[2],
        env=_environment(tmp_path),
        check=True,
        capture_output=True,
        text=True,
    )

    config_text = (tmp_path / ".hyperspy" / "hyperspyrc").read_text()
    assert "key_toggle_log = l" in config_text
    assert "key_navigation_left = shift+left" in config_text
    assert "key_navigation_dimension_left = ctrl+shift+left" in config_text
    assert "cmap_signal = magma" in config_text
    assert "obsolete_option" not in config_text

    names = (
        "key_toggle_log",
        "key_navigation_left",
        "key_navigation_dimension_left",
        "cmap_signal",
    )
    assert _read_shortcuts(tmp_path, names) == {
        "key_toggle_log": "l",
        "key_navigation_left": "shift+left",
        "key_navigation_dimension_left": "ctrl+shift+left",
        "cmap_signal": "magma",
    }
