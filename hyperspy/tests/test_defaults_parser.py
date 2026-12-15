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
                "modifier_dims_01": "ctrl+alt",
                "modifier_dims_23": "shift",
                "modifier_dims_45": "alt+shift",
            },
        ),
        (
            "[Plot]\nplatform_shortcuts = macos\nmodifier_dims_01 = ctrl+shift\n",
            {
                "modifier_dims_01": "ctrl+shift",
                "modifier_dims_23": "shift",
                "modifier_dims_45": "alt+shift",
            },
        ),
        (
            "[Plot]\nplatform_shortcuts = macos\nobsolete_option = bad\n",
            {
                "modifier_dims_01": "ctrl+alt",
                "modifier_dims_23": "shift",
                "modifier_dims_45": "alt+shift",
            },
        ),
    ],
    ids=["preset-only", "explicit-modifier-override", "preset-after-rewrite"],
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
