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

import pytest

from hyperspy.defaults_parser import preferences
from hyperspy.utils import show_keybindings


def _has_line(text, *parts):
    return any(all(part in line for part in parts) for line in text.splitlines())


def test_text_output(capsys):
    show_keybindings()
    captured = capsys.readouterr()
    assert "Navigation" in captured.out
    assert "Plot Interaction" in captured.out
    assert "Widget Resize" in captured.out
    assert "Model Plot" in captured.out
    assert "<p>" not in captured.out


def test_contains_navigation_keys(capsys):
    show_keybindings()
    captured = capsys.readouterr()
    assert "Decrease focused horizontal dimension" in captured.out
    assert "Increase focused horizontal dimension" in captured.out
    assert "Decrease focused vertical dimension" in captured.out
    assert "Increase focused vertical dimension" in captured.out
    assert "Select previous horizontal dimension" in captured.out
    assert "Select next vertical dimension" in captured.out


def test_navigation_uses_configured_keys(capsys):
    names = (
        "key_navigation_left",
        "key_navigation_right",
        "key_navigation_up",
        "key_navigation_down",
        "key_navigation_dimension_left",
        "key_navigation_dimension_right",
    )
    original = {name: getattr(preferences.Plot, name) for name in names}
    try:
        preferences.Plot.trait_set(
            key_navigation_left="k",
            key_navigation_right="j",
            key_navigation_up="i",
            key_navigation_down="u",
            key_navigation_dimension_left="g",
            key_navigation_dimension_right="h",
        )
        show_keybindings(platform="standard")
        captured = capsys.readouterr()
        assert _has_line(captured.out, "k", "Decrease focused horizontal dimension")
        assert _has_line(captured.out, "j", "Increase focused horizontal dimension")
        assert _has_line(captured.out, "i", "Decrease focused vertical dimension")
        assert _has_line(captured.out, "u", "Increase focused vertical dimension")
        assert _has_line(captured.out, "g", "Select previous horizontal dimension")
        assert _has_line(captured.out, "h", "Select next horizontal dimension")
    finally:
        preferences.Plot.trait_set(**original)


def test_default_navigation_keys(capsys):
    show_keybindings(platform="standard")
    captured = capsys.readouterr()
    assert _has_line(captured.out, "shift+←", "Decrease focused horizontal dimension")
    assert _has_line(captured.out, "shift+→", "Increase focused horizontal dimension")
    assert _has_line(captured.out, "shift+↑", "Decrease focused vertical dimension")
    assert _has_line(captured.out, "shift+↓", "Increase focused vertical dimension")
    assert _has_line(
        captured.out, "ctrl+shift+←", "Select previous horizontal dimension"
    )
    assert _has_line(captured.out, "ctrl+shift+→", "Select next horizontal dimension")
    assert _has_line(captured.out, "ctrl+shift+↑", "Select previous vertical dimension")
    assert _has_line(captured.out, "ctrl+shift+↓", "Select next vertical dimension")


def test_contains_plot_keys(capsys):
    show_keybindings()
    captured = capsys.readouterr()
    assert "Toggle second pointer" in captured.out
    assert "Launch contrast adjustment tool" in captured.out
    assert "Toggle log/linear scale" in captured.out


def test_contains_widget_keys(capsys):
    show_keybindings()
    captured = capsys.readouterr()
    assert "Increase widget size" in captured.out
    assert "Decrease widget size" in captured.out
    assert "Jump-to-click on span/cursor" in captured.out
    assert "Snap to 30" in captured.out


def test_contains_model_keys(capsys):
    show_keybindings()
    captured = capsys.readouterr()
    assert "Toggle adjust-position lines" in captured.out
    assert "Toggle plot-components visibility" in captured.out
    assert "Toggle residual display" in captured.out


def test_contains_step_keys(capsys):
    show_keybindings()
    captured = capsys.readouterr()
    assert "step multiplier" in captured.out.lower()


def test_no_html_in_output(capsys):
    show_keybindings()
    captured = capsys.readouterr()
    assert "<table>" not in captured.out
    assert "<tr>" not in captured.out
    assert "<td>" not in captured.out


def test_platform_macos_shows_symbols(capsys):
    show_keybindings(platform="macos")
    captured = capsys.readouterr()
    assert _has_line(captured.out, "⇧+←", "Decrease focused horizontal dimension")
    assert _has_line(captured.out, "⌃+⇧+←", "Select previous horizontal dimension")
    assert "fn+↑" in captured.out


def test_platform_standard_shows_raw(capsys):
    show_keybindings(platform="standard")
    captured = capsys.readouterr()
    assert "⌃" not in captured.out
    assert "⌥" not in captured.out
    assert "fn+" not in captured.out
    assert "ctrl+shift+←" in captured.out


def test_platform_none_matches_auto(capsys):
    show_keybindings()
    expected = capsys.readouterr().out
    show_keybindings(platform="auto")
    assert capsys.readouterr().out == expected


def test_invalid_platform(capsys):
    with pytest.raises(ValueError):
        show_keybindings(platform="invalid")
