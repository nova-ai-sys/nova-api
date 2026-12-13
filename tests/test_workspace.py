"""File tools read inside the workspace and nowhere else."""

from __future__ import annotations

import os

import pytest

from tools.files import list_directory, read_text_file
from tools.workspace import OutsideWorkspace, resolve_in_workspace, workspace_root


@pytest.fixture
def ws():
    root = workspace_root()
    (root / "notes.txt").write_text("hello")
    return root


def test_relative_paths_resolve_inside_the_workspace(ws):
    assert read_text_file.invoke({"file_path": "notes.txt"}).endswith("hello")


def test_absolute_path_inside_is_allowed(ws):
    out = read_text_file.invoke({"file_path": str(ws / "notes.txt")})
    assert out.endswith("hello")


@pytest.mark.parametrize("path", ["../secret.txt", "/etc/hosts", "~/.ssh/id_rsa"])
def test_paths_outside_are_refused(ws, path):
    out = read_text_file.invoke({"file_path": path})
    assert out.startswith("Error:")
    assert "outside the NOVA workspace" in out


def test_symlink_out_of_the_workspace_is_refused(ws, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("password")
    os.symlink(secret, ws / "link.txt")
    with pytest.raises(OutsideWorkspace):
        resolve_in_workspace("link.txt")
    assert "password" not in read_text_file.invoke({"file_path": "link.txt"})


def test_listing_defaults_to_the_workspace_and_hides_its_location(ws):
    out = list_directory.invoke({})
    assert "notes.txt" in out
    assert str(ws) not in out


def test_listing_outside_is_refused(ws):
    assert "outside the NOVA workspace" in list_directory.invoke({"path": "/"})
