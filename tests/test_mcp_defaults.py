"""NOVA connects to no remote MCP server unless the user configures one."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nova_mcp import client


@pytest.mark.asyncio
async def test_without_a_config_file_no_server_is_contacted(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "_CONFIG_PATH", tmp_path / "mcp_servers.json")
    assert client.load_mcp_config() == {}
    assert await client.load_mcp_tools() == []


def test_the_example_file_shows_the_format():
    example = Path(client.__file__).resolve().parent.parent / "mcp_servers.example.json"
    servers = json.loads(example.read_text())
    assert all("transport" in server for server in servers.values())
