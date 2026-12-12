"""Per-target SSH certificate policy, control connections and tunnel doctor."""

from __future__ import annotations

import datetime
import logging
import shlex

import pytest

from sucoder import cli, sshconfig
from sucoder.config import ConfigError, ConfigWarning, _parse_remote_config, _parse_slurm_config
from sucoder.tunnel import SshControl

CERT = "/home/u/.ssh/ssh_certs/brc_cert"


# --------------------------------------------------------------------------
# Config parsing
# --------------------------------------------------------------------------

def test_parse_remote_config_expands_cert_file(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    rc = _parse_remote_config(
        {"gateway": "gw", "transfer_host": "dtn", "cert_file": "~/.ssh/ssh_certs/brc_cert"}
    )
    assert rc.cert_file is not None
    assert rc.cert_file.is_absolute()
    assert "~" not in str(rc.cert_file)
    assert str(rc.cert_file).endswith(".ssh/ssh_certs/brc_cert")


def test_parse_remote_config_cert_file_absent_is_none() -> None:
    rc = _parse_remote_config({"gateway": "gw", "transfer_host": "dtn"})
    assert rc.cert_file is None


@pytest.mark.parametrize("value", [None, False, 1, "", "login", ["gateway"], {}])
def test_parse_remote_config_rejects_invalid_cert_hops(value) -> None:
    with pytest.raises(ConfigError, match="cert_hops"):
        _parse_remote_config({"gateway": "gw", "transfer_host": "dtn",
                              "cert_file": CERT, "cert_hops": value})


def test_parse_remote_config_cert_file_wrong_type() -> None:
    with pytest.raises(ConfigError, match="cert_file"):
        _parse_remote_config({"gateway": "gw", "transfer_host": "dtn", "cert_file": 123})


@pytest.mark.parametrize("key, value", [("cert_file", CERT), ("cert_hops", "gateway")])
def test_cert_setting_misplaced_under_slurm_warns(key, value) -> None:
    with pytest.warns(ConfigWarning, match="target-level"):
        cfg = _parse_slurm_config(
            {"partition": "savio4_htc", "account": "co_carleton", key: value}
        )
    assert not hasattr(cfg, key)


# --------------------------------------------------------------------------
# establish(): the destination authenticates independently of the jump
# --------------------------------------------------------------------------

def _establish_capture_cmd(monkeypatch, control) -> list:
    """Run establish() with subprocess mocked; return the ssh command list."""
    captured: dict = {}

    class _Ok:
        returncode = 0
        stdout = ""
        stderr = ""

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        return _Ok()

    monkeypatch.setattr("sucoder.tunnel.subprocess.run", _fake_run)
    control.establish(logging.getLogger("t"))
    return captured["cmd"]


def test_establish_presents_cert_on_gateway(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(SshControl, "socket_path", property(lambda self: tmp_path / "gw.sock"))
    control = SshControl(gateway="gw", cert_file=CERT)  # no jump_host -> gateway hop
    cmd = _establish_capture_cmd(monkeypatch, control)
    assert f"IdentityFile={CERT}" in cmd
    assert f"CertificateFile={CERT}-cert.pub" in cmd
    assert "IdentitiesOnly=yes" in cmd


def test_establish_is_batch_mode_only_when_noninteractive(monkeypatch, tmp_path) -> None:
    """The session relay has nobody to type a PIN/OTP (issue 52)."""
    from sucoder import tunnel
    monkeypatch.setattr(SshControl, "socket_path", property(lambda self: tmp_path / "gw.sock"))
    control = SshControl(gateway="gw", cert_file=CERT)
    monkeypatch.setattr(tunnel, "_NONINTERACTIVE", False)
    assert "BatchMode=yes" not in _establish_capture_cmd(monkeypatch, control)
    monkeypatch.setattr(tunnel, "_NONINTERACTIVE", True)
    cmd = _establish_capture_cmd(monkeypatch, control)
    assert "BatchMode=yes" in cmd and cmd.index("BatchMode=yes") < cmd.index("-fN")


@pytest.mark.parametrize("noninteractive, expected", [(False, "no"), (True, "yes")])
def test_establish_batch_mode_precedence(monkeypatch, tmp_path, noninteractive, expected) -> None:
    """Relay mode must win over a direct target's explicit BatchMode=no."""
    import subprocess

    from sucoder import tunnel

    monkeypatch.setattr(SshControl, "socket_path", property(lambda self: tmp_path / "gw.sock"))
    monkeypatch.setattr(tunnel, "_NONINTERACTIVE", noninteractive)
    control = SshControl(gateway="review.invalid", extra_options=["-o", "BatchMode=no"])
    with monkeypatch.context() as capture:
        cmd = _establish_capture_cmd(capture, control)

    # -G resolves the actual option precedence without connecting to a host.
    result = subprocess.run(
        ["ssh", "-G", "-F", "/dev/null", *cmd[1:]],
        capture_output=True, text=True, check=True,
    )
    assert f"batchmode {expected}" in result.stdout.splitlines()


def test_establish_presents_cert_with_plain_jump(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(SshControl, "socket_path", property(lambda self: tmp_path / "ln.sock"))
    control = SshControl(gateway="ln001", jump_host="gw", cert_file=CERT)
    cmd = _establish_capture_cmd(monkeypatch, control)
    assert cmd[cmd.index("-J") + 1] == "gw"
    assert f"IdentityFile={CERT}" in cmd
    assert f"CertificateFile={CERT}-cert.pub" in cmd
    assert "IdentitiesOnly=yes" in cmd


@pytest.mark.parametrize("policy", [{}, {"cert_hops": "all"}, {"cert_hops": "gateway"}])
def test_jump_master_and_fallback_obey_target_policy(monkeypatch, tmp_path, policy) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    remote = _parse_remote_config({"gateway": "gw", "transfer_host": "dtn",
                                   "remote_user": "alice", "cert_file": CERT, **policy})
    kwargs = remote.ssh_control_kwargs()
    gw = SshControl(gateway="gw", **kwargs)
    monkeypatch.setattr(gw, "is_active", lambda: True)
    cert_opts = (f"IdentityFile={CERT}", f"CertificateFile={CERT}-cert.pub", "IdentitiesOnly=yes")
    for host in ("ln", "dtn"):
        hop = SshControl(gateway=host, jump_host="gw", jump_control=gw, **kwargs)
        cmd = _establish_capture_cmd(monkeypatch, hop)
        assert cmd[-2:] == ["-fN", f"alice@{host}"]
        for args in (cmd, hop.ssh_options(with_fallback=True)):
            proxy = next(arg for arg in args if arg.startswith("ProxyCommand="))
            via = shlex.split(proxy.removeprefix("ProxyCommand="))
            assert via[-3:] == ["-W", "%h:%p", "alice@gw"]
            assert "BatchMode=yes" in via
            for opt in cert_opts:
                assert via.count(opt) == 1
                assert args.count(opt) == (policy.get("cert_hops") != "gateway")


def test_establish_no_cert_when_unset(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(SshControl, "socket_path", property(lambda self: tmp_path / "gw.sock"))
    control = SshControl(gateway="gw")  # cert_file defaults to None
    cmd = _establish_capture_cmd(monkeypatch, control)
    assert not any(str(c).startswith("IdentityFile=") for c in cmd)


# --------------------------------------------------------------------------
# render_block(): preserve the gateway-only opt-out
# --------------------------------------------------------------------------

def test_render_block_emits_cert_on_gateway_only() -> None:
    block = sshconfig.render_block(
        "savio-node", "hpc.brc.berkeley.edu", "dtn.brc.berkeley.edu",
        login_node="ln003.brc", cert_file=CERT, cert_hops="gateway",
    )
    gw_stanza = block.split("Host savio-node-ln")[0]  # everything before the ln alias
    assert f"IdentityFile {CERT}" in gw_stanza
    assert f"CertificateFile {CERT}-cert.pub" in gw_stanza
    assert "IdentitiesOnly yes" in gw_stanza
    # Exactly once each => gateway only, never the proxied ln/dtn aliases.
    assert block.count("IdentityFile ") == 1
    assert block.count("CertificateFile ") == 1
    assert block.count("IdentitiesOnly yes") == 1


def test_render_block_no_cert_by_default() -> None:
    block = sshconfig.render_block("savio-node", "gw", "dtn", login_node="ln003.brc")
    assert "IdentityFile" not in block
    assert "CertificateFile" not in block
    assert "IdentitiesOnly" not in block


# --------------------------------------------------------------------------
# tunnel doctor helpers
# --------------------------------------------------------------------------

def test_parse_cert_time_formats() -> None:
    assert cli._parse_cert_time("2026-06-30T12:00:00") == datetime.datetime(2026, 6, 30, 12, 0, 0)
    assert cli._parse_cert_time("2026/06/30 12:00:00") == datetime.datetime(2026, 6, 30, 12, 0, 0)
    assert cli._parse_cert_time("not-a-time") is None


def test_cert_status_not_minted(tmp_path) -> None:
    glyph, msg = cli._cert_status(str(tmp_path / "missing" / "brc_cert"))
    assert glyph == "•"
    assert "not minted" in msg


def test_cert_status_expired(monkeypatch, tmp_path) -> None:
    (tmp_path / "brc_cert-cert.pub").write_text("dummy")

    class _R:
        stdout = "        Valid: from 2020-01-01T00:00:00 to 2020-01-01T12:00:00\n"

    monkeypatch.setattr("subprocess.run", lambda *a, **k: _R())
    glyph, msg = cli._cert_status(str(tmp_path / "brc_cert"))
    assert glyph == "⚠"
    assert "EXPIRED" in msg


def test_cert_status_valid(monkeypatch, tmp_path) -> None:
    (tmp_path / "brc_cert-cert.pub").write_text("dummy")

    class _R:
        stdout = "        Valid: from 2099-01-01T00:00:00 to 2099-01-01T12:00:00\n"

    monkeypatch.setattr("subprocess.run", lambda *a, **k: _R())
    glyph, msg = cli._cert_status(str(tmp_path / "brc_cert"))
    assert glyph == "✓"
    assert "2099-01-01T12:00:00" in msg
