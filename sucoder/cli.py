"""Typer-powered CLI entry point."""

from __future__ import annotations

import getpass
import hashlib
import json
import logging
import os
import re
import shlex
import pwd
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Dict, List, NamedTuple, NoReturn, Optional, Set, Tuple, cast

import click

try:
    from click.shell_completion import CompletionItem as ClickCompletionItem
except (ImportError, AttributeError):  # pragma: no cover - defensive
    ClickCompletionItem = None  # type: ignore[assignment]

import typer

from . import __version__
from .config import (
    AGENT_PROFILES,
    AgentLauncher,
    AgentType,
    HARNESS_CAPABILITIES,
    BranchPrefixes,
    Config,
    ConfigError,
    MirrorSettings,
    _detect_git_toplevel,
    _reject_token_collisions,
    build_default_config,
    load_config,
)
from .executor import CommandError, CommandExecutor
from .logging_utils import (
    progress, set_progress, setup_logger, summarize_command,
)
from .local_tier import wip_job_ref, work_path
from .snapshots_report import DEFAULT_RECOVERY_WINDOW_DAYS
from .slurm_timer import TIME_LEFT_TO_MINS_SH, build_timer_script, timer_identity
from .tool_preflight import format_report
from .mirror import (
    _detect_agent_type,
    _sanitize_session_token,
    MirrorError,
    MirrorManager,
    # Re-exported for backward-compatible imports (e.g. tests) and reuse;
    # the implementations live in mirror.py so the confined launch path can
    # build them without importing cli (which would be a circular import).
    _build_sbatch_command,
    confined_attach_command,
    confined_tmux_target,
)
from .startup_checks import StartupError, run_startup_checks
from . import tmux_env


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


from .observation_cli import ObservationGroup

app = typer.Typer(cls=ObservationGroup, help="sucoder – Unix-sandboxed agent collaboration toolkit for managing agent mirrors.")
list_app = typer.Typer(help="Discover configured resources and supported choices.")
app.add_typer(list_app, name="list")

from .dispatch_cli import app as dispatch_app
app.add_typer(dispatch_app, name="dispatch")

from .dream_cli import app as dream_app
app.add_typer(dream_app, name="dream")

_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


@contextmanager
def _spinner(message: str):
    """Show an animated spinner with *message* while the body executes.

    The spinner writes to stderr so it doesn't pollute captured stdout.
    When the body finishes the spinner line is replaced with a final
    status (done or error).

    DO NOT use this around code that may trigger an interactive SSH
    auth prompt: the 100 ms refresh overwrites the password/OTP prompt
    on the terminal, producing what looks like a silent hang.  Use
    :func:`_ensure_ssh_visible` for SSH ControlMaster setup instead.
    """
    is_tty = hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
    if not is_tty:
        typer.echo(message + " ...", err=True)
        yield
        return

    stop = threading.Event()
    error = [False]

    def _spin():
        i = 0
        while not stop.is_set():
            frame = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
            sys.stderr.write(f"\r{frame} {message} ...")
            sys.stderr.flush()
            i += 1
            stop.wait(0.1)

    t = threading.Thread(target=_spin, daemon=True)
    t.start()
    try:
        yield
    except BaseException:
        error[0] = True
        raise
    finally:
        stop.set()
        t.join()
        if error[0]:
            sys.stderr.write(f"\r✗ {message}\n")
        else:
            sys.stderr.write(f"\r✓ {message}\n")
        sys.stderr.flush()


def _ensure_ssh_visible(control, label: str, logger) -> None:
    """Bring a ControlMaster (and any jump-host parents) online with
    auth prompts visible to the user.

    Replaces ``with _spinner(...): control.ensure(logger)`` for SSH
    chain setup.  ``ensure()`` may recurse into ``jump_control.ensure``
    when a parent socket has expired, which triggers an interactive
    auth prompt (password / OTP) written to ``/dev/tty``.  Inside a
    spinner block, the 100 ms refresh thread overwrites that prompt
    and the user sees only the spinner — indistinguishable from a
    network hang.

    By echoing a plain ``"Connecting to X ..."`` line and letting
    ``ensure()`` run without animation, the prompt stays on screen.
    Raises :class:`TunnelError` unchanged so callers can decide
    whether to exit or fall back.
    """
    typer.echo(f"Connecting to {label} ...", err=True)
    control.ensure(logger)
    typer.echo(f"✓ Connected to {label}", err=True)


def _resolve_cert_username(
    username: Optional[str], config: Optional[Config]
) -> str:
    """Resolve the BRC username for an auto-mint, never raising.

    Precedence: an explicit *username* (the gateway control's SSH
    ``User``, i.e. a target's ``remote_user``) -> ``$BRC_USER`` -> the
    configured ``human_user`` -> the local OS user.  *config* may be
    ``None`` at call sites that cannot thread it -- typer >=0.21 no longer
    exposes the Click context via ``click.get_current_context`` during a
    command (verified: it raises ``RuntimeError``), so there is no global
    fallback -- in which case we drop to ``getpass.getuser()`` rather than
    crash.  The gateway hop is interactive-only, so the local user is a
    sane last resort.
    """
    if username:
        return username
    env_user = os.environ.get("BRC_USER")
    if env_user:
        return env_user
    if config is not None and getattr(config, "human_user", None):
        return config.human_user
    return getpass.getuser()


def _maybe_offer_cert_mint(
    control,
    logger,
    *,
    username: Optional[str] = None,
    config: Optional[Config] = None,
) -> None:
    """Offer to mint a fresh gateway cert before a cold connect, if it's stale.

    A missing/expired ``cert_file`` otherwise degrades to a per-connection
    PIN+OTP prompt from ssh; minting once buys a ~12h OTP-free window instead.
    Strictly opt-in and interactive -- it fires only on the *gateway* hop
    (inner hops can reuse the same certificate), when the mux is cold, at a
    real TTY, and when the cert actually reads stale -- so agents, cron, and
    warm reuse are untouched.  Any failure is non-fatal: we fall through to
    ssh's own prompt.  ``getattr`` guards keep it inert for the fake controls
    used in tests.  *config* is threaded from the calling command so the
    default mint username can be the configured ``human_user`` (see
    :func:`_resolve_cert_username`); it is optional and degrades gracefully
    when a call site cannot supply it.
    """
    from . import tunnel

    # A relay may inherit a terminal, but must never ask for credentials.
    if tunnel._NONINTERACTIVE:
        return
    cert_file = getattr(control, "cert_file", None)
    if getattr(control, "jump_host", None) is not None or not cert_file:
        return
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return
    try:
        if control.is_active():
            return
    except Exception:  # noqa: BLE001 -- a probe failure shouldn't block connect
        pass
    glyph, msg = _cert_status(str(cert_file))
    if glyph == "✓":  # valid -- nothing to do
        return
    if not typer.confirm(f"Gateway cert: {msg}. Mint a fresh one now?", default=True):
        return
    from . import cert as cert_mod

    username = _resolve_cert_username(username, config)
    pin = typer.prompt("BRC PIN", hide_input=True)
    otp = typer.prompt("BRC OTP")
    try:
        cert_mod.mint(
            cert_file, cert_mod.DEFAULT_CA_URL, username, pin, otp,
            cert_mod.DEFAULT_LIFETIME,
        )
    except cert_mod.CertError as exc:
        typer.echo(
            f"Cert minting failed ({exc}); continuing -- ssh will prompt.", err=True
        )
        return
    g2, m2 = _cert_status(str(cert_file))
    typer.echo(f"  {g2} {m2}")


def _connect_with_retry(
    control,
    label: str,
    logger,
    *,
    max_wait: int = 60,
    initial_delay: int = 3,
    sleep=time.sleep,
    config: Optional[Config] = None,
) -> None:
    """Bring up an SSH ControlMaster, retrying *transient* SSH failures.

    Some SSH closures clear on their own within seconds:

    * a just-allocated SLURM compute node refuses SSH while ``sshd`` /
      ``pam_slurm_adopt`` register the job, and
    * a busy HPC login node sheds connections during the protocol-banner
      exchange (``MaxStartups`` / fail2ban),

    both surfacing as ``kex_exchange_identification: Connection closed by
    remote host``.  Retry with capped exponential backoff for up to
    *max_wait* seconds -- but *only* for failures that look transient
    (see :func:`sucoder.tunnel.is_transient_ssh_error`).  A genuine auth
    or host error is re-raised immediately rather than making the user
    wait out the full backoff.  ``sleep`` is injectable for tests.
    """
    from .tunnel import TunnelError, is_transient_ssh_error

    # Before a cold gateway connect, offer to mint a fresh cert if the
    # configured one is stale -- so one OTP buys a 12h window instead of an
    # OTP per connection (no-op unless interactive + gateway hop + stale cert).
    _maybe_offer_cert_mint(
        control, logger, username=getattr(control, "user", None), config=config,
    )

    waited = 0
    delay = initial_delay
    attempt = 0
    while True:
        attempt += 1
        try:
            _ensure_ssh_visible(control, label, logger)
            return
        except TunnelError as exc:
            # Classify against both the message and the captured ssh
            # stderr: real establish() failures carry the reason on
            # ``exc.stderr``; the message is a generic wrapper.
            reason = f"{exc}\n{getattr(exc, 'stderr', '') or ''}"
            if not is_transient_ssh_error(reason) or waited >= max_wait:
                raise
            logger.info(
                "%s not reachable yet (attempt %d): transient SSH closure "
                "-- retrying in %ds",
                label, attempt, delay,
            )
            sleep(delay)
            waited += delay
            delay = min(delay * 2, 15)


def _ssh_debug_hint(debug_ssh: bool) -> str:
    """A suffix nudging toward ``--debug-ssh``, unless it is already on.

    Appended to user-facing SSH failure messages so a transient
    ``kex_exchange_identification`` closure (which prints no remote
    reason) has an obvious next diagnostic step.
    """
    if debug_ssh:
        return ""
    return "  (re-run with --debug-ssh for a full SSH trace)"


def _default_config_path() -> Path:
    return Path("~/.sucoder/config.yaml").expanduser()


def _load_config_path(config_path: Optional[Path]) -> Path:
    if config_path:
        return Path(config_path).expanduser()
    return _default_config_path()


def _get_config(ctx: typer.Context) -> Config:
    obj = ctx.obj or {}
    config = obj.get("config")
    if config is None:
        raise typer.Exit(code=2)
    return config


def _get_use_sudo_for_agent(ctx: Optional[click.Context], config: Optional[Config] = None) -> bool:
    obj = (ctx.obj if ctx and ctx.obj else {}) or {}
    use_sudo = obj.get("use_sudo_for_agent")
    if use_sudo is None:
        use_sudo = True

    # If we're already running as the agent user, skip sudo to avoid failures in restricted environments.
    if config and config.agent_user == pwd.getpwuid(os.getuid()).pw_name:
        return False

    return bool(use_sudo)


def _get_config_for_completion(ctx: typer.Context) -> Optional[Config]:
    """Best-effort resolution of configuration during shell completion."""
    obj = ctx.obj or {}
    config = obj.get("config")
    if isinstance(config, Config):
        return config

    config_param = ctx.params.get("config") if ctx.params else None
    try:
        config_path = _load_config_path(config_param)
    except Exception:
        return None

    try:
        return load_config(config_path)
    except ConfigError:
        pass

    try:
        return build_default_config()
    except ConfigError:
        return None


def _mirror_completion(
    ctx: typer.Context, param, incomplete: str
) -> List[Any]:
    config = _get_config_for_completion(ctx)
    if not config:
        return []
    items: List[Any] = []
    for name, settings in sorted(config.mirrors.items()):
        if incomplete and not name.startswith(incomplete):
            continue
        help_text = str(settings.canonical_repo)
        if ClickCompletionItem is not None:
            items.append(ClickCompletionItem(name, help=help_text))
        else:
            items.append(name)
    return items


def _reconcile_login_node(remote, session, target_name, logger, *, persist: bool = True) -> bool:
    """Adopt the warm tunnel session's login node into a SLURM mirror session.

    sucoder keeps two independent login-node pins: the *mirror* session
    (dialed by collaborate/attach/release/renew) and the *tunnel* session
    (kept warm by ``tunnel up``, and what the ssh_config ``-ln`` block points
    at).  They are set by separate round-robin ``ssh <gateway> hostname``
    calls and can drift, leaving a mirror command dialing a stale, wedged
    node while a live tunnel to a different node sits warm and neglected.

    For a SLURM-backed session the login node is only a routing hop -- the
    allocation lives on ``compute_node`` + job id, so any healthy login node
    works -- so prefer the node the tunnel infra keeps warm.  No-op for a
    non-SLURM session, where the agent tmux lives ON the login node and the
    pin is not a swappable hop.  Returns True if the pin changed.
    ``persist=False`` lets attach use the warm route without changing the
    saved session before it has verified the allocation.
    """
    if remote.slurm is None or not target_name:
        return False
    from .session import RemoteSession
    warm = RemoteSession.load(_tunnel_session_name(target_name)).login_node
    if not warm or warm == session.login_node:
        return False
    old = session.login_node
    session.login_node = warm
    if persist:
        session.save()
    logger.info(
        "Using warm tunnel login node %s (mirror session had %s) for %s.",
        warm, old or "no pin", session.mirror_name,
    )
    return True


def _login_node_via_gateway(gw_control, gateway, *, debug_ssh: bool = False) -> str:
    """Ask the warm gateway ControlMaster which login node it landed on.

    The gateway mux is, by construction, connected to a *reachable* login
    node (it authenticated), so ``hostname`` over it names a node we can
    actually reach right now -- unlike a possibly-stale saved pin.  Returns
    the empty string if the probe fails.
    """
    cmd = ["ssh", *gw_control.ssh_options(), "-o", "BatchMode=yes", gateway, "hostname"]
    if debug_ssh:
        cmd.insert(1, "-v")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _direct_control(remote, session, logger, *, debug_ssh=False, config=None):
    """Connect to the configured SSH destination without discovering cluster hops."""
    from .tunnel import SshControl

    control = SshControl(gateway=remote.host, **remote.ssh_control_kwargs(), debug=debug_ssh)
    _connect_with_retry(control, remote.host, logger, config=config)
    session.login_node = remote.host
    session.compute_node = None
    session.slurm_job_id = None
    session.remote_mirror_root = str(remote.mirror_root)
    session.save()
    return control


def _build_executor(
    config: Config,
    logger,
    dry_run: bool,
    *,
    use_sudo_for_agent: bool = True,
    mirror_settings: Optional[MirrorSettings] = None,
    debug_ssh: bool = False,
    local_disk_override: Optional[bool] = None,
    local_disk_root_override: Optional[str] = None,
    cli_ctx: Optional[click.Context] = None,
) -> CommandExecutor:
    if dry_run:
        # Constructing a remote executor connects, saves session state, and can
        # allocate a node. Planning must return before any of those effects.
        return CommandExecutor(
            human_user=config.human_user, agent_user=config.agent_user,
            agent_group=config.agent_group, logger=logger, dry_run=True,
            use_sudo_for_agent=use_sudo_for_agent,
        )
    # Callers that hand over only the click context (e.g. `list models`)
    # still get the --local-disk / --local-disk-root overrides.
    if local_disk_override is None:
        local_disk_override = _get_local_disk_override(cli_ctx)
    if local_disk_root_override is None:
        local_disk_root_override = _get_local_disk_root_override(cli_ctx)
    if mirror_settings and mirror_settings.remote:
        from .executor import RemoteExecutor
        from .session import RemoteSession
        from .tunnel import SshControl, TunnelError

        # From here on every command costs a round trip of several seconds,
        # and a launch makes a dozen of them with nothing on screen in
        # between.  Announce each one (stderr, so nothing that reads our
        # stdout is disturbed).
        set_progress(True)
        remote = mirror_settings.remote

        # Resolve the target name for session scoping.  Prefer the
        # explicit ``cli_ctx``; fall back to ``click.get_current_context``
        # as a best-effort -- typer >=0.21 (with typer 0.26 in particular)
        # no longer pushes its Context onto Click's global stack, so the
        # fallback raises RuntimeError in normal CLI invocations and we
        # end up with ``_target_name = None``.  Callers in subcommands
        # have the typer.Context in hand and MUST pass it as ``cli_ctx``.
        if cli_ctx is None:
            try:
                cli_ctx = click.get_current_context()
            except RuntimeError:
                cli_ctx = None
        _target_name = ((cli_ctx.obj or {}).get("target_name") if cli_ctx else None)
        session = RemoteSession.load(mirror_settings.name, target_name=_target_name)

        if remote.host:
            try:
                control = _direct_control(remote, session, logger, debug_ssh=debug_ssh, config=config)
            except TunnelError as exc:
                typer.echo(str(exc) + _ssh_debug_hint(debug_ssh), err=True)
                raise typer.Exit(code=1) from exc
            ssh_options = remote.direct_ssh_option_map()
            x11_on, x11_explicit = _resolve_x11(remote, _get_x11_override(cli_ctx), logger)
            return RemoteExecutor(
                human_user=config.human_user, agent_user=config.human_user,
                agent_group=config.human_user, logger=logger, dry_run=dry_run,
                use_sudo_for_agent=False, gateway="", login_node=remote.host,
                remote_mirror_root=str(remote.mirror_root),
                local_mirror_root=str(config.mirror_root), ssh_options=ssh_options,
                control_socket_path=str(control.socket_path), debug_ssh=debug_ssh,
                forward_x11=x11_on, forward_x11_explicit=x11_explicit,
            )

        # 0. Reconcile the mirror pin with the warm tunnel node so we ride a
        #    live login node instead of a stale one that drifted apart from
        #    the tunnel infra (no-op for non-SLURM targets).
        _reconcile_login_node(remote, session, _target_name, logger)

        # 1. Establish ControlMaster to the gateway (authenticates
        #    once; may prompt for pin + OTP).
        gw_control = SshControl(
            gateway=remote.gateway,
            **remote.ssh_control_kwargs(),
            debug=debug_ssh,
        )
        try:
            # Retry transient banner-phase closures (a busy login/gateway
            # can shed connections under MaxStartups); a real auth failure
            # still surfaces immediately.
            _connect_with_retry(gw_control, remote.gateway, logger, config=config)
        except TunnelError as exc:
            typer.echo(str(exc) + _ssh_debug_hint(debug_ssh), err=True)
            raise typer.Exit(code=1) from exc

        # An explicit --login-node overrides the record's pin, which is
        # otherwise written once (round-robin `ssh <gateway> hostname`) and
        # reused forever.  That is the only way to steer off a login node
        # whose Lustre client has gone bad while the node itself is up.
        override = _get_login_node_override(cli_ctx)
        if override and override != session.login_node:
            previous = session.login_node
            session.login_node = override
            session.save()
            if remote.slurm is None and previous:
                # For a SLURM target the login node is only a routing hop --
                # the work lives on compute_node + job id -- so repointing is
                # free.  Without a scheduler the agent's tmux lives ON the
                # login node, so the session on the old node is abandoned by
                # this change: `attach` will look at the new one and not find
                # it.  Say so rather than silently orphaning it.
                logger.warning(
                    "Login node for %s repointed %s -> %s.  This target has "
                    "no scheduler, so any tmux session on %s stays there and "
                    "`attach` will no longer reach it; `sucoder sessions` "
                    "still lists it.",
                    mirror_settings.name, previous, override, previous,
                )
            else:
                logger.info(
                    "Login node for %s pinned to %s (was %s).",
                    mirror_settings.name, override, previous or "unpinned",
                )

        # 2. Pin a login node through the authenticated connection.
        if not session.login_node:
            import subprocess as _sp
            pin_cmd = ["ssh"]
            if debug_ssh:
                pin_cmd.append("-vvv")
            pin_cmd.extend([*gw_control.ssh_options(), remote.gateway, "hostname"])
            with _spinner("Resolving login node"):
                try:
                    result = _sp.run(
                        pin_cmd,
                        capture_output=True, text=True, check=True,
                    )
                    if debug_ssh and result.stderr:
                        logger.debug("SSH debug (pin login node):\n%s", result.stderr.rstrip())
                    session.login_node = result.stdout.strip()
                    session.save()
                    logger.info("Pinned login node: %s", session.login_node)
                except _sp.CalledProcessError as exc:
                    if debug_ssh and exc.stderr:
                        logger.error("SSH debug (pin login node FAILED):\n%s", exc.stderr.rstrip())
                    typer.echo(
                        f"Failed to reach remote gateway {remote.gateway}: "
                        f"{exc.stderr.strip()}",
                        err=True,
                    )
                    raise typer.Exit(code=1) from exc

        # 3. Establish ControlMaster to the login node (goes through
        #    the gateway ControlMaster — no re-auth needed if gw is
        #    still fresh; if it's not, ensure() will recurse into
        #    jump_control.ensure() and prompt for the gateway password
        #    again.  That prompt must be visible (no spinner overlay),
        #    so we use _ensure_ssh_visible instead of _spinner.
        ln_control = SshControl(
            gateway=session.login_node,
            **remote.ssh_control_kwargs(),
            jump_host=remote.gateway,
            jump_control=gw_control,
            debug=debug_ssh,
        )
        try:
            # Retry transient closures: a hammered login node frequently
            # drops us during the banner exchange
            # (``kex_exchange_identification``).  This is the failure that
            # used to abort the whole launch on the first attempt.
            _connect_with_retry(ln_control, session.login_node, logger)
        except TunnelError as exc:
            # The pinned login node is wedged (not merely transient -- retries
            # are exhausted).  The warm gateway mux is on a *healthy* login
            # node (it authenticated above), so re-pin to whatever it landed
            # on and retry once, rather than dying on a dead pin.  Guarded to
            # SLURM targets, where the login node is just a routing hop.
            fresh = (
                _login_node_via_gateway(gw_control, remote.gateway, debug_ssh=debug_ssh)
                if remote.slurm is not None else ""
            )
            if not fresh or fresh == session.login_node:
                typer.echo(str(exc) + _ssh_debug_hint(debug_ssh), err=True)
                raise typer.Exit(code=1) from exc
            logger.info(
                "Login node %s unreachable; re-pinning to %s (off the warm "
                "gateway mux) and retrying.", session.login_node, fresh,
            )
            session.login_node = fresh
            session.save()
            ln_control = SshControl(
                gateway=session.login_node,
                **remote.ssh_control_kwargs(),
                jump_host=remote.gateway,
                jump_control=gw_control,
                debug=debug_ssh,
            )
            try:
                _connect_with_retry(ln_control, session.login_node, logger)
            except TunnelError as exc2:
                typer.echo(str(exc2) + _ssh_debug_hint(debug_ssh), err=True)
                raise typer.Exit(code=1) from exc2

        # The data-transfer node (``transfer_host``) is deliberately not
        # part of a launch.  It is for bulk data movement; the mirror's
        # scaffolding is small, latency-bound git and filesystem work on
        # the shared mirror.  Routing that through the DTN added a fourth
        # host whose view of the shared filesystem could wedge on its own
        # (2026-10-22: `git reset --hard` hung there, and the retry on the
        # login node then tripped over its .git/index.lock).  The DTN stays
        # reachable through `sucoder warm` and the `<target>-dtn` alias.

        # 4. If SLURM is configured, allocate a compute node and
        #    establish a ControlMaster through the login node to it.
        #    The login node becomes a pure TCP proxy — no shell, no load.
        #
        #    Exception: a ``confined`` target fuses allocate+launch into a
        #    single ``sbatch`` submitted later (its batch body runs in the
        #    job cgroup).  No compute node exists at build time, so we skip
        #    salloc and return a *login-node* executor; the confined
        #    collaborate flow submits the job and resolves the node itself.
        # Diagnostics must not enter _ensure_slurm_node: that path can
        # allocate when an old job ended. Use the login node + srun route.
        observe_only = bool((cli_ctx.obj or {}).get("codex_observe_only")) if cli_ctx else False
        confined = remote.slurm is not None and (remote.slurm.confined or observe_only)
        target_node = session.login_node
        target_control = ln_control
        # Remembered before the allocation step below may replace them.
        saved_root = session.remote_mirror_root
        saved_node = session.compute_node

        # --time overrides slurm.time for any job this run submits: a launch
        # that must fit before a maintenance reservation, when the usual
        # request cannot.  Applied to the target's SlurmConfig, which is
        # what both request builders read (the salloc argv below and
        # mirror._build_sbatch_command); the config file is untouched.
        time_override = _get_time_limit_override(cli_ctx)
        if (
            time_override and remote.slurm is not None
            and time_override != remote.slurm.time
        ):
            logger.info(
                "--time %s overrides slurm.time (%s) for any job this run "
                "submits.", time_override, remote.slurm.time,
            )
            remote.slurm.time = time_override

        # Resolve local-disk tiering (docs/local-disk-tiering.org): CLI flags
        # override config.  When on, the agent works in a clone under
        # <root>/job<ID> on the node, published to the shared mirror by a
        # post-commit hook; the mirror root itself never moves.  Resolved
        # before the allocation so the deadline timer knows what to snapshot.
        use_local_disk = False
        local_disk_root = ""
        cfg_local_disk = remote.slurm.local_disk if remote.slurm else None
        if remote.slurm is not None:
            # Root precedence: --local-disk-root > slurm.local_disk > /local.
            # A root on the command line implies --local-disk; the CLI
            # rejects it together with --no-local-disk.
            default_root = local_disk_root_override or cfg_local_disk or "/local"
            if local_disk_override is True or (
                local_disk_override is None and local_disk_root_override
            ):
                use_local_disk = True
                local_disk_root = default_root
            elif local_disk_override is False:
                use_local_disk = False
            elif cfg_local_disk:
                use_local_disk = True
                local_disk_root = default_root
            if use_local_disk:
                logger.info(
                    "Local-disk tiering: working clone under %s/job<id>, "
                    "shared mirror stays at %s",
                    local_disk_root, remote.mirror_root,
                )

        if remote.slurm is not None and not confined:
            target_node, target_control = _ensure_slurm_node(
                remote, session, ln_control, gw_control, logger,
                debug_ssh=debug_ssh,
                local_disk_root=local_disk_root if use_local_disk else None,
            )

        # The mirror root is always the shared filesystem: it is the
        # laptop's push/pull target and the staging area for the prelude
        # and batch script, and under tiering the durable repo the
        # node-local clone publishes to.  Older sessions may have saved a
        # node-local root (the retired all-on-/local layout); warn once,
        # because commits made there were never published anywhere else.
        remote_mirror_root = str(remote.mirror_root)
        if saved_root and saved_root != remote_mirror_root:
            logger.warning(
                "Session %s previously used mirror root %s on node %s (the "
                "retired all-on-local-disk layout).  Commits made there were "
                "not published to %s; push them from that node before "
                "trusting `sucoder pull`.  Using the shared mirror root from "
                "now on.",
                session.mirror_name, saved_root,
                saved_node or "<unknown>", remote_mirror_root,
            )

        # The executor uses the target node ControlMaster directly —
        # no -J needed since the socket routes through the gateway.
        # For compute-node targets, also pass the login node info so
        # that _build_ssh_command can include a ProxyCommand fallback
        # through the login node if the compute-node socket is stale.
        executor_kwargs: Dict[str, Any] = dict(
            human_user=config.human_user,
            agent_user=config.human_user,  # Same user on remote
            agent_group=config.human_user,
            logger=logger,
            dry_run=dry_run,
            use_sudo_for_agent=False,
            gateway=remote.gateway,
            login_node=target_node,
            remote_mirror_root=remote_mirror_root,
            local_mirror_root=str(config.mirror_root),
            ssh_options=remote.ssh_options,
            control_socket_path=str(target_control.socket_path),
            is_compute_node=(remote.slurm is not None and not confined),
            slurm_job_id=session.slurm_job_id,
            debug_ssh=debug_ssh,
        )
        x11_on, x11_explicit = _resolve_x11(
            remote, _get_x11_override(cli_ctx), logger,
        )
        executor_kwargs["forward_x11"] = x11_on
        executor_kwargs["forward_x11_explicit"] = x11_explicit
        if use_local_disk:
            executor_kwargs["local_disk_root"] = local_disk_root
        # ``collaborate --node`` on a confined target: the sbatch that
        # _launch_confined submits carries --nodelist for it.  Only a
        # confined launch submits through this executor, so the pin is
        # dropped everywhere else rather than carried as a stray field.
        confined_node = (cli_ctx.obj or {}).get("confined_node") if cli_ctx else None
        if confined and confined_node:
            executor_kwargs["confined_nodelist"] = confined_node
        # Route filesystem scaffolding through the login node: the shared
        # mirror is reachable from there whichever node the agent works on,
        # and it spares a compute-node target the three-hop chain.
        executor_kwargs["scaffolding_node"] = str(ln_control.gateway)
        executor_kwargs["scaffolding_socket_path"] = str(ln_control.socket_path)
        # For compute-node targets, the proxy fields are still needed
        # for the SSH ProxyCommand fallback to the login node.  A confined
        # target's executor already targets the login node, so there is no
        # compute-node socket to fall back from.
        if remote.slurm is not None and not confined:
            executor_kwargs["proxy_node"] = session.login_node
            executor_kwargs["proxy_socket_path"] = str(ln_control.socket_path)

        # Persist the mirror root so that later commands (e.g. `sucoder
        # pull`) know where the mirror lives.
        session.remote_mirror_root = remote_mirror_root
        session.save()

        return RemoteExecutor(**executor_kwargs)

    return CommandExecutor(
        human_user=config.human_user,
        agent_user=config.agent_user,
        agent_group=config.agent_group,
        logger=logger,
        dry_run=dry_run,
        use_sudo_for_agent=use_sudo_for_agent,
    )


class _SlurmProbeError(RuntimeError):
    """The scheduler could not establish whether an allocation exists."""


def _probe_slurm_job(
    control, host, job_id: int, *, output_format: str = "%T", debug: bool = False,
) -> Optional[str]:
    """Return scheduler output, None for confirmed absence, or raise.

    Match MirrorManager._confined_job_state: only a successful empty
    response or an explicit invalid-job-id error establishes absence.
    Transport failures (including timeouts) must preserve the allocation.
    """
    if not host:
        raise _SlurmProbeError("No login node is recorded for the scheduler probe.")
    try:
        result = _run_remote_capture(
            control, host,
            f"squeue --job {int(job_id)} --noheader -o {shlex.quote(output_format)}",
            debug=debug, timeout=20,
        )
    except OSError as exc:
        raise _SlurmProbeError(str(exc)) from exc
    if result.returncode == 0:
        return (result.stdout or "").strip() or None
    stderr = (result.stderr or "").strip()
    # SSH's own failures are never authoritative scheduler answers.
    if result.returncode not in _SSH_TRANSPORT_RC and "invalid job id" in stderr.lower():
        return None
    raise _SlurmProbeError(f"scheduler probe exit {result.returncode}: {stderr or 'no error output'}")


def _slurm_probe_failed(job_id, error, target_name) -> NoReturn:
    """Report an unknown allocation without inviting replacement or release."""
    command = f"sucoder -T {shlex.quote(target_name)}" if target_name else "sucoder"
    typer.echo(
        f"Could not verify SLURM job {job_id}; allocation state is unknown/unreachable.\n"
        f"{error}\nSession record unchanged. Check `{command} tunnel status`; "
        f"run `{command} tunnel up` to restore the connection, then retry.",
        err=True,
    )
    raise typer.Exit(code=1)


def _resolve_recorded_node(
    job_id, ln_control, login_node, logger,
    *, attempts: int = 5, delay: int = 3, sleep=time.sleep,
):
    """Resolve the node of an already-recorded SLURM *job_id*.

    Returns ``(state, node)``:

    * ``("RUNNING", "n0123.savio3")`` -- the job holds a node; adopt it.
    * ``(state, None)`` -- the job is alive but not yet placed
      (PENDING/CONFIGURING).  Caller must NOT
      reallocate: the id is live and reallocating leaks it.
    * ``(None, None)`` -- the job has LEFT the queue (terminal/invalid id).
      Safe to clear the id and allocate fresh.

    This is the read-side counterpart to the persist-before-query write in
    :func:`_ensure_slurm_node`: ``salloc`` bills from the moment it grants,
    so the job id is written to the session *before* the node is queried.
    An interrupt or a squeue failure in that window leaves ``slurm_job_id``
    set with ``compute_node`` still None -- a state the allocation state
    machine could not previously act on (it fell through reuse, adopt and
    salloc alike, straight into ``SshControl(gateway=None)``).

    Distinguishing "not placed yet" from "gone" is the whole job here, and
    both mistakes are expensive: calling a live job dead leaks a 24h
    allocation, calling a dead job live wedges the session forever.  So an
    empty ``%N`` with a state word means *wait*, never *gone* -- and the
    state word is never itself persisted as a node name.  (Same three-way
    contract as ``MirrorManager._poll_confined_node``, which does this over
    the executor for confined sbatch jobs; here we only have an ssh hop.)
    """
    # An unknown response raises before any caller can clear the job id.
    last_state = None
    for attempt in range(1, max(1, attempts) + 1):
        output = _probe_slurm_job(
            ln_control, login_node, job_id, output_format="%T %N",
        )
        parts = (output or "").split()
        if not parts:
            # Empty output from a successful squeue == the job left the
            # queue.  Terminal, and the only signal we accept as "gone".
            return None, None
        last_state = parts[0]
        if len(parts) >= 2 and parts[1]:
            return last_state, parts[1]
        # State word but no node: PENDING / CONFIGURING.  Brief wait --
        # salloc has already granted, so placement lands in seconds.
        if attempt < attempts:
            logger.debug(
                "job %s is %s with no node yet; re-querying in %ds",
                job_id, last_state, delay,
            )
            sleep(delay)
    return last_state, None


def _adopt_existing_allocation(node, ln_control, login_node, logger):
    """Find a live SLURM job the current user already holds on *node*.

    Returns ``(job_id, node_name)`` for the first RUNNING job the user
    owns on *node*, or ``None`` when there is none (or the probe fails).

    This lets a second ``collaborate <mirror> --node <held-node>`` attach
    to a node the user already reserved.  A whole-node allocation is
    exclusive, so a fresh ``salloc --nodelist`` on it would just time out
    and fall back to a different node.  Adopting the existing job id means
    we SSH straight into the node we already own and share it.
    """
    import subprocess as _sp

    if not login_node:
        return None
    probe = (
        f"squeue --me --nodelist={shlex.quote(node)} "
        "--states=RUNNING --noheader -o '%i %N'"
    )
    cmd = [
        "ssh", *ln_control.ssh_options(with_fallback=True), login_node, probe,
    ]
    result = _sp.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        logger.debug(
            "adopt probe for %s failed (%s); will allocate instead",
            node, result.stderr.strip(),
        )
        return None
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        token = parts[0]
        # salloc --no-shell jobs have plain-integer ids; skip array
        # elements like "12345_1" which aren't a whole-node reservation
        # we'd want to share this way.
        if token.isdigit():
            return int(token), parts[1]
    return None


# ``_build_sbatch_command`` moved to mirror.py (and is re-exported via the
# ``from .mirror import ...`` block at the top of this module) so the confined
# launch path in mirror.py can build the sbatch argv without importing cli.


def _ensure_slurm_node(
    remote,
    session,
    ln_control,
    gw_control,
    logger,
    *,
    debug_ssh: bool = False,
    local_disk_root: Optional[str] = None,
):
    """Allocate a SLURM compute node and establish SSH through the login node.

    Re-uses an existing allocation if the session already has a live
    SLURM job.  Returns ``(compute_node, SshControl)`` for the compute
    node.
    """
    import subprocess as _sp
    from .tunnel import SshControl, TunnelError

    slurm = remote.slurm

    # A job id recorded WITHOUT a node is the persist-before-query window
    # below (salloc grants -> id saved -> squeue resolves the node): an
    # interrupt or a failed node-query between those two saves leaves
    # exactly this state on disk, on purpose, so the allocation stays
    # recoverable instead of leaking.  Nothing ever taught the read side to
    # act on it, so all three gates below skipped it (reuse wants a node;
    # adopt and salloc both want NO job id) and the fall-through handed
    # ``SshControl(gateway=None)`` a None host -- a TypeError from inside
    # Popen, on every subsequent run.  Sticky, because nothing cleared it.
    #
    # Resolve it before the gates: adopt the node if the job still holds
    # one, clear the id only when squeue positively says the job is gone,
    # and refuse to do either while its fate is unknown -- reallocating on
    # a live id leaks a 24h job that `release` can no longer find.
    if session.slurm_job_id and not session.compute_node:
        try:
            state, node = _resolve_recorded_node(
                session.slurm_job_id, ln_control, session.login_node, logger,
            )
        except _SlurmProbeError as exc:
            _slurm_probe_failed(session.slurm_job_id, exc, session.target_name)
        if node:
            session.compute_node = node
            session.save()
            typer.echo(
                f"Recovered compute node {node} for recorded SLURM job "
                f"{session.slurm_job_id}."
            )
            logger.info(
                "Recovered node %s for job %s (session had no node)",
                node, session.slurm_job_id,
            )
        elif state is None:
            logger.info(
                "Recorded SLURM job %s has left the queue; allocating fresh",
                session.slurm_job_id,
            )
            session.slurm_job_id = None
            session.save()
        else:
            # Alive but unplaced (PENDING/CONFIGURING) or unreachable.
            # Bail rather than guess; the id stays on disk, so the operator
            # can retry or `release` it.
            typer.echo(
                f"SLURM job {session.slurm_job_id} is recorded for this "
                f"mirror but holds no node yet (state: {state}).  It is "
                "still queued -- retry shortly, or run `sucoder release` to "
                "give it up.",
                err=True,
            )
            raise typer.Exit(code=1)

    # Check whether a previous allocation is still running.
    if session.slurm_job_id and session.compute_node:
        try:
            state = _probe_slurm_job(
                ln_control, session.login_node, session.slurm_job_id, debug=debug_ssh,
            )
        except _SlurmProbeError as exc:
            _slurm_probe_failed(session.slurm_job_id, exc, session.target_name)
        if state:
            logger.info(
                "Reusing SLURM job %d on %s (state: %s)",
                session.slurm_job_id, session.compute_node, state,
            )
        else:
            logger.info(
                "Previous SLURM job %d is %s; allocating a new node",
                session.slurm_job_id, state or "gone",
            )
            session.slurm_job_id = None
            # No node affinity for a dead job: with the shared mirror as the
            # durable repo there is nothing on the old node worth returning
            # for (the retired all-on-local-disk layout was the reason).
            session.compute_node = None

    # Resolve the preferred node: explicitly requested via --node
    # (collaborate stores it in session.compute_node with no job id).
    # Then, before reserving anything, see whether we already hold a live
    # allocation on that node and adopt it instead.
    if not session.slurm_job_id:
        preferred_node = session.compute_node
        if preferred_node:
            adopted = _adopt_existing_allocation(
                preferred_node, ln_control, session.login_node, logger,
            )
            if adopted is not None:
                job_id, node_name = adopted
                session.slurm_job_id = job_id
                session.compute_node = node_name
                session.save()
                typer.echo(
                    f"Adopting existing SLURM job {job_id} on {node_name} "
                    "(sharing the reserved node)."
                )
                logger.info(
                    "Adopted SLURM job %d on %s for mirror %s",
                    job_id, node_name, session.mirror_name,
                )

    # Allocate a new compute node if we still don't have one.
    if not session.slurm_job_id:
        # Name it the same way a confined launch does.  Nothing here reads
        # the name back yet -- this path reuses via the session record and
        # adopts by node -- but it is what makes an salloc job findable at
        # all: `sucoder sessions` filters on the `sucoder-` prefix, so an
        # unnamed allocation was invisible to it, and the name-keyed reuse
        # probe that closed issue 19 for confined launches has nothing to
        # match on without it.
        salloc_parts = [
            "salloc", "--no-shell",
            f"--job-name=sucoder-{_sanitize_session_token(session.mirror_name)}",
            f"--partition={slurm.partition}",
            f"--account={slurm.account}",
            f"--time={slurm.time}",
        ]
        if slurm.qos:
            salloc_parts.append(f"--qos={slurm.qos}")
        if slurm.cpus_per_task:
            salloc_parts.append(f"--cpus-per-task={slurm.cpus_per_task}")
        if slurm.mem:
            salloc_parts.append(f"--mem={slurm.mem}")
        if preferred_node:
            salloc_parts.extend([
                f"--nodelist={preferred_node}",
                "--immediate=30",
            ])
            logger.info(
                "Requesting node %s (30s timeout before fallback)",
                preferred_node,
            )

        salloc_cmd_str = " ".join(salloc_parts)
        ssh_cmd = [
            "ssh", *ln_control.ssh_options(with_fallback=True), session.login_node,
            salloc_cmd_str,
        ]
        logger.debug("salloc command: %s", ssh_cmd)

        with _spinner(f"Requesting SLURM allocation ({slurm.partition}, {slurm.time})"):
            try:
                result = _sp.run(ssh_cmd, capture_output=True, text=True, check=True)
            except _sp.CalledProcessError as exc:
                if preferred_node:
                    # Preferred node busy — retry without --nodelist.
                    typer.echo(
                        f"⚠  Node {preferred_node} unavailable; "
                        "allocating any node instead.",
                        err=True,
                    )
                    fallback_parts = [
                        p for p in salloc_parts
                        if not p.startswith("--nodelist=")
                        and not p.startswith("--immediate=")
                    ]
                    fallback_cmd = [
                        "ssh", *ln_control.ssh_options(with_fallback=True),
                        session.login_node,
                        " ".join(fallback_parts),
                    ]
                    try:
                        result = _sp.run(
                            fallback_cmd, capture_output=True, text=True, check=True,
                        )
                    except _sp.CalledProcessError as exc2:
                        typer.echo(
                            f"Failed to allocate SLURM node: {exc2.stderr.strip()}",
                            err=True,
                        )
                        raise typer.Exit(code=1) from exc2
                else:
                    typer.echo(
                        f"Failed to allocate SLURM node: {exc.stderr.strip()}",
                        err=True,
                    )
                    raise typer.Exit(code=1) from exc

        # Parse job ID from salloc output.  Typical output:
        #   "salloc: Granted job allocation 12345678"
        combined = result.stdout + result.stderr
        job_id = None
        for line in combined.splitlines():
            if "Granted job allocation" in line:
                for token in line.split():
                    if token.isdigit():
                        job_id = int(token)
                        break
            if job_id:
                break

        if not job_id:
            typer.echo(
                f"Could not parse SLURM job ID from salloc output:\n{combined}",
                err=True,
            )
            raise typer.Exit(code=1)

        # Persist the job id NOW, before the node-query below.  salloc has
        # already granted the allocation (it bills from this point), so if
        # anything downstream fails -- the squeue node-query, the SSH to
        # the compute node, agent launch -- the job id must be on disk so
        # `sucoder release` / `scancel` can reclaim it.  Recording it only
        # after the node-query (the historical behaviour) leaked the
        # allocation on any failure in between: a granted-but-unrecorded
        # 24h job that nothing could find.
        session.slurm_job_id = job_id
        session.save()
        logger.info("Recorded SLURM job %d (node pending)", job_id)

        # Query squeue for the node name.
        squeue_cmd = [
            "ssh", *ln_control.ssh_options(with_fallback=True), session.login_node,
            f"squeue --job {job_id} --noheader -o %N",
        ]
        try:
            result = _sp.run(squeue_cmd, capture_output=True, text=True, check=True)
        except _sp.CalledProcessError as exc:
            typer.echo(
                f"Failed to query node for job {job_id}: {exc.stderr.strip()}",
                err=True,
            )
            raise typer.Exit(code=1) from exc

        compute_node = result.stdout.strip()
        if not compute_node:
            typer.echo(f"squeue returned empty node name for job {job_id}.", err=True)
            raise typer.Exit(code=1)

        # job id already persisted above; now record the resolved node.
        session.compute_node = compute_node
        session.save()
        typer.echo(f"Allocated compute node {compute_node} (job {job_id})")
        logger.info("SLURM job %d allocated node %s", job_id, compute_node)

    # Establish ControlMaster to the compute node via the login node.
    # Compute nodes are ephemeral with rotating host keys; skip
    # strict checking to avoid interactive prompts that break the
    # ControlMaster handshake.
    cn_control = SshControl(
        gateway=session.compute_node,
        **remote.ssh_control_kwargs(),
        jump_host=session.login_node,
        jump_control=ln_control,
        extra_options=[
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
        ],
        debug=debug_ssh,
    )
    # No spinner here: ensure() may recurse through ln_control and
    # gw_control, either of which can trigger a re-auth prompt.  A
    # spinner would obscure the prompt and look like a hang.
    try:
        # Retry: a node can refuse SSH for a few seconds right after
        # allocation (sshd / pam_slurm_adopt still registering the job).
        _connect_with_retry(
            cn_control, f"compute node {session.compute_node}", logger,
        )
    except TunnelError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    # Start a deadline timer on the compute node so both the human
    # (via tmux status message) and the agent (via a sentinel file)
    # get warnings before the SLURM allocation expires.
    _start_slurm_timer(
        session, ln_control, cn_control, logger,
        local_disk_root=local_disk_root,
    )

    return session.compute_node, cn_control


# ``left_to_mins`` now lives in ``slurm_timer`` (shared by the confined
# and unconfined launch paths); re-exported here so existing imports and
# tests keep working.
_SLURM_TIME_LEFT_TO_MINS_SH = TIME_LEFT_TO_MINS_SH


def _start_slurm_timer(
    session,
    ln_control,
    cn_control,
    logger,
    *,
    local_disk_root: Optional[str] = None,
):
    """Launch a background timer on the compute node that warns before
    the SLURM allocation expires.

    Writes warnings to ``$HOME/.cache/sucoder/slurm-deadline.warn`` (for
    the agent to check) and flashes ``tmux display-message`` (for the
    human).  Warnings fire at 30, 15, and 5 minutes remaining.

    NOTE: previously these paths lived under ``/tmp/`` which is
    world-writable on shared compute nodes.  Per-session prompts that
    reference the old location (e.g. ``~/.sucoder/prompts/savio-node.org``)
    should be updated to the new path.

    If the sucoder tmux session disappears (crash, network loss, etc.),
    the timer records a warning and exits but deliberately does NOT
    ``scancel`` the job -- the user owns the SLURM lifecycle (see
    ``sucoder release``), and auto-cancelling on a transient agent
    hiccup would destroy any chance of reattaching.

    Time-left parsing is delegated to the ``left_to_mins`` bash helper
    (module constant ``_SLURM_TIME_LEFT_TO_MINS_SH``) so the
    ``D-HH:MM:SS`` day format is handled correctly and is unit-testable.
    """
    import shlex
    import subprocess as _sp

    job_id = session.slurm_job_id
    if not job_id:
        return

    tmux_session = f"sucoder-{session.mirror_name}"

    # The script is shared with the confined (sbatch) launch path; see
    # ``slurm_timer.build_timer_script``.  It writes its warnings under
    # ``$HOME/.cache/sucoder/`` (per-user, NFS-shared, not writable by
    # other local users) rather than world-writable /tmp, where a
    # predictable path is subject to symlink races on a shared node.
    # No snapshot directory: on this path the mirror root is not known
    # until after the node is up, and today's shared mirror has no
    # ``origin`` to snapshot to.
    token = _sanitize_session_token(session.mirror_name)
    # Under local-disk tiering the agent works in a clone whose path is
    # fully known here (job id assigned); the timer snapshots that clone.
    # It may not exist yet when the timer starts -- snapshot_wip skips a
    # missing directory.
    snapshot_dir = work_path(local_disk_root, token, job_id) if local_disk_root else None
    # The managed-state scope is decided later by the manager.  Deadline
    # warnings concern every managed run under this allocation's root.
    timer_script = build_timer_script(
        mirror_token=token,
        tmux_session=tmux_session,
        job_id=job_id,
        snapshot_dir=snapshot_dir,
        timer_scope=timer_identity(session.mirror_name, getattr(session, "target_name", None)),
        local_disk_root=local_disk_root,
        codex_state_all_scopes=bool(local_disk_root),
    )
    # Immutable script names: staging never truncates a running shell's file.
    digest = hashlib.sha256(timer_script.encode()).hexdigest()[:24]
    script_name = f"slurm-timer-{digest}.sh"

    # Write the script to the compute node via stdin, then run it.
    # The script lives in the user's runtime cache rather than /tmp for
    # the same symlink-race reasons; the path is computed remotely
    # (rather than passed in argv) so a stale local copy can't trip up
    # the SSH command-line.
    ssh_opts = cn_control.ssh_options(with_fallback=True)
    node = session.compute_node

    q_script = shlex.quote(script_name)

    def timer_run(*args, **kwargs):
        # Timer diagnostics must not abort an otherwise usable session.
        try:
            return _sp.run(*args, **kwargs)
        except (_sp.TimeoutExpired, OSError) as exc:
            return _sp.CompletedProcess(args[0], -1, "", str(exc))

    write_result = timer_run(
        ["ssh", *ssh_opts, node,
         'umask 077; mkdir -p "$HOME/.cache/sucoder" && '
         'tmp=$(mktemp "$HOME/.cache/sucoder/.timer.XXXXXX") && '
         'cat > "$tmp" && chmod 700 "$tmp" && '
         f'mv "$tmp" "$HOME/.cache/sucoder/"{q_script}'],
        input=timer_script, capture_output=True, text=True, check=False, timeout=30,
    )
    if write_result.returncode != 0:
        logger.warning("Failed to write SLURM timer on %s for job %s (exit %s): %s. "
                       "Deadline warnings and periodic snapshots are unavailable.",
                       node, job_id, write_result.returncode,
                       write_result.stderr.strip() or "no stderr")
        return

    # The script ensures one live watchdog using allocation-scoped locks.
    # No process name matching, signaling stale PIDs, or routine restarts.
    run_result = timer_run(
        ["ssh", *ssh_opts, node,
         f'bash "$HOME/.cache/sucoder/"{q_script} --ensure'],
        capture_output=True, text=True, check=False, timeout=30,
    )
    if run_result.returncode == 0 and run_result.stdout.strip().startswith(
        ("SUCODER_TIMER_STARTED ", "SUCODER_TIMER_REUSED ")
    ):
        logger.info("SLURM deadline timer ready on %s for job %d: %s",
                     node, job_id, run_result.stdout.strip())
    else:
        logger.warning("Failed to start SLURM timer on %s for job %s (exit %s): %s. "
                       "Deadline warnings and periodic snapshots are unavailable.",
                       node, job_id, run_result.returncode,
                       run_result.stderr.strip() or "no valid readiness response")


def _prompt_yes_no(message: str, *, default: bool = True) -> bool:
    """Confirm *message*, defaulting to yes.

    ``default`` exists for the destructive callers.  ``release`` cancels a
    SLURM allocation, so bare Enter must not do it; the opt-in convenience
    prompts (poetry install, MCP discovery) keep the yes default, which is
    why this is a per-call argument rather than a changed global.  Callers
    must not spell the ``[y/N]`` marker into *message* themselves --
    ``typer.confirm`` renders it from ``default``, and the two disagreed.
    """
    return typer.confirm(message, default=default)


def _get_active_target(ctx: Optional[click.Context]) -> Optional["RemoteConfig"]:
    """Return the resolved --target from the Typer context, if any."""
    obj = (ctx.obj if ctx and ctx.obj else {}) or {}
    return obj.get("target")


def _get_debug_ssh(ctx: Optional[click.Context]) -> bool:
    """Return whether --debug-ssh was set."""
    obj = (ctx.obj if ctx and ctx.obj else {}) or {}
    return bool(obj.get("debug_ssh", False))


def _get_local_disk_override(ctx: Optional[click.Context]) -> Optional[bool]:
    """Return the --local-disk CLI override, or None to use config default."""
    obj = (ctx.obj if ctx and ctx.obj else {}) or {}
    return obj.get("local_disk")


def _get_local_disk_root_override(ctx: Optional[click.Context]) -> Optional[str]:
    """Return the --local-disk-root CLI override, or None to use config/default."""
    obj = (ctx.obj if ctx and ctx.obj else {}) or {}
    return obj.get("local_disk_root")


def _get_login_node_override(ctx: Optional[click.Context]) -> Optional[str]:
    """Return the --login-node CLI override, or None to use the record's pin."""
    obj = (ctx.obj if ctx and ctx.obj else {}) or {}
    return obj.get("login_node")


# sbatch/salloc --time: minutes, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS.
_SLURM_TIME_RE = re.compile(r"^(?:\d+-)?\d+(?::\d{1,2}){0,2}$")

# collaborate --node: one Slurm hostname (n0035.savio4), no shell syntax.
_NODE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _get_time_limit_override(ctx: Optional[click.Context]) -> Optional[str]:
    """Return the --time CLI override, or None to request slurm.time."""
    obj = (ctx.obj if ctx and ctx.obj else {}) or {}
    return obj.get("time_limit")


def _get_x11_override(ctx: Optional[click.Context]) -> Optional[bool]:
    """Return the --x11 CLI override, or None to use the target's config."""
    obj = (ctx.obj if ctx and ctx.obj else {}) or {}
    return obj.get("x11")


def _resolve_x11(
    remote: "RemoteConfig", cli_override: Optional[bool], logger,
) -> Tuple[bool, bool]:
    """Decide whether interactive hops should request X11 forwarding.

    Returns ``(enabled, explicit)``.  CLI ``--x11/--no-x11`` wins over the
    target's ``x11:`` setting; with neither given, forwarding defaults to
    ON whenever the local session has a ``DISPLAY`` (and silently to off
    when it doesn't, so headless/cron runs stay quiet).

    ``explicit`` records whether the answer came from an operator choice
    (CLI flag or config key) rather than the default.  Callers use it two
    ways: an *explicit* request with no local ``DISPLAY`` earns a warning
    (ssh would silently not forward and the session would look broken
    rather than declined), and the speculative ``srun --x11`` relay on
    confined targets is added only for explicit requests, so the default
    cannot break ``attach`` on clusters without Slurm X11 support.
    """
    if cli_override is not None:
        enabled, explicit = cli_override, True
    elif remote.x11 is not None:
        enabled, explicit = remote.x11, True
    else:
        enabled, explicit = True, False
    if not enabled:
        return False, explicit
    if not os.environ.get("DISPLAY"):
        message = (
            "X11 forwarding requested but DISPLAY is not set locally; "
            "skipping ForwardX11 (no local X server to forward to)."
        )
        if explicit:
            logger.warning(message)
        else:
            logger.debug(message)
        return False, explicit
    return True, explicit


def _build_manager_for_mirror(
    config: Config, logger, dry_run: bool, mirror_name: str,
    *,
    cli_ctx: Optional[click.Context] = None,
) -> MirrorManager:
    """Build a MirrorManager with the correct executor for the given mirror.

    When ``--target`` was passed on the CLI, its :class:`RemoteConfig`
    is applied to the mirror settings (overriding any per-mirror
    ``remote`` block).  For local execution the standard
    :class:`CommandExecutor` is used.

    Callers in subcommands must pass ``cli_ctx`` (their typer.Context).
    The fallback to ``click.get_current_context`` exists only for
    library-style callers; in typer >=0.21 it raises RuntimeError
    during normal CLI invocations because typer no longer pushes its
    Context onto Click's global stack.
    """
    settings = config.mirrors.get(mirror_name)

    # Overlay the CLI target onto the mirror settings if provided.
    if cli_ctx is None:
        try:
            cli_ctx = click.get_current_context()
        except RuntimeError:
            cli_ctx = None
    target = _get_active_target(cli_ctx)
    if target is not None and settings is not None:
        # Apply target's remote config to a copy of the settings and
        # store it back so that context_for() also sees it.
        from dataclasses import replace
        settings = replace(settings, remote=target)
        config.mirrors[mirror_name] = settings  # type: ignore[index]

    return _build_manager(
        config, logger, dry_run, mirror_settings=settings, cli_ctx=cli_ctx,
    )


def _build_manager(
    config: Config, logger, dry_run: bool, *, mirror_settings: Optional[MirrorSettings] = None,
    cli_ctx: Optional[click.Context] = None,
) -> MirrorManager:
    if cli_ctx is None:
        try:
            cli_ctx = click.get_current_context()
        except RuntimeError:
            cli_ctx = None

    executor = _build_executor(
        config,
        logger,
        dry_run=dry_run,
        use_sudo_for_agent=_get_use_sudo_for_agent(cli_ctx, config),
        mirror_settings=mirror_settings,
        debug_ssh=_get_debug_ssh(cli_ctx),
        local_disk_override=_get_local_disk_override(cli_ctx),
        local_disk_root_override=_get_local_disk_root_override(cli_ctx),
        cli_ctx=cli_ctx,
    )
    # Derive target_name with the SAME expression _build_executor uses (the
    # bare obj lookup, NOT the gateway-split fallback), so the confined launch
    # persists its job id to the same session file attach/release/renew read.
    target_name = (cli_ctx.obj or {}).get("target_name") if cli_ctx else None
    return MirrorManager(
        config, executor, logger,
        prompt_handler=_prompt_yes_no, target_name=target_name,
    )


def _create_ephemeral_mirror(config: Config, git_toplevel: Path) -> str:
    """Build a :class:`MirrorSettings` from a git root, inject it into the
    in-memory config, and return its name.

    Mirrors :func:`build_default_config`'s derivation so that an
    unconfigured-but-cwd-resident repo can be operated on transparently.
    """
    mirror_name = git_toplevel.name
    # An ephemeral mirror is named from a *directory*, which is far less
    # constrained than a configured mirror name -- `~/work/K Agg` is an
    # ordinary thing to have -- and it is injected into config.mirrors
    # AFTER config load, so the load-time `_reject_token_collisions` has
    # already run and never sees it.  Re-run it here over the configured
    # names plus this one.  Without this, an ephemeral mirror silently
    # shares everything keyed on the sanitized token with whatever it
    # collides with: the tmux session and socket, the staged batch and
    # prepare scripts, and the deadline warn file.  The tmux collision
    # fails first and hardest -- attaching to another job's session.
    #
    # Both callers establish that `mirror_name` is not already a
    # configured mirror before reaching here, so this cannot report the
    # name as colliding with itself.
    _reject_token_collisions([*config.mirrors, mirror_name])
    prefixes = BranchPrefixes(human=config.human_user, agent=config.agent_user)
    launcher = config.agent_launcher or AgentLauncher()
    ephemeral = MirrorSettings(
        name=mirror_name,
        canonical_repo=git_toplevel,
        mirror_name=mirror_name,
        branch_prefixes=prefixes,
        agent_launcher=launcher,
        skills=list(config.skills),
    )
    # config.mirrors is typed as Mapping but is a plain dict at runtime.
    config.mirrors[mirror_name] = ephemeral  # type: ignore[index]
    return mirror_name


def _resolve_mirror_name(ctx: typer.Context, mirror: Optional[str]) -> str:
    """Return the mirror name, creating an ephemeral entry when needed.

    When *mirror* is given explicitly but is not configured, and we're
    inside a git repo whose root name matches it, synthesise an ephemeral
    mirror just like the no-arg path does.  Without this, ``attach Foo`` /
    ``release Foo`` rejected the very mirror that a no-arg ``collaborate``
    had auto-created from the same directory ("Mirror is not configured
    for remote execution").

    When *mirror* is ``None``:

    1. If the config contains exactly one mirror, use it.
    2. Match the cwd's git root against each mirror's ``canonical_repo``.
    3. Otherwise create an ephemeral :class:`MirrorSettings` from the git
       root and inject it into the in-memory config.
    4. If we're not inside a git repo at all, raise "Multiple mirrors
       configured".
    """
    config = _get_config(ctx)

    if mirror is not None:
        if mirror in config.mirrors:
            return mirror
        # Explicit name that isn't configured: accept it only if it names
        # the git repo we're standing in (don't fabricate a mismatched
        # canonical_repo for an arbitrary name — let downstream report
        # "not configured" in that case).
        try:
            git_toplevel = _detect_git_toplevel()
        except ConfigError:
            return mirror
        if git_toplevel.name == mirror:
            return _create_ephemeral_mirror(config, git_toplevel)
        return mirror

    names = list(config.mirrors.keys())
    if len(names) == 1:
        return names[0]

    # Step 1 & 2: try git-based detection
    try:
        git_toplevel = _detect_git_toplevel()
    except ConfigError:
        # Not inside a git repo – fall through to the error.
        raise typer.BadParameter(
            f"Multiple mirrors configured; specify one of: {', '.join(sorted(names))}",
            param_hint="MIRROR",
        )

    # Step 1: match cwd's repo root against configured mirrors.
    resolved_toplevel = git_toplevel.resolve()
    for name, settings in config.mirrors.items():
        if settings.canonical_repo.resolve() == resolved_toplevel:
            return name

    # Step 2: create an ephemeral mirror for an unconfigured repo.
    if git_toplevel.name not in config.mirrors:
        return _create_ephemeral_mirror(config, git_toplevel)

    # Name collision with an existing mirror – require explicit selection.
    raise typer.BadParameter(
        f"Multiple mirrors configured; specify one of: {', '.join(sorted(names))}",
        param_hint="MIRROR",
    )


def _agent_shorthand(name: str) -> List[str]:
    """Turn a legacy agent/harness name into a command list."""
    if name == "goose":
        return ["goose", "run", "--interactive"]
    return [name]


def _parse_agent_command(command: Optional[str]) -> Optional[List[str]]:
    if command is None:
        return None
    parts = shlex.split(command)
    return parts or None


def _resolve_harness_command(
    *,
    harness: Optional[str],
    agent: Optional[str],
    agent_command: Optional[str],
) -> Optional[List[str]]:
    """Resolve the CLI harness selectors while preserving ``--agent``.

    ``--agent`` historically selected the executable harness.  It remains a
    compatibility alias, but callers must not supply both names for the same
    concept.  The full command escape hatch retains highest precedence.
    """
    if harness and agent:
        raise typer.BadParameter(
            "Use either --harness or the legacy --agent option, not both.",
            param_hint="--harness",
        )
    selected = harness if harness is not None else agent
    return _parse_agent_command(agent_command) or (
        _agent_shorthand(selected) if selected is not None else None
    )


def _parse_optional_bool(value: Optional[str], *, option_name: str) -> Optional[bool]:
    """Parse a tri-state CLI string (``true``/``false``/unset) into ``Optional[bool]``.

    Used for options like ``--inline-prompt true`` that need to distinguish
    "unset" (auto-detect) from "explicitly true" and "explicitly false".
    Modelled as a string rather than ``Optional[bool]`` with ``is_flag=False``
    because the latter relies on a typer/click handshake that is deprecated in
    typer >=0.21 and broken across typer 0.12 + click >=8.2.
    """
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in ("true", "yes", "1", "on"):
        return True
    if normalized in ("false", "no", "0", "off"):
        return False
    raise typer.BadParameter(
        f"{option_name} must be one of true/false (got `{value}`).",
    )


def _parse_agent_env(entries: Optional[List[str]]) -> Optional[Dict[str, str]]:
    if not entries:
        return None
    env: Dict[str, str] = {}
    for entry in entries:
        if "=" not in entry:
            raise typer.BadParameter(
                f"Environment override must be KEY=VALUE, received `{entry}`."
            )
        key, value = entry.split("=", 1)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise typer.BadParameter(
                f"Invalid environment variable name: `{key}`."
            )
        env[key] = value
    return env


@app.callback()
def main(
    ctx: typer.Context,
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to configuration YAML (defaults to ~/.sucoder/config.yaml).",
    ),
    use_sudo_for_agent: bool = typer.Option(
        True,
        "--agent-sudo/--no-agent-sudo",
        help="Use sudo to impersonate the agent user when running agent commands (default: enabled).",
    ),
    target: Optional[str] = typer.Option(
        None,
        "--target",
        "-T",
        help="Named execution target (e.g. 'savio'). Omit for local execution.",
    ),
    debug_ssh: bool = typer.Option(
        False,
        "--debug-ssh",
        help="Enable verbose SSH tracing (-vvv) for all remote connections.",
    ),
    local_disk: Optional[bool] = typer.Option(
        None,
        "--local-disk/--no-local-disk",
        help="Keep the agent's working tree and caches on compute-node "
             "local disk: a clone of the shared mirror, published back on "
             "every commit (see docs/local-disk-tiering.org).  Overrides "
             "the slurm.local_disk config setting.",
    ),
    local_disk_root: Optional[str] = typer.Option(
        None,
        "--local-disk-root",
        metavar="PATH",
        help="Node-local disk root for --local-disk (default: the "
             "slurm.local_disk path, else /local).  Implies --local-disk.",
    ),
    login_node: Optional[str] = typer.Option(
        None,
        "--login-node",
        metavar="HOST",
        help="Route this session through a specific login node (e.g. "
             "--login-node ln002.brc), overriding the pin in the session "
             "record.  Use it to steer off an unhealthy node.  The sibling "
             "of --node, which selects a COMPUTE node.",
    ),
    time_limit: Optional[str] = typer.Option(
        None,
        "--time",
        metavar="LIMIT",
        help="Wall-time to request for any SLURM job this run submits, "
             "instead of the target's slurm.time, in SLURM's own format "
             "(36:00:00, 5-00:00:00).  For a launch that must fit before a "
             "maintenance reservation; the config file is not changed.",
    ),
    x11: Optional[bool] = typer.Option(
        None,
        "--x11/--no-x11",
        help="Forward X11 on interactive remote sessions so they can open "
             "X windows locally (default: on when the local session has a "
             "DISPLAY). Overrides the target's x11 config setting.",
    ),
) -> None:
    """Load configuration once and store it on the Typer context."""
    if ctx.invoked_subcommand == "dream":
        # Planning reads only explicitly configured local mirrors. No agent
        # detection, privilege setup, SSH, synchronization or default config.
        unsupported = [parameter.name for parameter in ctx.command.params
                       if parameter.name not in ("config", "version")
                       and getattr(ctx.get_parameter_source(parameter.name), "name", None) == "COMMANDLINE"]
        if unsupported:
            raise typer.BadParameter("dream accepts only --config before the command; unsupported: " + ", ".join(unsupported))
        ctx.obj = {"config_path": config or _default_config_path()}
        return
    if ctx.invoked_subcommand == "dispatch":
        # Compute-side workers use the current uid and local scheduler, never
        # interactive SSH, sudo, agent detection, or mirror synchronization.
        if config is not None or target is not None:
            raise typer.BadParameter(
                "dispatch uses the current Slurm cluster; supply its resource "
                "flags after 'dispatch submit', without --config or --target."
            )
        explicit_startup = [
            "/".join(parameter.opts + parameter.secondary_opts)
            for parameter in ctx.command.params
            # Recent Typer versions vendor Click: its Option/ParameterSource
            # classes differ from the separately installed click module.
            if hasattr(parameter, "opts") and parameter.name != "version"
            and getattr(ctx.get_parameter_source(parameter.name), "name", None) == "COMMANDLINE"
        ]
        if explicit_startup:
            raise typer.BadParameter(
                "dispatch does not accept global startup options: " + ", ".join(explicit_startup) +
                ". Place supported dispatch options after 'dispatch submit'."
            )
        ctx.obj = {}
        return
    if ctx.meta.get("observation"):
        # JSON observation owns configuration reads and all subprocess budgets.
        # Never run the interactive startup/privilege checks on this route.
        ctx.obj = {"observation_config": str(config) if config else None,
                   "target_name": target, "config_path": config or _default_config_path()}
        return
    if ctx.meta.get("help_only"):
        # Help renders from the command definitions: no config file, no
        # zero-config repository probe, no startup checks, so --help works
        # outside a repository and before any config exists.  relay_main still
        # checks config_path.  Like the observation route, a literal --help
        # given as an option value also lands here; the command then exits 2
        # from _get_config.
        ctx.obj = {"target_name": target, "config_path": config or _default_config_path()}
        return
    if ctx.meta.get("attention_tmux"):
        # Reads the attention cache only (docs/attention.org).
        ctx.obj = {}
        return
    config_explicitly_set = config is not None
    default_path = _default_config_path()
    is_default_config = False
    config_path: Optional[Path] = None

    if config_explicitly_set:
        # User passed --config explicitly; always load from file.
        config_path = Path(config).expanduser()  # type: ignore[arg-type]
        try:
            loaded_config = load_config(config_path)
        except ConfigError as exc:
            typer.echo(f"Configuration error: {exc}", err=True)
            raise typer.Exit(code=2) from exc
    elif default_path.exists():
        # Default config file exists; load it.
        config_path = default_path
        try:
            loaded_config = load_config(config_path)
        except ConfigError as exc:
            typer.echo(f"Configuration error: {exc}", err=True)
            raise typer.Exit(code=2) from exc
    elif ctx.invoked_subcommand == "project" or ctx.meta.get("attention_cached"):
        # Projects and cache readers can start without a checkout or harness.
        # Defer harness selection until an actual launch.
        loaded_config = Config(human_user=pwd.getpwuid(os.getuid()).pw_name,
                               mirror_root=Path("/var/tmp/coder-mirrors"))
        is_default_config = True
    else:
        # Zero-config mode: derive configuration from the environment.
        try:
            loaded_config = build_default_config()
        except ConfigError as exc:
            typer.echo(f"Configuration error: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        is_default_config = True

    if ctx.meta.get("attention_cached"):
        # Keep the relay decision and relay_main's own-config check. A cache
        # reader needs neither mirror permissions nor launcher startup.
        ctx.obj = {"config": loaded_config, "config_path": config_path}
        return

    # Already the agent (a relay call, the coordinator): check access
    # directly.  `sudo -u <self>` needs a sudoers rule the agent account
    # does not have, so wrapping it failed every agent-side command with
    # "cannot read configuration" even when the file was readable --- the
    # same rule `_get_use_sudo_for_agent` applies to every later command.
    running_as_agent = loaded_config.agent_user == pwd.getpwuid(os.getuid()).pw_name
    try:
        run_startup_checks(
            loaded_config,
            config_path,
            use_sudo=use_sudo_for_agent and not running_as_agent,
        )
    except StartupError as exc:
        if is_default_config:
            typer.echo(f"Warning: {exc}", err=True)
        else:
            typer.echo(f"Startup validation failed: {exc}", err=True)
            raise typer.Exit(code=2) from exc

    # Resolve --target to a RemoteConfig (or None for local).
    resolved_target: Optional["RemoteConfig"] = None
    if target is not None:
        try:
            resolved_target = loaded_config.resolve_target(target)
        except ConfigError as exc:
            typer.echo(f"Target error: {exc}", err=True)
            raise typer.Exit(code=2) from exc

    if local_disk_root is not None:
        if not local_disk_root.strip():
            raise typer.BadParameter(
                "expected a path (e.g. /local).", param_hint="--local-disk-root",
            )
        if local_disk is False:
            raise typer.BadParameter(
                "--local-disk-root implies --local-disk; drop --no-local-disk.",
                param_hint="--local-disk-root",
            )
        local_disk_root = local_disk_root.rstrip("/") or "/"

    if login_node is not None and not login_node.strip():
        raise typer.BadParameter(
            "expected a host (e.g. ln002.brc).", param_hint="--login-node",
        )

    if time_limit is not None:
        time_limit = time_limit.strip()
        if not _SLURM_TIME_RE.match(time_limit):
            raise typer.BadParameter(
                "expected a SLURM time limit: minutes, MM:SS, HH:MM:SS, D-HH, "
                "D-HH:MM or D-HH:MM:SS (e.g. 36:00:00, 5-00:00:00).",
                param_hint="--time",
            )
        if resolved_target is None or resolved_target.slurm is None:
            raise typer.BadParameter(
                "--time is a SLURM wall-time request, so it needs a SLURM "
                "target: -T <target> whose config has a slurm: section.",
                param_hint="--time",
            )

    ctx.obj = {
        "config": loaded_config,
        "config_path": config_path,
        "use_sudo_for_agent": use_sudo_for_agent,
        "is_default_config": is_default_config,
        "target": resolved_target,
        "target_name": target,
        "debug_ssh": debug_ssh,
        "local_disk": local_disk,
        "local_disk_root": local_disk_root,
        "login_node": login_node.strip() if login_node else None,
        "time_limit": time_limit,
        "x11": x11,
    }


@app.command("project")
def project(
    ctx: typer.Context,
    name: Optional[str] = typer.Argument(None, help="Project name (default: infer from the current project)."),
    apply_only: bool = typer.Option(False, "--apply", help="Reconcile project.yaml and return without launching."),
    harness: Optional[str] = typer.Option(None, "--harness", "-H", help="Select the local harness."),
    agent: Optional[str] = typer.Option(None, "--agent", help="Legacy alias for --harness."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Select the model for this launch."),
    private_home: Optional[bool] = typer.Option(None, "--private-home/--no-private-home", help="Use a persistent local Codex project home (default for subscription remote control)."),
    sandbox: Optional[str] = typer.Option(
        None, "--sandbox", "-s", metavar="MODE",
        help="Sandbox for a new Codex launch: read-only, workspace-write, or danger-full-access.",
    ),
) -> None:
    """Open a local agent project and its member checkouts."""
    from .project_cli import CODEX_SANDBOX_MODES, run_project

    config = _get_config(ctx)
    if _get_active_target(ctx) is not None:
        raise typer.BadParameter("project currently runs on the local host; omit --target.")
    if apply_only and (harness or agent or model or private_home is not None or sandbox is not None):
        raise typer.BadParameter("--harness, --agent, --model, --private-home and --sandbox require a launch; omit --apply.")
    if sandbox is not None and sandbox not in CODEX_SANDBOX_MODES:
        raise typer.BadParameter("Choose read-only, workspace-write, or danger-full-access.", param_hint="--sandbox")
    command = _resolve_harness_command(harness=harness, agent=agent, agent_command=None)
    try:
        status = run_project(config, ctx.obj.get("config_path"), name, apply_only,
                             command, model, _get_use_sudo_for_agent(ctx, config), private_home, sandbox=sandbox)
    except (ValueError, OSError, ConfigError, MirrorError, CommandError) as exc:
        typer.echo(f"Project error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    raise typer.Exit(code=status)


def _require_managed_sync(config: Config, mirror: str) -> None:
    settings = config.mirrors.get(mirror)
    if settings is not None and settings.sync_policy == "external":
        raise typer.BadParameter(
            "sync_policy: external forbids managed repository operations; "
            "use the project's integration workflow."
        )


@app.command("agents-clone")
def agents_clone(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print commands without executing."),
    lfs: bool = typer.Option(
        False,
        "--lfs/--no-lfs",
        help="Download Git LFS objects during clone (default: skip LFS to avoid failures).",
    ),
    allow_unverified_mirror: bool = typer.Option(
        False,
        "--allow-unverified-mirror",
        help="Legacy compatibility option; publication is always non-forced and leaves working branches unchanged.",
    ),
) -> None:
    """Clone the canonical repository into an agent-controlled mirror."""
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    _require_managed_sync(config, mirror)
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    manager = _build_manager_for_mirror(config, logger, dry_run, mirror, cli_ctx=ctx)
    mirror_ctx = manager.context_for(mirror)
    try:
        if mirror_ctx.is_remote:
            manager.ensure_remote_clone(
                mirror_ctx,
                allow_unverified_mirror=allow_unverified_mirror,
            )
        else:
            manager.ensure_clone(mirror_ctx, skip_lfs=not lfs)
    except MirrorError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


@app.command("prepare-canonical")
def prepare_canonical(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print commands without executing."),
    use_sudo: bool = typer.Option(
        False,
        "--sudo/--no-sudo",
        help="Prefix corrective commands with sudo (default: --no-sudo).",
    ),
    agent_remote: bool = typer.Option(
        True,
        "--agent-remote/--no-agent-remote",
        help="Configure a remote named after the agent prefix pointing to the mirror (default: enabled).",
    ),
) -> None:
    """Fix ownership and permissions on the canonical repository."""
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    _require_managed_sync(config, mirror)
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    manager = _build_manager(config, logger, dry_run=dry_run, cli_ctx=ctx)
    try:
        manager.prepare_canonical(
            manager.context_for(mirror),
            use_sudo=use_sudo,
            setup_agent_remote=agent_remote,
        )
    except MirrorError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


def _push_to_mirror(
    ctx: typer.Context,
    mirror: Optional[str],
    verbose: bool,
    dry_run: bool,
    allow_unverified_mirror: bool,
) -> None:
    """Shared body of the ``push``/``sync`` pair."""
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    _require_managed_sync(config, mirror)
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    manager = _build_manager_for_mirror(config, logger, dry_run, mirror, cli_ctx=ctx)
    try:
        manager.sync(
            manager.context_for(mirror),
            allow_unverified_mirror=allow_unverified_mirror,
        )
    except MirrorError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


@app.command("push")
def push(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print commands without executing."),
    allow_unverified_mirror: bool = typer.Option(
        False,
        "--allow-unverified-mirror",
        help="Legacy compatibility option; publication is always non-forced and leaves working branches unchanged.",
    ),
) -> None:
    """Make canonical commits visible through the human's remote-tracking refs.

    Existing working branches and checkout files are left where the agent put
    them in either local or remote mirrors. Explicit pull reconciles agent work.
    """
    _push_to_mirror(ctx, mirror, verbose, dry_run, allow_unverified_mirror)


@app.command("sync")
def sync(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print commands without executing."),
    allow_unverified_mirror: bool = typer.Option(
        False,
        "--allow-unverified-mirror",
        help="Legacy compatibility option; publication is always non-forced and leaves working branches unchanged.",
    ),
) -> None:
    """Alias for `push`, kept for compatibility."""
    _push_to_mirror(ctx, mirror, verbose, dry_run, allow_unverified_mirror)


@app.command("pull")
def pull(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    node: Optional[str] = typer.Option(
        None,
        "--node",
        help="Pull from a specific compute node (e.g. --node n0047.savio3).",
    ),
    allow_unverified_mirror: bool = typer.Option(
        False,
        "--allow-unverified-mirror",
        help="Exit 0 even if the mirror could not be read.",
    ),
) -> None:
    """Fetch agent commits from the mirror into canonical.

    Works for both local mirrors (filesystem path on the same host)
    and remote mirrors (over SSH, possibly via a SLURM allocation).
    For remote mirrors, reconnects to the active SLURM allocation
    (if any) and uses the configured tunnel. For local mirrors, just
    fetches from the mirror's filesystem path — no SLURM/SSH needed.
    """
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    _require_managed_sync(config, mirror)
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)

    # Check session health before reconnecting.
    from .session import RemoteSession
    settings = config.mirrors.get(mirror)
    if settings is None:
        typer.echo(f"Unknown mirror: {mirror}", err=True)
        raise typer.Exit(code=1)

    # Apply target overlay.  ``ctx`` is the typer.Context for this
    # subcommand; it is a click.Context subclass and carries the
    # callback's obj.  Don't use ``click.get_current_context()`` here --
    # typer >=0.21 does not push its Context onto Click's global
    # stack, so that call raises RuntimeError under normal CLI usage.
    target = _get_active_target(ctx)
    if target is not None:
        from dataclasses import replace
        settings = replace(settings, remote=target)
        config.mirrors[mirror] = settings  # type: ignore[index]

    manager = _build_manager_for_mirror(config, logger, False, mirror, cli_ctx=ctx)
    mirror_ctx = manager.context_for(mirror)

    if not settings.is_remote:
        # Local mirrors: just fetch agent commits from the mirror's
        # filesystem path. No SLURM/SSH plumbing needed.
        if node:
            typer.echo(
                "--node is only meaningful for remote mirrors; ignoring.",
                err=True,
            )
        try:
            ok = manager._pull_from_local(mirror_ctx)
        except MirrorError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
        _finish_pull(ok, allow_unverified_mirror)
        return

    _obj = (ctx.obj if ctx.obj else {}) or {}
    _tgt = _obj.get("target_name")
    session = RemoteSession.load(settings.name, target_name=_tgt)

    # If --node is specified, inject it so _build_executor allocates
    # on that node (needed to SSH and pull from its local disk).
    if node:
        session.slurm_job_id = None
        session.compute_node = node
        session.save()
        logger.info("Targeting node %s for pull", node)

    if settings.remote and settings.remote.slurm and not session.slurm_job_id and not node:
        typer.echo(
            "No active SLURM allocation in the session.  "
            "Run `sucoder collaborate` first to establish one.",
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        ok = manager._pull_from_remote(mirror_ctx)
    except MirrorError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    _finish_pull(ok, allow_unverified_mirror)


def _finish_pull(ok: bool, allow_unverified: bool) -> None:
    """Report the outcome of a pull, honouring the mirror-read verdict.

    A pull that could not read the mirror must not claim success: that is
    how unpulled agent commits get silently overwritten by a later sync.
    """
    if ok:
        typer.echo("Pull complete.")
        return
    typer.echo(
        "Pull incomplete: the mirror could not be read and may hold "
        "commits that are not in canonical.  Canonical was left "
        "unchanged; see the warning above for the cause.",
        err=True,
    )
    if not allow_unverified:
        raise typer.Exit(code=1)


@app.command("start-task")
def start_task(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    task: str = typer.Argument(..., help="Task identifier used to name the branch."),
    base: Optional[str] = typer.Option(
        None,
        "--base",
        "-b",
        help="Base branch name (falls back to mirror default).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print commands without executing."),
) -> None:
    """Create and check out a task branch for the agent."""
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    _require_managed_sync(config, mirror)
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    manager = _build_manager(config, logger, dry_run=dry_run, cli_ctx=ctx)
    try:
        branch = manager.start_task(
            manager.context_for(mirror),
            task_name=task,
            base_branch=base,
        )
    except MirrorError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(branch)


@app.command("status")
def status(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
) -> None:
    """Display git status for the mirror."""
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    manager = _build_manager_for_mirror(config, logger, False, mirror, cli_ctx=ctx)
    try:
        output = manager.status(manager.context_for(mirror))
    except MirrorError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(output)


@app.command("worktrees")
def worktrees(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    diff: bool = typer.Option(False, "--diff", help="Include diff --stat for each worktree."),
    base: Optional[str] = typer.Option(
        None,
        "--base",
        "-b",
        help="Base branch for ahead count (defaults to mirror setting).",
    ),
    show_main: bool = typer.Option(False, "--main", help="Include the main worktree in the listing."),
    watch: Optional[int] = typer.Option(
        None,
        "--watch",
        "-w",
        help="Refresh every N seconds.",
    ),
) -> None:
    """List active worktrees in the mirror with status details."""
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    manager = _build_manager_for_mirror(config, logger, False, mirror, cli_ctx=ctx)
    mirror_ctx = manager.context_for(mirror)

    def _display() -> None:
        try:
            output = manager.worktrees_summary(
                mirror_ctx,
                include_diff=diff,
                base_branch=base,
                include_main=show_main,
            )
        except MirrorError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(output)

    if watch is not None:
        import time
        try:
            while True:
                typer.clear()
                _display()
                time.sleep(watch)
        except KeyboardInterrupt:
            pass
    else:
        _display()


def _codex_remote_request(ctx: typer.Context, mirror: Optional[str], action: str, verbose: bool,
                          run_dir: Optional[str] = None) -> Dict[str, Any]:
    """Select an existing owner without allocating a replacement node."""
    from .session import RemoteSession

    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    settings = config.mirrors.get(mirror)
    remote = _get_active_target(cast(click.Context, ctx)) or (settings.remote if settings else None)
    session = RemoteSession.load(mirror, target_name=(ctx.obj or {}).get("target_name"))
    if remote is not None and remote.slurm is not None and not session.slurm_job_id:
        raise MirrorError("No allocation is recorded for this mirror/target; select a running remote-control launch.")
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    if ctx.obj is None:
        ctx.obj = {}
    before = ctx.obj.get("codex_observe_only")
    ctx.obj["codex_observe_only"] = True
    try:
        manager = _build_manager_for_mirror(config, logger, False, mirror, cli_ctx=cast(click.Context, ctx))
    finally:
        if before is None:
            ctx.obj.pop("codex_observe_only", None)
        else:
            ctx.obj["codex_observe_only"] = before
    return manager.codex_remote_request(manager.context_for(mirror), session.slurm_job_id or 0, action, run_dir=run_dir)


auth_app = typer.Typer(
    help=(
        "Switch a harness between subscription login and pay-as-you-go API-key "
        "auth. The API key stays in the pass store; it never becomes an env var."
    )
)
app.add_typer(auth_app, name="auth")


def _auth_executor(ctx: typer.Context):
    config = _get_config(ctx)
    logger = setup_logger("sucoder.auth", config.log_dir, False)
    executor = _build_executor(config, logger, False, cli_ctx=ctx)
    return config, executor, logger


def _auth_harness(harness: Optional[str], ctx: typer.Context) -> str:
    if harness is not None:
        if harness not in ("codex", "claude"):
            raise typer.BadParameter("--harness must be 'codex' or 'claude'.")
        return harness
    config = _get_config(ctx)
    command = (config.agent_launcher.command if config.agent_launcher else None) or ["claude"]
    name = command[0]
    return name if name in ("codex", "claude") else "claude"


@auth_app.command("status")
def auth_status(
    ctx: typer.Context,
    harness: Optional[str] = typer.Option(None, "--harness", "-H", help="codex or claude (default: configured harness)."),
) -> None:
    """Show the current auth method for a harness."""
    from . import auth as auth_mod

    config, executor, _ = _auth_executor(ctx)
    harnesses = [harness] if harness else list(auth_mod.harnesses())
    for h in harnesses:
        if h not in ("codex", "claude"):
            raise typer.BadParameter("--harness must be 'codex' or 'claude'.")
        st = auth_mod.status(config, executor, h)
        typer.echo(f"{h}: {st.mode} ({st.detail})")


@auth_app.command("apikey")
def auth_apikey(
    ctx: typer.Context,
    harness: Optional[str] = typer.Option(None, "--harness", "-H", help="codex or claude (default: configured harness)."),
) -> None:
    """Switch a harness to pay-as-you-go API-key auth."""
    from . import auth as auth_mod

    config, executor, logger = _auth_executor(ctx)
    h = _auth_harness(harness, ctx)
    try:
        auth_mod.to_apikey(config, executor, h, logger)
    except auth_mod.AuthError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"{h}: switched to apikey auth.")


@auth_app.command("subscription")
def auth_subscription(
    ctx: typer.Context,
    harness: Optional[str] = typer.Option(None, "--harness", "-H", help="codex or claude (default: configured harness)."),
) -> None:
    """Switch a harness back to its subscription login."""
    from . import auth as auth_mod

    config, executor, logger = _auth_executor(ctx)
    h = _auth_harness(harness, ctx)
    try:
        auth_mod.to_subscription(config, executor, h, logger)
    except auth_mod.AuthError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"{h}: switched to subscription auth.")


@app.command("codex-remote-status")
def codex_remote_status(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror containing the running owner.", shell_complete=_mirror_completion),  # type: ignore[arg-type]
    as_json: bool = typer.Option(False, "--json", help="Print the exact owner's status as JSON."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    run_dir: Optional[str] = typer.Option(None, "--run", help="Exact run directory for a local launch without its own tmux session."),
) -> None:
    """Check the selected launch's local socket and remote relay separately."""
    try:
        data = _codex_remote_request(ctx, mirror, "status", verbose, run_dir)
    except MirrorError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    if as_json:
        typer.echo(json.dumps(data, indent=2, sort_keys=True))
    else:
        typer.echo(f"host: {data.get('node')}  installation: {data.get('installation_id')}")
        typer.echo(f"local socket: {'ready' if data.get('local_ready') else 'unavailable'}; relay: {data.get('status')}")
        typer.echo(f"run: {data.get('run')}")
    if data.get("status") != "connected":
        raise typer.Exit(code=1)


@app.command("codex-remote-pair")
def codex_remote_pair(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror containing the running owner.", shell_complete=_mirror_completion),  # type: ignore[arg-type]
    qr: bool = typer.Option(False, "--qr", help="Render the short-lived pairing code as a terminal QR."),
    as_json: bool = typer.Option(False, "--json", help="Print the short-lived pairing response as JSON."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    run_dir: Optional[str] = typer.Option(None, "--run", help="Exact run directory for a local launch without its own tmux session."),
) -> None:
    """Pair the phone with this connected launch's socket, checking its identity."""
    if qr and as_json:
        raise typer.BadParameter("--qr and --json cannot be combined.")
    try:
        data = _codex_remote_request(ctx, mirror, "pair", verbose, run_dir)
    except MirrorError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    if as_json:
        typer.echo(json.dumps(data))
        return
    typer.echo(f"host: {data.get('node')}  installation: {data.get('installationId')}")
    typer.echo(f"Pairing code: {data.get('manualPairingCode')}; expires at epoch {data.get('expiresAt')}")
    if qr:
        try:
            import qrcode  # type: ignore[import-untyped]
        except ImportError as exc:
            typer.echo("Terminal QR rendering requires qrcode on the launcher (install sucoder with the remote-qr extra).", err=True)
            raise typer.Exit(code=1) from exc
        code = qrcode.QRCode(border=4)
        code.add_data(data["pairingCode"])
        code.make(fit=True)
        code.print_ascii(invert=True)


@app.command("codex-state-status")
def codex_state_status(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),  # type: ignore[arg-type]
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the reads without executing them."),
    as_json: bool = typer.Option(False, "--json", help="Print the run's status.json as recorded instead of the summary."),
) -> None:
    """Show the managed Codex state of this mirror's recorded allocation.

    With ``slurm.codex_state`` on, the staged runner records each launch
    under ``<local_disk>/job<ID>/state/codex/<scope>/``: ``latest-run``
    names the run this allocation placed, and the run's ``status.json``
    carries its mode (fresh, restore or reuse), placement state, rollout
    replica age and lag, last durable generation with its class and age,
    checkpoint state, and the active goals or queued items found on its
    stores.  This reads those files -- on a confined target inside the
    allocation through ``srun --overlap``, otherwise on the compute node --
    and prints one line per fact; ``--json`` prints ``status.json`` as
    recorded.  A job whose launch was refused or never placed has no
    ``latest-run``, reported as "no managed run recorded", exit 0.
    Read-only on the managed state: nothing here launches, checkpoints or
    drains, and on a confined target nothing is allocated (the reads go
    through the login node).  On an unconfined target the executor is
    built the way every command there builds it, which re-allocates a node
    when the recorded job has already ended.
    """
    from .codex_state import format_status

    mirror, job_id, manager = _codex_state_target(ctx, mirror, verbose=verbose, dry_run=dry_run, purpose="report")
    try:
        report = manager.codex_state_status(manager.context_for(mirror), job_id)
    except MirrorError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if report.dry_run:
        typer.echo(
            f"DRY-RUN: managed Codex state for job {job_id} (scope {report.scope}) "
            "would be read with:"
        )
        for argv in report.commands:
            typer.echo("  " + shlex.join(argv))
        return
    if report.run is None:
        typer.echo(
            f"no managed run recorded for job {job_id} (scope {report.scope}): "
            f"{report.scope_dir}/latest-run is absent, so no launch placed its "
            "state in this allocation.",
            err=as_json,
        )
        raise typer.Exit(code=0)
    if as_json:
        typer.echo(json.dumps(report.status, indent=2, sort_keys=True))
        return
    typer.echo(f"managed Codex state for mirror {mirror}: job {job_id}, scope {report.scope}")
    typer.echo(f"path: {report.run_dir}")
    typer.echo(format_status(report.status or {}, run=report.run, owner=report.owner))


def _codex_state_target(
    ctx: typer.Context, mirror: Optional[str], *, verbose: bool, dry_run: bool, purpose: str,
) -> Tuple[str, int, MirrorManager]:
    """The mirror, its recorded SLURM job and a manager for it, for the managed-state commands.

    The mirror must have a SLURM target (exit 1: managed Codex state lives
    on an allocation) and its session must record a job (exit 0 with a
    message: there is no managed run to *purpose*).  The session is read
    before the manager is built: on an unconfined target building the
    executor ensures a compute node, which allocates one when the record
    holds no live job, and neither the status nor the drain command may
    allocate when there is nothing recorded.
    """
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    settings = config.mirrors.get(mirror)
    target = _get_active_target(cast(click.Context, ctx))
    if target is not None and settings is not None:
        from dataclasses import replace
        settings = replace(settings, remote=target)
    if not settings or not settings.remote or settings.remote.slurm is None:
        typer.echo(
            f"Mirror {mirror} has no SLURM target; managed Codex state "
            "(slurm.codex_state) lives on a SLURM allocation.",
            err=True,
        )
        raise typer.Exit(code=1)

    from .session import RemoteSession

    _tgt_name = ((ctx.obj or {}).get("target_name") if ctx else None)
    session = RemoteSession.load(mirror, target_name=_tgt_name)
    if not session.slurm_job_id:
        typer.echo(
            f"No SLURM allocation recorded for mirror {mirror}"
            f"{f' (target {_tgt_name})' if _tgt_name else ''}; "
            f"no managed Codex run to {purpose}."
        )
        raise typer.Exit(code=0)
    job_id = session.slurm_job_id

    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    manager = _build_manager_for_mirror(config, logger, dry_run, mirror, cli_ctx=cast(click.Context, ctx))
    return mirror, job_id, manager


@app.command("codex-state-drain")
def codex_state_drain(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),  # type: ignore[arg-type]
    mode: str = typer.Option(
        "release", "--mode", metavar="release|renew",
        help="release: after acknowledging, the runner lets Codex's exit end it.  renew: after acknowledging, "
             "the runner stays alive holding the allocation's startup lock, so no restart there can invalidate "
             "the acknowledgement, until SIGTERM to the runner or a release-mode drain.",
    ),
    timeout: Optional[float] = typer.Option(
        None, "--timeout", metavar="SECONDS",
        help="How long to wait for the acknowledgement (default: checkpoint_timeout_seconds + 30 from slurm.codex_state).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the commands without sending the request."),
    as_json: bool = typer.Option(False, "--json", help="Print the request's record, with the acknowledgement as recorded, as JSON."),
) -> None:
    """Ask the managed Codex state owner on this mirror's allocation to drain.

    With ``slurm.codex_state`` on, the staged runner that owns the Codex
    process serves drain requests: this places ``drain.request`` in the
    recorded run's directory (atomically, through the same in-allocation
    route ``codex-state-status`` reads by) and waits, bounded, for
    ``drain.ack`` carrying this request's nonce.  With nobody at the
    terminal the runner stops Codex gracefully and seals a final
    generation; with a person at the terminal Codex is not signalled, a
    warm generation is captured and acknowledged as warm only, and the
    acknowledgement is updated when they exit.  The one-line outcome names
    the generation (sealed, warm only, or crash), the runner's reason when
    its final capture failed, or that no acknowledgement arrived in time,
    with the last durable generation where it matters; ``--json`` prints
    the whole record, including the acknowledgement's nonce, generation,
    manifest sha256, Codex's exit code and the child's pid and start time
    with whether that exact process is gone.  Exit 1 when the runner
    reports a failure or does not answer in time; a job with no managed
    run, or whose run has no runner left to answer (refused, blocked or
    released), is a clean message, exit 0.

    A renew-mode drain leaves the runner alive and holding the
    allocation's startup lock until it is released (SIGTERM to the runner,
    or a release-mode drain), as the runner documents; nothing here
    signals or cancels anything.  ``sucoder release`` requests a
    release-mode drain itself before cancelling.  On a confined target
    nothing is allocated; an unconfined target builds its executor as
    every command there does.
    """
    from .codex_state import DRAIN_MODES

    if mode not in DRAIN_MODES:
        raise typer.BadParameter(f"--mode must be one of {', '.join(DRAIN_MODES)}.", param_hint="--mode")
    if timeout is not None and timeout < 0:
        raise typer.BadParameter("--timeout cannot be negative.", param_hint="--timeout")
    mirror, job_id, manager = _codex_state_target(ctx, mirror, verbose=verbose, dry_run=dry_run, purpose="drain")
    config = _get_config(ctx)
    settings = config.mirrors.get(mirror)
    slurm = settings.remote.slurm if settings is not None and settings.remote is not None else None
    state = slurm.codex_state if slurm is not None else None
    if timeout is None:
        timeout = float((state.checkpoint_timeout_seconds if state is not None else 30) + 30)
    try:
        report = manager.codex_state_drain(
            manager.context_for(mirror), job_id, mode=mode, timeout_seconds=timeout,
            requester=f"sucoder codex-state-drain on {socket.gethostname()}",
        )
    except MirrorError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if report.dry_run:
        typer.echo(
            f"DRY-RUN: a {mode}-mode drain of job {job_id} (scope {report.scope}, nonce {report.nonce}) "
            "would be requested and polled with:"
        )
        for argv in report.commands:
            typer.echo("  " + shlex.join(argv))
        return
    if as_json:
        typer.echo(json.dumps(report.as_json(), indent=2, sort_keys=True))
    else:
        typer.echo(f"{report.outcome} (job {job_id}, nonce {report.nonce})")
    if report.requested and (report.ack is None or report.ack.get("outcome") == "failed"):
        raise typer.Exit(code=1)


def _codex_remote_mode(enabled: Optional[bool], server_only: bool) -> Optional[str]:
    if server_only:
        if enabled is False:
            raise typer.BadParameter("--remote-control-only conflicts with --no-remote-control.")
        return "server"
    return None if enabled is None else "terminal" if enabled else "off"


def _auth_mode(mode: Optional[str], *, option: str = "--auth") -> Optional[str]:
    if mode is None:
        return None
    if mode not in ("subscription", "apikey"):
        raise typer.BadParameter(f"{option} must be 'subscription' or 'apikey'.")
    return mode


def _codex_auth_mode(mode: Optional[str]) -> Optional[str]:
    """Deprecated --codex-auth alias; maps chatgpt/apikey onto the generic mode."""
    if mode is None:
        return None
    if mode not in ("chatgpt", "apikey"):
        raise typer.BadParameter("--codex-auth must be 'chatgpt' or 'apikey'.")
    return "apikey" if mode == "apikey" else "subscription"


def _tmux_launch_preamble(
    ctx: typer.Context,
    config: Config,
    mirror: str,
    *,
    wrap: bool,
    dry_run: bool,
    logger: logging.Logger,
) -> None:
    """Settle where the agent session will live before anything expensive runs.

    A remote launch always lands in the target's tmux; from inside a
    local tmux that nests, so say so now, before the ssh and the
    allocation, rather than letting the prefix key explain it later.  A
    local launch outside tmux is moved into a local session
    ``sucoder-<mirror>`` by re-running this very command line inside
    ``tmux new-session``: the inner ``sucoder`` sees ``$TMUX`` and
    launches in place, so nothing about the launch itself (``sudo``, the
    TTY, the post-session hooks) changes, and the session belongs to the
    human's own tmux server.  ``os.execvp`` means this does not return
    on that path.  See :mod:`tmux_env` for the rationale.
    """
    settings = config.mirrors.get(mirror)
    remote = _get_active_target(ctx) or (settings.remote if settings else None)
    state = tmux_env.detect()
    if remote is not None:
        if state.inside:
            typer.echo(tmux_env.nested_remote_warning(state), err=True)
        return
    if state.inside or not wrap:
        return
    session = tmux_env.local_session_name(mirror)
    if not tmux_env.interactive_terminal():
        typer.echo(
            tmux_env.unwrapped_local_warning(session, "this is not an interactive terminal"),
            err=True,
        )
        return
    if not tmux_env.tmux_available():
        typer.echo(tmux_env.unwrapped_local_warning(session, "tmux is not on PATH"), err=True)
        return
    if tmux_env.session_exists(session):
        if dry_run:
            typer.echo(
                f"[dry-run] would attach to the existing local tmux session {session}.",
                err=True,
            )
            return
        typer.echo(
            f"Local tmux session {session} already exists; attaching to it rather than "
            f"starting a second agent (`tmux kill-session -t ={session}` to relaunch).",
            err=True,
        )
        logger.info("Attaching to existing local tmux session %s", session)
        os.execvp("tmux", tmux_env.attach_argv(session))
    argv = tmux_env.new_session_argv(
        session, tmux_env.command_argv(), os.getcwd(), window_name=mirror,
    )
    if dry_run:
        # The dry run itself stays here: re-run inside tmux it would print
        # and exit, closing the session it had just opened.
        typer.echo(
            f"[dry-run] would re-run inside a local tmux session: {shlex.join(argv)}",
            err=True,
        )
        return
    typer.echo(
        f"Starting the agent in local tmux session {session} "
        f"(detach: your tmux prefix, then d; back: sucoder attach {mirror}).",
        err=True,
    )
    logger.info("Re-executing inside local tmux session %s: %s", session, shlex.join(argv))
    os.execvp("tmux", argv)


def _attach_local(mirror: str, *, node: Optional[str], via_srun: bool) -> None:
    """Reach the local session ``collaborate`` started for *mirror*.

    From inside tmux on the same (default) server, ``switch-client`` moves
    this client over; tmux refuses to nest a server inside itself anyway.
    From another server, or outside tmux, ``attach-session`` as usual.
    Does not return: ``switch-client`` exits with its status, and the
    attach is an ``os.execvp``.
    """
    if node or via_srun:
        typer.echo(
            "--node and --via-srun need a cluster target; this mirror is local.",
            err=True,
        )
        raise typer.Exit(code=1)
    session = tmux_env.local_session_name(mirror)
    if not tmux_env.tmux_available():
        typer.echo("tmux is not on PATH, so there is no local session to attach to.", err=True)
        raise typer.Exit(code=1)
    if not tmux_env.session_exists(session):
        typer.echo(
            f"No local tmux session {session}.  `sucoder collaborate {mirror}` run outside "
            "tmux starts one; a launch made inside your own tmux lives in that pane instead.",
            err=True,
        )
        raise typer.Exit(code=1)
    state = tmux_env.detect()
    if state.on_default_server:
        result = subprocess.run(tmux_env.switch_argv(session), check=False)
        raise typer.Exit(code=result.returncode)
    os.execvp("tmux", tmux_env.attach_argv(session))


def _codex_state_selection(from_generation: Optional[str], fresh: bool) -> None:
    """Catch the conflicting pair before any session state is touched."""
    if from_generation is not None and fresh:
        raise typer.BadParameter("--codex-state-fresh conflicts with --codex-state-from.")


def _resolve_launch_sync(config: Config, mirror: str, sync: Optional[bool], task: Optional[str]) -> bool:
    settings = config.mirrors.get(mirror)
    if settings is None:
        raise typer.BadParameter(f"Mirror {mirror!r} is not configured.")
    external = settings.sync_policy == "external"
    if external and (sync is True or task):
        raise typer.BadParameter("sync_policy: external forbids --sync and --task; use the project's integration workflow.")
    return not external if sync is None else sync


@app.command("agents-run")
def agents_run(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    task: Optional[str] = typer.Option(
        None,
        "--task",
        "-t",
        help="Optional task identifier for creating a fresh branch before launch.",
    ),
    base: Optional[str] = typer.Option(
        None,
        "--base",
        "-b",
        help="Base branch to use when creating a task branch.",
    ),
    sync: Optional[bool] = typer.Option(
        None,
        "--sync/--no-sync",
        help="Synchronize before launch; --no-sync is incompatible with --task and requires an existing remote mirror.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print commands without executing."),
    agent: Optional[str] = typer.Option(
        None,
        "--agent",
        "-a",
        help="Legacy alias for --harness.",
    ),
    harness: Optional[str] = typer.Option(
        None,
        "--harness",
        "-H",
        help="Agent harness to use (e.g. claude, codex, agy, gemini, aider, opencode, goose, kimi).",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="LLM model to use, independently of the selected harness.",
    ),
    remote_control: Optional[bool] = typer.Option(
        None, "--remote-control/--no-remote-control",
        help="Enable Codex remote control alongside its terminal UI (overrides config).",
    ),
    remote_control_only: bool = typer.Option(
        False, "--remote-control-only",
        help="Start a Codex remote-control server without the terminal UI.",
    ),
    auth: Optional[str] = typer.Option(
        None, "--auth", metavar="MODE",
        help=(
            "Authentication for this launch: subscription (the harness's native "
            "login, the default) or apikey (pay-as-you-go API key from the "
            "pass-backed credential, never an env var). Applies to codex and claude."
        ),
    ),
    codex_auth: Optional[str] = typer.Option(
        None, "--codex-auth", metavar="MODE", hidden=True,
        help="Deprecated alias for --auth (chatgpt=subscription).",
    ),
    codex_state_from: Optional[str] = typer.Option(
        None, "--codex-state-from", metavar="RUN/GENERATION",
        help="Continue managed Codex state from this exact generation (slurm.codex_state).",
    ),
    codex_state_fresh: bool = typer.Option(
        False, "--codex-state-fresh",
        help="Start managed Codex state as a new history instead of reusing this allocation's run.",
    ),
    agent_command: Optional[str] = typer.Option(
        None,
        "--agent-command",
        help="Override the full agent command (example: --agent-command 'foo --flag').",
    ),
    agent_env: Optional[List[str]] = typer.Option(
        None,
        "--agent-env",
        help=(
            "Override or add agent environment variables (repeat as KEY=VALUE); "
            "prefer pass-backed credentials for secrets."
        ),
        metavar="KEY=VALUE",
    ),
    inline_prompt: Optional[str] = typer.Option(
        None,
        "--inline-prompt",
        help="Force whether context prelude text is appended to the agent command "
             "(true/false; omit for auto-detect).",
    ),
    lfs: bool = typer.Option(
        False,
        "--lfs/--no-lfs",
        help="Download Git LFS objects during clone (default: skip LFS to avoid failures).",
    ),
    wrap_tmux: bool = typer.Option(
        True,
        "--tmux/--no-tmux",
        help="Run a local launch inside a local tmux session sucoder-<mirror> when "
             "not already in tmux (default: --tmux; remote launches always use the "
             "target's tmux).",
    ),
    extra_args: Optional[List[str]] = typer.Argument(
        None,
        help="Additional arguments appended to the agent launch command.",
        metavar="ARGS...",
    ),
) -> None:
    """Launch the configured agent inside the mirror working tree."""
    if task and sync is False:
        raise typer.BadParameter("--task cannot be combined with --no-sync.")
    remote_mode = _codex_remote_mode(remote_control, remote_control_only)
    _codex_state_selection(codex_state_from, codex_state_fresh)
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    sync = _resolve_launch_sync(config, mirror, sync, task)
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    _tmux_launch_preamble(ctx, config, mirror, wrap=wrap_tmux, dry_run=dry_run, logger=logger)
    manager = _build_manager_for_mirror(config, logger, dry_run, mirror, cli_ctx=ctx)
    command_override = _resolve_harness_command(
        harness=harness, agent=agent, agent_command=agent_command,
    )
    env_override = _parse_agent_env(agent_env)
    inline_prompt_flag = _parse_optional_bool(inline_prompt, option_name="--inline-prompt")
    try:
        manager.launch_agent(
            manager.context_for(mirror),
            sync=sync,
            task_name=task,
            base_branch=base,
            extra_args=extra_args,
            command_override=command_override,
            model_override=model,
            env_override=env_override,
            supports_inline_prompt=inline_prompt_flag,
            codex_remote_control=remote_mode,
            auth_override=_auth_mode(auth) or _codex_auth_mode(codex_auth),
            codex_state_from=codex_state_from,
            codex_state_fresh=codex_state_fresh,
        )
    except MirrorError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


@app.command("collaborate")
def collaborate(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    task: Optional[str] = typer.Option(
        None,
        "--task",
        "-t",
        help="Optional task identifier used to create a task branch before launch.",
    ),
    base: Optional[str] = typer.Option(
        None,
        "--base",
        "-b",
        help="Base branch to use when creating a task branch (defaults to mirror setting).",
    ),
    sync: Optional[bool] = typer.Option(
        None,
        "--sync/--no-sync",
        help="Synchronize before launch; --no-sync is incompatible with --task and requires an existing remote mirror.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print commands without executing."),
    use_sudo: bool = typer.Option(
        False,
        "--sudo/--no-sudo",
        help="Prefix canonical permission commands with sudo (default: --no-sudo).",
    ),
    agent_remote: bool = typer.Option(
        True,
        "--agent-remote/--no-agent-remote",
        help="Configure a remote pointing at the agent mirror during canonical prep (default: enabled).",
    ),
    agent: Optional[str] = typer.Option(
        None,
        "--agent",
        "-a",
        help="Legacy alias for --harness.",
    ),
    harness: Optional[str] = typer.Option(
        None,
        "--harness",
        "-H",
        help="Agent harness to use (e.g. claude, codex, agy, gemini, aider, opencode, goose, kimi).",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="LLM model to use, independently of the selected harness.",
    ),
    remote_control: Optional[bool] = typer.Option(
        None, "--remote-control/--no-remote-control",
        help="Enable Codex remote control alongside its terminal UI (overrides config).",
    ),
    remote_control_only: bool = typer.Option(
        False, "--remote-control-only",
        help="Start a Codex remote-control server without the terminal UI.",
    ),
    auth: Optional[str] = typer.Option(
        None, "--auth", metavar="MODE",
        help=(
            "Authentication for this launch: subscription (the harness's native "
            "login, the default) or apikey (pay-as-you-go API key from the "
            "pass-backed credential, never an env var). Applies to codex and claude."
        ),
    ),
    codex_auth: Optional[str] = typer.Option(
        None, "--codex-auth", metavar="MODE", hidden=True,
        help="Deprecated alias for --auth (chatgpt=subscription).",
    ),
    codex_state_from: Optional[str] = typer.Option(
        None, "--codex-state-from", metavar="RUN/GENERATION",
        help="Continue managed Codex state from this exact generation (slurm.codex_state).",
    ),
    codex_state_fresh: bool = typer.Option(
        False, "--codex-state-fresh",
        help="Start managed Codex state as a new history instead of reusing this allocation's run.",
    ),
    agent_command: Optional[str] = typer.Option(
        None,
        "--agent-command",
        help="Override the full agent command (example: --agent-command 'foo --flag').",
    ),
    agent_env: Optional[List[str]] = typer.Option(
        None,
        "--agent-env",
        help=(
            "Override or add agent environment variables (repeat as KEY=VALUE); "
            "prefer pass-backed credentials for secrets."
        ),
        metavar="KEY=VALUE",
    ),
    inline_prompt: Optional[str] = typer.Option(
        None,
        "--inline-prompt",
        help="Force whether context prelude text is appended to the agent command "
             "(true/false; omit for auto-detect).",
    ),
    lfs: bool = typer.Option(
        False,
        "--lfs/--no-lfs",
        help="Download Git LFS objects during clone (default: skip LFS to avoid failures).",
    ),
    node: Optional[str] = typer.Option(
        None,
        "--node",
        help="Request a specific compute node (e.g. --node n0047.savio3). "
             "Useful to recover work on local disk from a previous session. "
             "If you already hold a live allocation on that node, this "
             "session adopts (shares) it instead of reserving a new one. "
             "On a confined target the new job is submitted to that node "
             "(sbatch --nodelist) and waits there if it is busy; a live job "
             "of this mirror on another node is refused, not reused.",
    ),
    wrap_tmux: bool = typer.Option(
        True,
        "--tmux/--no-tmux",
        help="Run a local launch inside a local tmux session sucoder-<mirror> when "
             "not already in tmux (default: --tmux; remote launches always use the "
             "target's tmux).",
    ),
    extra_args: Optional[List[str]] = typer.Argument(
        None,
        help="Additional arguments appended to the agent launch command.",
        metavar="ARGS...",
    ),
) -> None:
    """Prepare canonical, ensure the mirror exists, and launch the agent in one step."""
    if task and sync is False:
        raise typer.BadParameter("--task cannot be combined with --no-sync.")
    remote_mode = _codex_remote_mode(remote_control, remote_control_only)
    _codex_state_selection(codex_state_from, codex_state_fresh)
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    sync = _resolve_launch_sync(config, mirror, sync, task)
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    _tmux_launch_preamble(ctx, config, mirror, wrap=wrap_tmux, dry_run=dry_run, logger=logger)

    # If --node is specified, inject it into the session so that
    # _ensure_slurm_node uses --nodelist to request that node.
    if node and not dry_run:
        from .session import RemoteSession
        # A direct SSH target has exactly one host and no scheduler, so
        # there is no node to request.  Reject it here rather than
        # silently dropping the flag: ``_direct_control`` clears
        # ``compute_node`` on connect, so the pin below would vanish.
        # ``attach`` and ``tunnel forward`` refuse --node the same way.
        _direct = _get_active_target(ctx)
        if _direct is None:
            _ms = config.mirrors.get(mirror)
            _direct = _ms.remote if _ms else None
        if _direct is not None and _direct.host:
            typer.echo("--node requires a cluster target.", err=True)
            raise typer.Exit(code=1)
        # The node reaches a remote shell as one word of a command string
        # (the salloc line below is joined unquoted), so admit only the
        # characters a Slurm hostname uses.
        if not _NODE_NAME_RE.match(node):
            raise typer.BadParameter(
                f"{node!r} is not a node name (e.g. n0035.savio4).",
                param_hint="--node",
            )
        if _direct is not None and _direct.slurm is not None and _direct.slurm.confined:
            # A confined target submits its own sbatch and never reads the
            # session's compute_node, so the record-based pin below would
            # be dropped there without a word.  Hand the node to the
            # executor instead (``_build_executor`` -> confined_nodelist),
            # and leave the session record alone: clearing its job id
            # would hide a live job from the id-keyed reuse probe.
            if ctx.obj is None:
                ctx.obj = {}
            ctx.obj["confined_node"] = node
            logger.info("Pinning the confined job to node %s", node)
        else:
            # ``ctx`` is the typer.Context for this subcommand and carries
            # the callback's obj; don't go through click.get_current_context
            # (typer >=0.21 doesn't push onto Click's global stack).
            _tgt = ((ctx.obj or {}).get("target_name") if ctx else None)
            _session = RemoteSession.load(mirror, target_name=_tgt)
            # Clear the old job so _ensure_slurm_node allocates a new one,
            # but set compute_node so it becomes the preferred_node.
            _session.slurm_job_id = None
            _session.compute_node = node
            _session.save()
            logger.info("Requesting specific node %s", node)

    manager = _build_manager_for_mirror(config, logger, dry_run, mirror, cli_ctx=ctx)
    command_override = _resolve_harness_command(
        harness=harness, agent=agent, agent_command=agent_command,
    )
    env_override = _parse_agent_env(agent_env)
    inline_prompt_flag = _parse_optional_bool(inline_prompt, option_name="--inline-prompt")
    try:
        manager.bootstrap(
            manager.context_for(mirror),
            use_sudo=use_sudo,
            setup_agent_remote=agent_remote,
            sync=sync,
            task_name=task,
            base_branch=base,
            extra_args=extra_args,
            command_override=command_override,
            model_override=model,
            env_override=env_override,
            supports_inline_prompt=inline_prompt_flag,
            codex_remote_control=remote_mode,
            auth_override=_auth_mode(auth) or _codex_auth_mode(codex_auth),
            codex_state_from=codex_state_from,
            codex_state_fresh=codex_state_fresh,
            skip_lfs=not lfs,
        )
    except MirrorError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except CommandError as exc:
        # Belt and braces: a subprocess failure that escaped bootstrap
        # without being converted to a MirrorError should still print as
        # a clean error (plus the tail of the failing command's stderr),
        # not a Python traceback.
        typer.echo(str(exc), err=True)
        detail = (exc.result.stderr or "").strip()
        if detail:
            typer.echo("\n".join(detail.splitlines()[-5:]), err=True)
        raise typer.Exit(code=1) from exc


@app.command("audit")
def audit(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(
        None,
        help="Mirror name (required for --target code/all).",
        shell_complete=_mirror_completion,
    ),
    scope: str = typer.Option(
        "skills",
        "--scope",
        "-s",
        help="What to audit: 'skills', 'code', or 'all'.",
    ),
    full: bool = typer.Option(
        False,
        "--full",
        help="Review from scratch instead of only changes since last audit.",
    ),
    approve: bool = typer.Option(
        False,
        "--approve",
        help="Advance the audited baseline to the current state after review.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
) -> None:
    """Run a compliance audit on agent-written skills and/or mirror code changes."""
    valid_scopes = ("skills", "code", "all")
    if scope not in valid_scopes:
        typer.echo(f"--scope must be one of: {', '.join(valid_scopes)}", err=True)
        raise typer.Exit(code=1)

    config = _get_config(ctx)
    logger = setup_logger("sucoder.audit", config.log_dir, verbose)

    # Resolve mirror name when code audit is requested.
    mirror_name: Optional[str] = None
    if scope in ("code", "all"):
        try:
            mirror_name = _resolve_mirror_name(ctx, mirror)
        except (typer.BadParameter, Exception) as exc:
            typer.echo(
                f"Mirror name required for code audit: {exc}\n"
                f"Usage: sucoder audit MIRROR --scope {scope}",
                err=True,
            )
            raise typer.Exit(code=1)

    # Check auditor user exists.
    auditor_user = os.environ.get("SUCODER_AUDITOR_USER", "auditor")
    try:
        import pwd as _pwd
        _pwd.getpwnam(auditor_user)
    except KeyError:
        typer.echo(
            f"Auditor user '{auditor_user}' does not exist.\n"
            f"Create it with:  make create-auditor-user\n"
            f"Or set SUCODER_AUDITOR_USER to use a different user.",
            err=True,
        )
        raise typer.Exit(code=1)

    # Build an executor that runs commands as the auditor user.
    from .executor import CommandExecutor
    auditor_executor = CommandExecutor(
        human_user=config.human_user,
        agent_user=auditor_user,
        agent_group=auditor_user,
        logger=logger,
        use_sudo_for_agent=ctx.obj.get("use_sudo_for_agent", True),
    )

    # We need a MirrorManager for the audit methods.
    manager = MirrorManager(
        config=config,
        executor=CommandExecutor(
            human_user=config.human_user,
            agent_user=config.agent_user,
            agent_group=config.agent_group,
            logger=logger,
            use_sudo_for_agent=ctx.obj.get("use_sudo_for_agent", True),
        ),
        logger=logger,
    )

    multi = scope == "all"
    any_output = False

    # --- Skills audit ---
    if scope in ("skills", "all"):
        if multi:
            typer.echo("=== Skills Audit ===\n")
        skills_report = manager.audit_agent_skills(
            full=full,
            auditor_executor=auditor_executor,
        )
        if skills_report is None:
            typer.echo("Nothing to audit (skills).")
        else:
            typer.echo(skills_report)
            any_output = True
        if approve and skills_report is not None:
            manager.advance_audited_ref(auditor_executor)
            typer.echo("\nSkills audited baseline advanced to current state.")
        if multi:
            typer.echo("")  # blank separator

    # --- Code audit ---
    if scope in ("code", "all"):
        assert mirror_name is not None
        if multi:
            typer.echo(f"=== Code Audit (mirror: {mirror_name}) ===\n")
        code_report = manager.audit_code_changes(
            mirror_name,
            full=full,
            auditor_executor=auditor_executor,
        )
        if code_report is None:
            typer.echo("Nothing to audit (code).")
        else:
            typer.echo(code_report)
            any_output = True
        if approve and code_report is not None:
            manager.advance_audited_code_ref(mirror_name, auditor_executor)
            typer.echo("\nCode audited baseline advanced to current state.")

    if not any_output and not multi:
        raise typer.Exit(0)


@app.command("doctor")
def doctor(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
) -> None:
    """Report the versions of the tools the prompts and skills assume.

    The same check the launcher runs at every session start (GH #20),
    on demand: ``gh``, ``git``, ``jq``, ``rg``, ``tmux`` and anything
    else named in ``tool_preflight.floors``.  No network -- the floors
    are constants in the config file.

    This is the manual entry point, so unlike the launch-time preflight
    it EXITS NON-ZERO when a tool is missing or below its floor (same
    convention as ``sucoder tunnel doctor``).  The launch path stays
    exit-agnostic: a stale tool must never stop a session starting.

    Refuses a non-confined SLURM target rather than quietly running
    ``salloc``: a diagnostic must not bill a compute allocation.  Use it
    against the login node instead (``sucoder doctor`` with no ``-T``,
    or a confined target), or read the report the launcher already wrote
    to the session log.
    """
    config = _get_config(ctx)
    mirror = _resolve_mirror_name(ctx, mirror)
    # An explicit -T target overlays the mirror's own `remote` block
    # (`_build_manager_for_mirror`), so BOTH have to be consulted: a mirror
    # carrying its own non-confined `slurm` block would otherwise walk past
    # this guard straight into `_ensure_slurm_node`.
    settings = config.mirrors.get(mirror)
    remote = _get_active_target(ctx) or (settings.remote if settings else None)
    if remote is not None and remote.slurm is not None and not remote.slurm.confined:
        typer.echo(
            "`doctor` will not allocate a compute node just to read "
            "`--version` output.  Run it without -T (or against a confined "
            "target) to probe the login node, or read the preflight report "
            "the launcher writes to the session log.",
            err=True,
        )
        raise typer.Exit(code=2)

    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    manager = _build_manager_for_mirror(config, logger, False, mirror, cli_ctx=ctx)
    host, reports = manager.tool_preflight(manager.context_for(mirror))
    if not reports:
        typer.echo("No tool versions could be probed on the target.", err=True)
        raise typer.Exit(code=1)

    typer.echo(format_report(host, reports))
    problems = [r for r in reports if r.is_warning]
    if problems:
        typer.echo("")
        for report in problems:
            typer.echo(f"⚠ {report.describe()}")
        typer.echo(
            "\nThese are facts about the HOST, not about the repository.  "
            "sucoder does not manage these binaries: they live in the user's "
            "$HOME and are shared across targets.  Replacing a running, "
            "user-owned static binary is `mv` (replaces the directory entry, "
            "leaves running processes on the old inode), never `cp` over the "
            "top (ETXTBSY, or a partial write that breaks every session at "
            "once).  Config and auth are unaffected -- they live elsewhere "
            "(for `gh`, in ~/.config/gh/)."
        )
        raise typer.Exit(code=1)


@app.command("attach")
def attach(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    node: Optional[str] = typer.Option(
        None,
        "--node",
        help="Attach to a specific compute node (e.g. --node n0047.savio3).",
    ),
    via_srun: bool = typer.Option(
        False,
        "--via-srun",
        help=(
            "Reconnect by running 'srun --jobid=<JOB> --overlap --pty' on "
            "the login node instead of SSHing directly to the compute "
            "node.  Useful when (a) direct SSH login->compute is blocked "
            "by site policy, (b) the session's compute_node was not "
            "recorded, or (c) you need to be inside the job's cgroup "
            "for diagnostics.  SLURM targets only."
        ),
    ),
) -> None:
    """Reconnect to an existing remote agent session via tmux."""
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    settings = config.mirrors.get(mirror)

    # Apply --target overlay so `-T savio attach` works the same as
    # `-T savio collaborate`.  ``ctx`` is the typer.Context for this
    # subcommand (a click.Context subclass); use it directly rather
    # than ``click.get_current_context``, which raises under typer
    # >=0.21 (it no longer pushes onto Click's global stack).
    target = _get_active_target(ctx)
    if target is not None and settings is not None:
        from dataclasses import replace
        settings = replace(settings, remote=target)

    if target is None and settings is not None and settings.remote is None:
        # A local mirror: the session `collaborate` started on this
        # machine's tmux server, if any.
        _attach_local(mirror, node=node, via_srun=via_srun)
        return

    if not settings or not settings.remote:
        typer.echo("Mirror is not configured for remote execution.", err=True)
        raise typer.Exit(code=1)

    # Refuse incoherent --via-srun usage early, before any SSH / squeue
    # round-trips.  --via-srun is only meaningful for SLURM allocations
    # (it joins the job via srun --overlap), and it ignores --node
    # because srun routes via the jobid, not a hostname — passing both
    # is almost always a mistake we should surface rather than paper
    # over.
    if via_srun and settings.remote.slurm is None:
        typer.echo(
            "--via-srun requires a SLURM target.",
            err=True,
        )
        raise typer.Exit(code=1)
    if via_srun and node:
        typer.echo(
            "--via-srun ignores --node (srun routes via the jobid). "
            "Drop one of the two.",
            err=True,
        )
        raise typer.Exit(code=1)

    from .session import RemoteSession
    from .tunnel import SshControl

    _tgt_name = ((ctx.obj or {}).get("target_name") if ctx else None)
    session = RemoteSession.load(mirror, target_name=_tgt_name)
    if not session.login_node:
        typer.echo(
            "No active session found. Run 'sucoder collaborate' or "
            "'sucoder agents-run' first to establish a session.",
            err=True,
        )
        raise typer.Exit(code=1)

    remote = settings.remote
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    debug_ssh = _get_debug_ssh(ctx)
    x11_on, x11_explicit = _resolve_x11(remote, _get_x11_override(ctx), logger)

    # Say before the ssh that the remote tmux will nest in this one.
    state = tmux_env.detect()
    if state.inside:
        typer.echo(tmux_env.nested_remote_warning(state, what="the agent session"), err=True)

    if remote.host:
        from .executor import RemoteExecutor
        from typing import cast

        if node:
            typer.echo("--node requires a cluster target.", err=True)
            raise typer.Exit(code=1)
        executor = _build_executor(config, logger, dry_run=False, mirror_settings=settings,
                                   debug_ssh=debug_ssh, cli_ctx=cast(click.Context, ctx))
        assert isinstance(executor, RemoteExecutor)
        name = shlex.quote(f"sucoder-{mirror}")
        command = f"tmux attach-session -t {name} || tmux new-session -s {name}"
        argv = executor._build_ssh_command(["bash", "-c", command], allocate_tty=True)
        os.execvp("ssh", argv)
        return

    # For SLURM targets, attach to the compute node (via login node).
    # --node overrides the session's compute_node.  --via-srun stays
    # on the login node and steps into the allocation with `srun
    # --overlap`, so a missing compute_node is acceptable in that mode
    # (srun finds the node from the jobid).
    compute = node or session.compute_node
    srun_prefix = ""
    confined = remote.slurm is not None and remote.slurm.confined
    if confined:
        # A confined agent runs INSIDE its job cgroup; a direct SSH to the
        # compute node would land OUTSIDE it (the very escape confinement
        # exists to prevent).  So always join via `srun --overlap`, even
        # though compute_node is recorded.
        if node:
            # `--node` is meaningless once we route by jobid; the early
            # incoherence guard didn't fire (the user didn't pass
            # --via-srun), so say so rather than silently dropping it.
            typer.echo(
                "note: --node is ignored for a confined target "
                "(attach joins the job by id via srun --overlap).",
                err=True,
            )
        via_srun = True
    if remote.slurm is not None:
        # SLURM target: NEVER silently fall through to a login-node shell.
        # A bare login-node tmux masquerades as the agent session and
        # hides the fact that there's nothing to attach to (observed in
        # the field: `attach` spawned an empty shell on the login node
        # while the real allocation was elsewhere / gone).
        if not session.slurm_job_id:
            # No recorded job -- likely a stale session from before the
            # allocation succeeded (or a crash that didn't persist it).
            typer.echo(
                "No SLURM job recorded for this session -- nothing to "
                "attach to.  Run `sucoder collaborate` to start one.",
                err=True,
            )
            raise typer.Exit(code=1)
        if not (compute or via_srun):
            # We have a job id but no idea which node it landed on, and
            # the caller didn't ask to join via srun.  Refuse rather than
            # dropping onto the login node.
            typer.echo(
                f"SLURM job {session.slurm_job_id} is recorded but its "
                "compute node is unknown.  Re-run with `--via-srun` to "
                "join the allocation by jobid, or pass `--node <node>`.",
                err=True,
            )
            raise typer.Exit(code=1)

    # Ride the warm tunnel node rather than a stale mirror pin (SLURM only).
    _reconcile_login_node(remote, session, _tgt_name, logger, persist=False)

    # Each destination must use its own mux. A gateway ControlPath on an
    # ssh command addressed to the login/compute node executes on the
    # gateway instead, regardless of -J.
    gw_control = SshControl(
        gateway=remote.gateway,
        **remote.ssh_control_kwargs(),
        debug=debug_ssh,
    )
    ln_control = SshControl(
        gateway=session.login_node, **remote.ssh_control_kwargs(),
        jump_host=remote.gateway, jump_control=gw_control, debug=debug_ssh,
    )
    try:
        _connect_with_retry(gw_control, remote.gateway, logger, config=config)
        _connect_with_retry(ln_control, session.login_node, logger)
    except Exception as exc:
        detail = f"{exc}\n{getattr(exc, 'stderr', '') or ''}".strip()
        if remote.slurm is not None and session.slurm_job_id:
            _slurm_probe_failed(session.slurm_job_id, detail, _tgt_name)
        typer.echo(f"Failed to reach the login node: {detail}", err=True)
        raise typer.Exit(code=1) from exc
    attach_control = ln_control

    if remote.slurm is not None:
        # Verify the SLURM allocation is still ours before routing to
        # the compute node, so we don't attach to a node that now
        # belongs to someone else's job.
        assert session.slurm_job_id is not None
        try:
            job_state = _probe_slurm_job(
                ln_control, session.login_node, session.slurm_job_id, debug=debug_ssh,
            )
        except _SlurmProbeError as exc:
            _slurm_probe_failed(session.slurm_job_id, exc, _tgt_name)
        if job_state in ("RUNNING", "PENDING"):
            if via_srun:
                # Land on the login node; `srun --overlap` joins the
                # existing allocation and drops us on the compute node
                # *inside the job's cgroup*.  This is the recovery
                # path for orphaned sessions and for clusters that
                # block direct SSH to compute nodes.
                attach_target = session.login_node
                # With X11 on, the ssh forward terminates on the login
                # node; srun's native --x11 relays that DISPLAY into the
                # job step on the compute node.  Explicit requests only:
                # --x11 needs the cluster's Slurm X11 support, and the
                # default-on forwarding must not break attach where that
                # support is missing.
                srun_x11 = "--x11 " if (x11_on and x11_explicit) else ""
                srun_prefix = (
                    f"srun --jobid={shlex.quote(str(session.slurm_job_id))} "
                    f"--overlap {srun_x11}--pty "
                )
            else:
                assert compute is not None
                attach_target = compute
                attach_control = SshControl(
                    gateway=compute, **remote.ssh_control_kwargs(),
                    jump_host=session.login_node, jump_control=ln_control, debug=debug_ssh,
                )
        elif job_state is None:
            where = compute or f"jobid {session.slurm_job_id}"
            typer.echo(
                f"SLURM job {session.slurm_job_id} on {where} is "
                "gone -- the allocation has ended.\n"
                "Run `sucoder collaborate` to start a new one, or "
                "`sucoder release` to clear the stale session record.",
                err=True,
            )
            raise typer.Exit(code=1)
        else:
            typer.echo(
                f"SLURM job {session.slurm_job_id} is {job_state}; "
                "it is still recorded by the scheduler but is not ready to attach. Retry later.",
                err=True,
            )
            raise typer.Exit(code=1)
    else:
        # Genuine non-SLURM remote: attach on the login node.
        attach_target = session.login_node

    if confined:
        # Confined attach: dedicated `-L` socket + sanitized session name,
        # and NO `|| tmux new-session` fallback (which would spawn an
        # unconfined orphan on the login node).  `confined_attach_command`
        # already carries its own `srun --jobid --overlap --pty` prefix, so
        # `srun_prefix` is unused here.
        assert session.slurm_job_id is not None
        session_name, socket = confined_tmux_target(mirror)
        attach_cmd = shlex.join(
            confined_attach_command(
                session.slurm_job_id, session_name, socket,
                # srun --x11 only on explicit request (see srun_x11 above).
                x11=x11_on and x11_explicit,
            )
        )
    else:
        tmux_name = f"sucoder-{mirror}"
        # No `|| tmux new-session` fallback (issue 59).  A session the route
        # cannot *see* is not a session that is gone: on 2026-10-22 two live
        # unconfined servers listened in their nodes' host /tmp while every
        # `srun --overlap` step had a private job /tmp, and the fallback
        # would have handed the user a fresh empty shell named like the
        # agent's.  Fail, name the other route, and print the command that
        # starts a new session deliberately.
        other = (
            "without --via-srun (direct ssh to the node)" if via_srun
            else "with --via-srun (inside the job step)"
        )
        new_cmd = f"{srun_prefix}tmux new-session -s {tmux_name}"
        hint = (
            f"sucoder: no tmux session {tmux_name} visible by this route. "
            f"It may live where this route cannot see it; retry {other}. "
            f"To start a new one deliberately, run on {attach_target}: {new_cmd}"
        )
        attach_cmd = (
            f"{srun_prefix}tmux attach-session -t {shlex.quote(tmux_name)} "
            f"|| {{ echo {shlex.quote(hint)} >&2; exit 1; }}"
        )
    # Trusted forwarding (-Y semantics): untrusted X11 breaks many
    # clients and expires after ssh's 20-minute window.
    x11_opts = (
        ["-o", "ForwardX11=yes", "-o", "ForwardX11Trusted=yes"]
        if x11_on else []
    )
    os.execvp("ssh", [
        "ssh", "-t",
        *x11_opts,
        *attach_control.ssh_options(with_fallback=True),
        attach_target,
        attach_cmd,
    ])


@app.command("release")
def release(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="Mirror name defined in configuration.", shell_complete=_mirror_completion),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Skip the confirmation prompt.",
    ),
    keep_wip: bool = typer.Option(
        False,
        "--keep-wip",
        help="Leave the job's WIP snapshot ref on the mirror instead of "
             "retiring it with the job.",
    ),
    no_drain: bool = typer.Option(
        False,
        "--no-drain",
        help="Cancel without first asking the allocation's managed Codex "
             "state owner (slurm.codex_state) to drain.",
    ),
    drain_timeout: Optional[float] = typer.Option(
        None,
        "--drain-timeout",
        metavar="SECONDS",
        help="How long to wait for the owner's drain acknowledgement "
             "(default: checkpoint_timeout_seconds + 30 from slurm.codex_state; "
             "a stop that spends its full SIGTERM grace and then a full "
             "final capture can take longer and is reported unacknowledged, "
             "the release proceeding either way).",
    ),
    harness: Optional[str] = typer.Option(
        None,
        "--harness",
        help="The harness that was launched, when it is not the mirror's "
             "configured one; a managed Codex owner is drained only for a "
             "Codex launch.",
    ),
) -> None:
    """Cancel the SLURM allocation for this mirror and clear session state.

    Use after ``sucoder collaborate`` on a SLURM-backed target when
    you're done with the compute node.  Auto-cancel was deliberately
    removed from the agent wrapper and the backstop timer (so a
    transient agent failure can't tear down your allocation); this
    command is the explicit way to free the resources.

    A clean release also retires the job's WIP snapshot ref on the
    mirror (issue 14).  The snapshot exists for one case -- the job died
    with uncommitted work in a node-local clone that is now gone -- and a
    job released on purpose is not that case: the work was committed or
    deliberately abandoned.  Only *this job's* ref goes, never a glob over
    the mirror, and never on the sibling-detach path, where the job
    survives for co-resident mirrors.  ``--keep-wip`` opts out.

    With ``slurm.codex_state`` on and a Codex launch, the managed state
    owner on the allocation is asked to drain before anything is
    cancelled (docs/codex-local-state.org, "Clean exit and explicit
    release"): one line reports what it came to -- a sealed generation,
    a warm one only (a person holds the terminal), a crash candidate,
    the runner's failure with the last durable generation, or no
    acknowledgement within the bound -- and the release then proceeds in
    every case, since it is the user's cancellation instruction.  The
    sibling detach drains only the departing mirror's owner, before its
    tmux session is stopped; a detach that stops nothing requests
    nothing.  ``--no-drain`` skips the request.
    """
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    settings = config.mirrors.get(mirror)

    # ``ctx`` is the typer.Context for this subcommand and carries the
    # callback's obj; don't go through ``click.get_current_context``
    # (typer >=0.21 doesn't push onto Click's global stack).
    target = _get_active_target(ctx)
    if target is not None and settings is not None:
        from dataclasses import replace
        settings = replace(settings, remote=target)

    if not settings or not settings.remote:
        typer.echo("Mirror is not configured for remote execution.", err=True)
        raise typer.Exit(code=1)
    if settings.remote.slurm is None:
        typer.echo(
            f"Target for mirror {mirror} has no SLURM config; "
            "nothing to release.",
            err=True,
        )
        raise typer.Exit(code=1)

    from .session import RemoteSession
    from .tunnel import SshControl

    _tgt_name = ((ctx.obj or {}).get("target_name") if ctx else None)
    session = RemoteSession.load(mirror, target_name=_tgt_name)
    pending_job = RemoteSession.pending_replacement_job(session)
    job_id = session.slurm_job_id or pending_job
    if job_id is None:
        typer.echo(
            f"No SLURM allocation recorded for mirror {mirror}"
            f"{f' (target {_tgt_name})' if _tgt_name else ''}. "
            "Nothing to release.",
        )
        raise typer.Exit(code=0)

    compute_node = session.compute_node or "<unknown>"
    # A managed renewal retains the submitted successor, or the predecessor
    # still awaiting cancellation after promotion.  Release cancels that
    # recorded job too, after the session's own allocation.
    if pending_job == job_id:
        pending_job = None  # Retrying release after only the other job's cancel failed.
    # Other sessions co-resident on this node share the same job id.
    # Releasing must not scancel the allocation out from under them.
    siblings = RemoteSession.holders_of_job(
        job_id, exclude_key=session._session_key,
    )
    if not force:
        if siblings:
            prompt = (
                f"SLURM job {job_id} on {compute_node} is shared with "
                f"{', '.join(siblings)}. Detach mirror {mirror} (kill its "
                "agent) but keep the job alive for the others?"
            )
        else:
            prompt = (
                f"Cancel SLURM job {job_id} on {compute_node} for mirror "
                f"{mirror}?"
            )
            if not keep_wip:
                prompt += (
                    " Its WIP snapshot, if any, is retired too "
                    "(--keep-wip keeps it)."
                )
        if not _prompt_yes_no(prompt, default=False):
            typer.echo("Aborted.")
            raise typer.Exit(code=0)

    remote = settings.remote
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    debug_ssh = _get_debug_ssh(ctx)

    # Reuse / re-establish the gateway ControlMaster so scancel reaches the
    # cluster.  The round-robin gateway lands on a healthy login node, which
    # is all a cluster-wide scancel needs.
    gw_control = SshControl(
        gateway=remote.gateway,
        **remote.ssh_control_kwargs(),
        debug=debug_ssh,
    )
    try:
        _connect_with_retry(gw_control, remote.gateway, logger, config=config)
    except Exception as exc:  # noqa: BLE001  -- want broad fallback here
        typer.echo(f"Failed to reach gateway: {exc}" + _ssh_debug_hint(debug_ssh), err=True)
        raise typer.Exit(code=1) from exc

    # `scancel` is cluster-wide, so releasing does NOT need the mirror's
    # pinned login node (which may be wedged) -- we run it over the gateway
    # ControlMaster below.  A login-node hop is only needed to reach a
    # *compute* node's tmux in the sibling-detach branch, where it is
    # established best-effort.
    import subprocess as _sp

    def _forget_allocation(*, keep_replacement=False):
        # Clear the SLURM-specific session fields so future commands don't
        # think a stale allocation is still ours.  Keep login_node so
        # subsequent attaches can still resolve the gateway path.  Re-read
        # the record first: the drain below may have built a manager, whose
        # executor re-pins the login node or records the mirror root, and
        # saving the copy loaded above would revert that.
        current = RemoteSession.load(mirror, target_name=_tgt_name)
        current.slurm_job_id = None
        current.compute_node = None
        if not keep_replacement:
            current.replacement = None
        current.save()

    def _cancel_pending_replacement():
        # Keep the record until this cancel succeeds, including when the
        # session's own allocation has already been cancelled or detached.
        if pending_job is None:
            return True
        try:
            result = _run_remote_capture(
                gw_control, remote.gateway, f"scancel {shlex.quote(str(pending_job))}", debug=debug_ssh,
            )
            error = None if result.returncode == 0 else f"scancel returned {result.returncode}: {result.stderr.strip()}"
        except Exception as exc:  # noqa: BLE001 - retain the job for another release
            error = str(exc)
        if error is not None:
            typer.echo(
                f"Could not cancel the pending replacement job {pending_job} ({error}); "
                "keeping its record for another `sucoder release`.", err=True,
            )
            return False
        typer.echo(f"Cancelled the pending replacement job {pending_job} (a renewal in flight).")
        return True

    # Managed Codex state (docs/codex-local-state.org, "Clean exit and
    # explicit release"): both paths below stop the owner -- scancel ends
    # the allocation, the sibling detach kills the departing mirror's tmux
    # session -- so it is asked to drain first and the acknowledgement is
    # reported.  A sibling detach with no recorded compute node stops
    # nothing (it only forgets the allocation) and leaves the owner
    # running: no drain there.  Whatever the drain comes to, the release
    # proceeds exactly as before: it is the user's cancellation instruction.
    stops_owner = not siblings or bool(session.compute_node)
    # A replacement-only retry follows the pending cancel path directly;
    # building an unconfined manager without a session job could allocate anew.
    if stops_owner and not no_drain and session.slurm_job_id:
        drained = _release_drain(
            ctx, config, settings, session, mirror, job_id, logger, gw_control, remote,
            debug_ssh=debug_ssh, timeout_override=drain_timeout, harness=harness,
        )
        if drained is not None:
            typer.echo(drained)

    if siblings:
        # Another session still holds this job; detach this mirror rather
        # than cancelling the shared allocation.  Kill this mirror's tmux
        # session on the node (best effort) so its agent stops, but leave
        # the SLURM job running for the co-resident sessions.
        if session.compute_node:
            # Prefer the pinned login node as the jump to the compute node,
            # but fall back to the gateway (itself a login node) if that pin
            # is unreachable -- a wedged login node must not strand the
            # tmux-kill.  Best-effort throughout.
            jump_host, jump_control = remote.gateway, gw_control
            if session.login_node:
                ln_control = SshControl(
                    gateway=session.login_node,
                    **remote.ssh_control_kwargs(),
                    jump_host=remote.gateway,
                    jump_control=gw_control,
                    debug=debug_ssh,
                )
                try:
                    _connect_with_retry(ln_control, session.login_node, logger)
                    jump_host, jump_control = session.login_node, ln_control
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "login node %s unreachable (%s); routing the tmux-kill "
                        "through the gateway instead.", session.login_node, exc,
                    )
            cn_control = SshControl(
                gateway=session.compute_node,
                **remote.ssh_control_kwargs(),
                jump_host=jump_host,
                jump_control=jump_control,
                extra_options=[
                    "-o", "StrictHostKeyChecking=no",
                    "-o", "UserKnownHostsFile=/dev/null",
                ],
                debug=debug_ssh,
            )
            # Defensive: this sibling-detach branch is unreachable for a
            # confined target (each sbatch is its own job, so `siblings` is
            # always empty and the scancel branch runs instead).  But if it
            # were ever reached (shared-confined mode, hand-edited session),
            # a confined session lives on a dedicated `-L` socket under a
            # sanitized name -- the unconfined `sucoder-<mirror>` on the
            # default socket would target the wrong server and no-op.
            if remote.slurm is not None and remote.slurm.confined:
                session_name, socket = confined_tmux_target(mirror)
                tmux_kill = (
                    f"tmux -L {shlex.quote(socket)} kill-session "
                    f"-t {shlex.quote(session_name)}"
                )
            else:
                tmux_name = f"sucoder-{mirror}"
                tmux_kill = f"tmux kill-session -t {shlex.quote(tmux_name)}"
            kill_cmd = [
                "ssh", *cn_control.ssh_options(with_fallback=True),
                session.compute_node,
                f"{tmux_kill} 2>/dev/null || true",
            ]
            logger.debug("detach tmux command: %s", kill_cmd)
            _sp.run(kill_cmd, capture_output=True, text=True, check=False)
        typer.echo(
            f"Detached mirror {mirror} from SLURM job {job_id}; the "
            f"allocation stays alive for: {', '.join(siblings)}."
        )
        cancelled = _cancel_pending_replacement()
        _forget_allocation(keep_replacement=not cancelled)
        if not cancelled:
            raise typer.Exit(code=1)
        return

    # No siblings: cancel the job.  Run `scancel` over the gateway
    # ControlMaster (round-robin -> a *healthy* login node) rather than the
    # mirror's pinned login node, which may be wedged.  This mirrors the
    # `nodes` command, which runs `sinfo` on the gateway the same way;
    # `_run_remote_capture` adds BatchMode + a wall-clock timeout so a dead
    # mux fails fast instead of hanging.
    wip_ref = mirror_path = None
    if not keep_wip:
        # The snapshot lives on the shared mirror, whose root is the
        # target's (not the cluster's first target's: see the pane probe).
        root = str(getattr(remote, "mirror_root", "") or "~/mirrors")
        mirror_path = _remote_home_word(
            f"{root.rstrip('/')}/{settings.mirror_dirname}"
        )
        wip_ref = wip_job_ref(mirror, job_id)
    result = _run_remote_capture(
        gw_control, remote.gateway,
        _release_remote_command(job_id, mirror_path=mirror_path, wip_ref=wip_ref),
        debug=debug_ssh,
    )
    if result.returncode != 0:
        # scancel exits 0 even for a nonexistent job (just warns to stderr),
        # so a real non-zero here is an SSH/auth/timeout problem, not "no
        # such job".
        typer.echo(
            f"scancel returned {result.returncode}: {result.stderr.strip()}",
            err=True,
        )
        raise typer.Exit(code=1)

    typer.echo(f"Released SLURM job {job_id} on {compute_node}.")
    cancelled = _cancel_pending_replacement()
    _forget_allocation(keep_replacement=not cancelled)
    for line in (result.stdout or "").splitlines():
        mark, _, what = line.partition("\t")
        if mark == _WIP_RETIRED_MARK:
            typer.echo(f"Retired WIP snapshot {wip_ref} ({what.strip()}).")
    if result.stderr.strip():
        typer.echo(result.stderr.strip(), err=True)
    if not cancelled:
        raise typer.Exit(code=1)


def _release_drain(
    ctx: typer.Context, config: Config, settings: MirrorSettings, session, mirror: str, job_id: int,
    logger, gw_control, remote, *, debug_ssh: bool, timeout_override: Optional[float], harness: Optional[str],
) -> Optional[str]:
    """``release``'s drain of the managed Codex state owner: the outcome line, or None when nothing is managed.

    Only a target with ``slurm.codex_state`` enabled and a Codex launch
    have an owner to drain.  The launch's harness is the one the session
    recorded for a service launch, else the mirror's configured launcher,
    unless ``--harness`` names it (a TUI launched with ``--harness codex``
    on a mirror whose default is another harness leaves no record yet).
    On an unconfined target the job is probed first, over the gateway
    control the release already holds: building a manager there
    re-allocates a node when the recorded job has ended
    (``_ensure_slurm_node``), and a release must never allocate, so a job
    that is not RUNNING gets no request.  Nothing raised here reaches the
    caller -- the owner being unreachable is itself the outcome -- and the
    release proceeds.
    """
    slurm = remote.slurm
    state = slurm.codex_state if slurm is not None else None
    owner = session.managed_owner if isinstance(session.managed_owner, dict) else None
    if owner is not None and (state is None or owner.get("remote_isolated") is True and not state.enabled):
        from .config import CodexStateConfig
        state = CodexStateConfig(enabled=True)
    if state is None or not state.enabled:
        return None
    recorded = owner.get("command") if owner else (
        session.service_launch.get("command") if isinstance(session.service_launch, dict) else None)
    if harness:
        command = _agent_shorthand(harness)
    elif recorded:
        command = list(recorded)
    else:
        command = list(settings.agent_launcher.command)
    if _detect_agent_type(command) != AgentType.CODEX:
        logger.debug(
            "Not draining managed Codex state for %s: the launch's harness is %s, not codex "
            "(--harness codex says otherwise).", mirror, command[0] if command else "unset",
        )
        return None
    timeout = float(timeout_override) if timeout_override is not None else float(state.checkpoint_timeout_seconds + 30)
    try:
        if not slurm.confined:
            probe = _run_remote_capture(
                gw_control, remote.gateway,
                f"squeue --job {shlex.quote(str(job_id))} --noheader -o %T", debug=debug_ssh,
            )
            if probe.returncode != 0:
                why = (probe.stderr or "").strip() or f"exit {probe.returncode}"
                return (f"drain skipped: the state of job {job_id} could not be read ({why}), "
                        "and a release never allocates a node to ask")
            job_state = (probe.stdout or "").strip()
            if job_state != "RUNNING":
                return f"no managed run recorded: job {job_id} is {job_state or 'gone'}, so no owner can answer a drain"
        manager = _build_manager_for_mirror(config, logger, False, mirror, cli_ctx=cast(click.Context, ctx))
        report = manager.codex_state_drain(
            manager.context_for(mirror), job_id, mode="release", timeout_seconds=timeout,
            requester=f"sucoder release on {socket.gethostname()}",
        )
    except typer.Exit as exc:
        return (f"drain failed: the managed owner could not be reached (exit {exc.exit_code}); "
                "last durable generation unknown")
    except Exception as exc:  # noqa: BLE001  -- the release proceeds whatever the drain did
        return f"drain failed: {exc}; last durable generation unknown"
    return report.outcome


# Printed by the release round trip when the job's snapshot ref was deleted,
# followed by a tab and the snapshot's abbreviated hash and subject.  The
# hash is what lets a human undo a mistaken release: the commit stays in
# the mirror's object store until its next prune, two weeks by default.
_WIP_RETIRED_MARK = "SUCODER-WIP-RETIRED"


def _release_remote_command(
    job_id: int, *, mirror_path: Optional[str] = None, wip_ref: Optional[str] = None,
) -> str:
    """The one-round-trip shell that cancels *job_id* and retires its snapshot.

    A BRC login node charges ~10s per ssh session before the command even
    runs, so the ref delete rides in the same session as ``scancel``.  It
    runs only if ``scancel`` succeeded -- a job that could not be cancelled
    may still be writing that ref -- and its own failure never changes the
    exit status, which stays ``scancel``'s: the release did its job even if
    the tidying did not.  *mirror_path* is already shell-quoted (see
    :func:`_remote_home_word`); *wip_ref* is not.
    """
    cancel = f"scancel {shlex.quote(str(job_id))}"
    if not (mirror_path and wip_ref):
        return cancel
    ref = shlex.quote(wip_ref)
    git = f"git -C {mirror_path}"
    return (
        f"{cancel}; rc=$?; "
        f"if [ \"$rc\" -eq 0 ] && {git} rev-parse -q --verify {ref}'^{{commit}}' "
        f">/dev/null 2>&1; then "
        f"subj=$({git} log -1 --format='%h %s' {ref} 2>/dev/null); "
        f"{git} update-ref -d {ref} && printf '{_WIP_RETIRED_MARK}\\t%s\\n' \"$subj\"; "
        f"fi; exit \"$rc\""
    )


# Every remote round trip this module makes is timed into this logger, so a
# slow command leaves a record of *which* trip was slow (the file log always
# has it; -v puts it on the console).  It is wired up by ``setup_logger``.
_LOG = logging.getLogger("sucoder.remote")

# A refused session is a busy signal, not a broken tunnel: wait briefly and
# ask again.  Three tries over ~2.2s -- a session that is merely occupied
# frees up well inside that, and anything longer belongs to the caller's own
# retry, not to a loop that holds the terminal.
_BUSY_RETRY_ATTEMPTS = 3
_BUSY_RETRY_DELAY = 0.5


def _run_remote_capture(
    control, host: str, command: str, *, debug: bool = False, timeout: int = 30,
    sleep=time.sleep, retry_busy: bool = True,
) -> subprocess.CompletedProcess:
    """Run *command* on *host* over an established ControlMaster socket.

    Reuses the warm mux (``ControlMaster=auto`` via
    :meth:`SshControl.ssh_options`) so no re-auth is needed when the
    tunnel is already up.  ``BatchMode=yes`` is a post-auth safety belt:
    if the mux has died since :func:`_ensure_ssh_visible` brought it up,
    ssh fails fast instead of silently dropping to an interactive
    ``/dev/tty`` prompt (which a captured-output run would hang on).

    ``BatchMode`` blocks an interactive *prompt* but not a wedged TCP
    path (a zombie mux whose daemon answers ``-O check`` but whose
    connection is dead), so a wall-clock ``timeout`` bounds the run the
    way the probes in :mod:`sucoder.tunnel` do.  A timeout is returned as
    a synthetic non-zero ``CompletedProcess`` (exit 124) so the caller's
    return-code handling covers it.

    Returns the :class:`subprocess.CompletedProcess` (``check=False``);
    the caller decides what a non-zero exit means. Set ``retry_busy=False``
    for a command that must never be repeated after it could have run.
    ``sleep`` is injectable for tests.
    """
    from .tunnel import is_session_busy_error, session_lock

    ssh_cmd = ["ssh"]
    if debug:
        ssh_cmd.append("-v")
    # with_fallback: when the mux refuses a new session, ssh opens a fresh
    # connection to the host -- and for a jump-only login node (``ln003.brc``)
    # that direct dial dies with "Could not resolve hostname", because the
    # name only resolves inside the gateway.  Routing the fallback through
    # the jump host turns that hard failure into a working command, which
    # matters most here: the alternative is a full re-auth, and on this
    # gateway a re-auth can cost an OTP.
    ssh_cmd += [
        *control.ssh_options(with_fallback=True),
        "-o", "BatchMode=yes", host, command,
    ]

    def _once() -> subprocess.CompletedProcess:
        progress(host, command)
        started = time.monotonic()
        try:
            result = subprocess.run(
                ssh_cmd, capture_output=True, text=True, check=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", "replace")
            stderr = exc.stderr or ""
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", "replace")
            result = subprocess.CompletedProcess(
                ssh_cmd,
                124,
                stdout=stdout,
                stderr=f"{stderr.strip()}\ntimed out after {timeout}s (wedged tunnel?)".strip(),
            )
        _LOG.debug(
            "%s: %s -> exit %s in %.1fs",
            host, summarize_command(command), result.returncode,
            time.monotonic() - started,
        )
        return result

    # One session channel at a time per master (``MaxSessions 1``), and a
    # refusal means the slot is taken, not that the tunnel is broken: wait
    # for the holder and ask again.  The lock covers this process; the retry
    # covers everyone else -- another sucoder, an attached agent, the renew
    # loop.  Without it a refusal fell through to `_capture_over_tunnel`'s
    # reconnect, i.e. minutes of backoff and possibly an OTP, to recover
    # from a busy signal that clears in under a second.
    lock = session_lock(getattr(control, "socket_path", host))
    for attempt in range(1, _BUSY_RETRY_ATTEMPTS + 1):
        with lock:
            result = _once()
        # A command that EXITED ZERO already ran: `with_fallback=True` means
        # ssh answers a mux refusal by dialling the host directly, so the
        # refusal lands on stderr and the command still succeeds.  Retrying
        # on stderr alone therefore re-ran successful queries -- measured on
        # 2026-09-21 against a contended master, one `squeue` became three
        # (5.4s + 5.3s + 5.2s plus backoff, ~17s for a 5s query), and the
        # contention is the normal case: an attached agent holds the slot.
        # Only a command that actually FAILED is worth asking again.
        if (not retry_busy or result.returncode == 0
                or attempt == _BUSY_RETRY_ATTEMPTS
                or not is_session_busy_error(result.stderr or "")):
            return result
        _LOG.debug(
            "%s: master busy, retrying in %.1fs (attempt %d/%d)",
            host, _BUSY_RETRY_DELAY * attempt, attempt, _BUSY_RETRY_ATTEMPTS,
        )
        sleep(_BUSY_RETRY_DELAY * attempt)
    return result

# ssh's own "the transport failed" exit code, plus the synthetic one
# _run_remote_capture returns for a wedged tunnel.  Anything else is the
# *remote command* reporting failure over a working connection.
_SSH_TRANSPORT_RC = (255, 124)


def _capture_over_tunnel(
    control, host: str, command: str, *, logger, config=None,
    debug: bool = False, timeout: int = 30,
) -> subprocess.CompletedProcess:
    """Run *command* on *host*, authenticating only if the warm path fails.

    The obvious shape -- ``if not control.is_active(): connect()``, then run
    -- asks :meth:`SshControl.is_active` to prove the tunnel works by
    opening a session and running ``true``.  But on a BRC login node a
    session *open* costs ~10s of remote setup before the command is even
    exec'd (measured 2026-09-19: ``true``, ``echo``, ``squeue`` and ``tmux
    list-sessions`` all 9.4-10.0s over an already-warm master).  So a host
    that was perfectly reachable paid that toll twice to answer one
    ``tmux list-sessions``, and the probe cost as much as the work.

    :func:`_run_remote_capture` already passes ``BatchMode=yes``, so a dead
    mux fails fast and can never fall through to an interactive
    ``/dev/tty`` prompt.  That makes the work its own liveness probe: run
    the command, and treat only an *ssh-transport* failure -- not a
    non-zero exit from the remote command, which proves the tunnel fine --
    as the signal to bring the connection up and try once more.

    The expensive end-to-end probe still runs, inside
    :func:`_connect_with_retry`, but now only on the failure path, which is
    where it earns its keep: it is what distinguishes a zombie mux (re-auth
    needed) from a merely slow one (reuse).  Auth prompts stay visible
    because the fallback goes through ``_ensure_ssh_visible`` as before.
    """
    result = _run_remote_capture(
        control, host, command, debug=debug, timeout=timeout,
    )
    if not _needs_tunnel_setup(result):
        return result
    _connect_with_retry(control, host, logger, config=config)
    return _run_remote_capture(
        control, host, command, debug=debug, timeout=timeout,
    )


def _needs_tunnel_setup(result: Optional[subprocess.CompletedProcess]) -> bool:
    """True if *result* failed because of the ssh transport, not the command.

    A non-zero exit from the remote command is *proof the tunnel works* --
    ``tmux list-sessions`` on a host with no server is the common case --
    so re-authenticating on it would be both pointless and, on an OTP
    gateway, expensive.  Only ssh's own 255, our synthetic wedged-tunnel
    124, or a recognised transient transport marker mean the connection
    itself has to be rebuilt.  ``None`` stands for a probe that raised.
    """
    from .tunnel import is_transient_ssh_error

    if result is None:
        return True
    if result.returncode == 0:
        return False
    return (result.returncode in _SSH_TRANSPORT_RC
            or is_transient_ssh_error(result.stderr or ""))


def _try_remote_capture(control, host: str, command: str, **kwargs):
    """``_run_remote_capture`` that reports a raise as ``None``.

    Used for the parallel warm sweep: one host's exception must not cancel
    the pool and take the other hosts' answers with it.
    """
    try:
        return _run_remote_capture(control, host, command, **kwargs)
    except Exception:  # noqa: BLE001 -- retried serially by the caller
        return None


# Seconds one relaunch turn waits for a replacement's managed readiness
# before answering pending: the runner's placement timeout (90 s) and a
# restore's blocked bound (max(120 s, 4 x checkpoint_timeout) at the
# default 30 s), with room for the stores to be staged and verified.
_MANAGED_READINESS_BUDGET_SECONDS = 360.0
# Replacement jobs that failed readiness before the renewal stops
# submitting: each failure cancels its job and keeps the token, so the
# bound is what keeps a durable-side outage from leaking a stream of
# allocations; the old one stays held, drained, for the operator.
_MANAGED_REPLACEMENT_MAX_FAILURES = 3
# A replacement whose runner refused before placing a run writes no
# latest-run, so its status is never readable and readiness stays
# pending; past this long after sbatch answered, "no status" is a
# failure (the local-disk clone wait is bounded at five minutes and the
# runner's placement at 90 s, so a healthy launch has shown a state).
_MANAGED_NO_STATUS_BOUND_SECONDS = 900.0


def _renew_mirror_settings(mirror, config, ctx):
    """The mirror settings with renew's active named target applied."""
    from dataclasses import replace

    settings = config.mirrors.get(mirror)
    target = _get_active_target(ctx)
    return replace(settings, remote=target) if target is not None and settings is not None else settings


def _relaunch_session(mirror, config, ctx, logger, dry_run):
    """Re-allocate a fresh SLURM node and relaunch the agent detached.

    Clears the recorded job/node so the executor allocates anew (rather
    than adopting the slice we're replacing), rebuilds the manager (which
    re-allocates and re-arms the on-node deadline timer), and launches
    the agent in a *detached* tmux on the new node.  Returns the new job
    id, or ``None`` if anything failed.

    On the NFS-backed condo target the mirror persists across nodes, so
    no re-clone is needed; ``sync=False`` leaves the working tree exactly
    as the previous agent left it (it rehydrates from its handoff note).

    A recorded remote-control launch retains its command and model. Ordinary
    terminal sessions use the configured harness as before; their CLI command
    overrides are not persisted. Credentials and the prelude are rebuilt.

    A managed Codex owner (``session.managed_owner``, recorded by a launch
    with ``slurm.codex_state`` on) is replaced on its own sealed history by
    :func:`_relaunch_managed_session` on a confined target.  Elsewhere,
    and on a dry run, it is relaunched as any other session but with its
    command and model (never the configured default harness) and a fresh
    managed history, and the log says where the predecessor's generations
    are for an explicit continuation.
    """
    from .session import RemoteSession
    from .agent_mode import service_launch

    _tgt = ((ctx.obj or {}).get("target_name") if ctx else None)
    session = RemoteSession.load(mirror, target_name=_tgt)
    owner = session.managed_owner if isinstance(session.managed_owner, dict) else None
    overrides = {}
    if owner is not None:
        settings = _renew_mirror_settings(mirror, config, ctx)
        slurm = settings.remote.slurm if settings is not None and settings.remote is not None else None
        if slurm is not None and slurm.confined and not dry_run:
            return _relaunch_managed_session(mirror, config, ctx, logger, session, _tgt)
        logger.warning(
            "Mirror %s records a managed Codex owner, but %s: relaunching it with its command and "
            "model and a fresh managed history.  The predecessor's generations stay under "
            "%s/codex/%s/runs for an explicit `--codex-state-from RUN/GENERATION`.",
            mirror,
            "this is a dry run" if dry_run else "managed renewal is implemented for confined targets only",
            owner.get("durable_root"), owner.get("scope"),
        )
        overrides = {"command_override": list(owner.get("command") or []), "model_override": owner.get("model"),
                     "codex_remote_control": owner.get("remote_control")}
    try:
        launch = service_launch(session.service_launch)
    except ValueError as exc:
        logger.warning("Cannot renew invalid service launch: %s", exc)
        return None
    if launch is not None and not overrides:
        overrides = {"command_override": launch["command"], "model_override": launch["model"]}
    return _relaunch_unmanaged_session(mirror, config, ctx, logger, dry_run, session, overrides, _tgt)


def _relaunch_unmanaged_session(mirror, config, ctx, logger, dry_run, session, overrides, target_name):
    """The relaunch itself: a fresh allocation, the agent detached on it.

    The job and node are cleared first so ``_ensure_slurm_node`` does not
    adopt the slice being replaced; on a confined target ``replace_job``
    also excludes it from scheduler-name adoption.  The fields are restored
    if the launch fails before it records a job of its own, so ``attach`` and ``release`` still reach
    the old allocation (a launch that persisted a new id before failing
    keeps that id: the job is submitted and must stay findable).
    """
    from .session import RemoteSession

    old_job, old_node = session.slurm_job_id, session.compute_node
    session.slurm_job_id = None
    session.compute_node = None
    session.save()
    try:
        manager = _build_manager_for_mirror(
            config, logger, dry_run, mirror, cli_ctx=ctx,
        )
        mctx = manager.context_for(mirror)
        if old_job is not None and mctx.confined:
            overrides = dict(overrides, replace_job=old_job)
        manager.launch_agent(
            mctx,
            sync=False,
            detached=True,
            **overrides,
        )
    except Exception as exc:  # noqa: BLE001 - relaunch must not crash the loop
        logger.warning("relaunch failed: %s", exc)
        current = RemoteSession.load(mirror, target_name=target_name)
        if current.slurm_job_id is None and old_job is not None:
            current.slurm_job_id, current.compute_node = old_job, old_node
            current.save()
        return None
    return RemoteSession.load(mirror, target_name=target_name).slurm_job_id


def _relaunch_managed_session(mirror, config, ctx, logger, session, target_name):
    """Replace a managed Codex owner with a successor on its sealed generation.

    The renewal of docs/codex-local-state.org ("Planned renewal sequence"),
    as one transaction over ``session.replacement``
    (:class:`codex_state.ReplacementAttempt`), advanced one step per call
    so the renew loop's retries never submit twice and never lose the old
    allocation:

    1. A recorded replacement job is asked whether it is ready
       (``codex_state_readiness``: ``placed`` on exactly the token's
       generation).  Ready promotes it to the session's job, keeping the
       record until the old job's cancellation is confirmed.  Pending keeps both.
       Failed cancels that job -- ours, by id -- and keeps the token for a
       fresh submission next call, up to a bound.
    2. Without a record, the predecessor is drained in mode ``renew``.
       Only a sealed, stopped acknowledgement, or a run that had already
       exited cleanly with a sealed final generation, becomes the token;
       warm only (a person at the terminal), crash, failed and no answer
       defer -- the loop asks again while time remains and never starts a
       replacement from unknown live state.  A predecessor that has left
       the queue with no token obtained is lost: it is relaunched like an
       unmanaged session with the owner's command and a fresh history, and
       the log names where its generations are.
    3. With a token and no job, the replacement is launched detached with
       ``--restore`` on that generation, unattended (sealed only; pending
       work refuses), authorized to replace exactly the predecessor
       (``replace_job``); its job id lands in the record the moment
       ``sbatch`` answers.
    4. Then step 1 for the new job, within this call's readiness budget.

    Returns the new job id when the successor is ready, else None.
    """
    import datetime as _dt
    import socket as _socket
    from .codex_state import ReplacementAttempt, new_attempt_id, transfer_token_from_drain
    from .mirror import MirrorError
    from .session import RemoteSession

    def now() -> str:
        return _dt.datetime.now(_dt.timezone.utc).isoformat()

    owner = session.managed_owner
    old_job = session.slurm_job_id
    settings = _renew_mirror_settings(mirror, config, ctx)
    state = settings.remote.slurm.codex_state
    drain_timeout = float((state.checkpoint_timeout_seconds if state is not None else 30) + 30)
    overrides = {"command_override": list(owner.get("command") or []), "model_override": owner.get("model"),
                 "codex_remote_control": owner.get("remote_control")}

    attempt = None
    if session.replacement is not None:
        try:
            attempt = ReplacementAttempt.from_json(session.replacement)
        except ValueError as exc:
            logger.error(
                "Mirror %s has an unreadable replacement record (%s); not submitting a replacement "
                "until it is repaired or removed from the session file.", mirror, exc,
            )
            return None
        if attempt.state == "ready":
            if attempt.new_job != old_job:
                logger.error("Mirror %s's ready replacement record names job %s but the session names job %s; "
                             "not submitting until the record is reconciled.", mirror, attempt.new_job, old_job)
                return None
        elif attempt.old_job != old_job:
            logger.error(
                "Mirror %s's replacement record names job %s as the predecessor but the session names "
                "job %s; not submitting a replacement until the record is reconciled.",
                mirror, attempt.old_job, old_job,
            )
            return None

    try:
        manager = _build_manager_for_mirror(config, logger, False, mirror, cli_ctx=ctx)
    except Exception as exc:  # noqa: BLE001 - relaunch must not crash the loop
        logger.warning("relaunch failed: %s", exc)
        return None
    mctx = manager.context_for(mirror)

    # Finish a previous promotion before renewing the session's current job.
    if attempt is not None and attempt.state == "ready":
        try:
            predecessor_state = manager._confined_job_state(attempt.old_job)
        except MirrorError as exc:
            logger.warning("Cannot tell whether predecessor job %s is still allocated (%s); asking again next turn.",
                           attempt.old_job, exc)
            return None
        cancel_error = _cancel_managed_job(manager, attempt.old_job) if predecessor_state is not None else None
        if cancel_error is not None:
            attempt.failures.append(f"cancel: predecessor job {attempt.old_job}: {cancel_error}")
            attempt.updated_at = now()
            session.replacement = attempt.as_json()
            session.save()
            logger.warning("Predecessor job %s is still allocated (%s); retrying cancellation next turn.",
                           attempt.old_job, cancel_error)
            return None
        logger.info("Predecessor job %s is gone or its cancellation is confirmed; retiring the ready record.",
                    attempt.old_job)
        session.replacement = None
        session.save()
        attempt = None

    # 1. A replacement already submitted: is it ready?  Never submit another.
    if attempt is not None and attempt.new_job is not None:
        return _managed_replacement_turn(manager, mctx, session, attempt, logger)

    # 2. No token yet: drain the predecessor, or treat a vanished one as lost.
    if attempt is None:
        try:
            old_state = manager._confined_job_state(old_job)
        except MirrorError as exc:
            logger.warning("Cannot tell whether job %s is still allocated (%s); asking again next turn.", old_job, exc)
            return None
        if old_state is None:
            logger.warning(
                "Job %s is gone before its managed owner could be drained: relaunching with the owner's "
                "command and a fresh managed history.  Its generations stay under %s/codex/%s/runs%s for "
                "an explicit `--codex-state-from RUN/GENERATION`.",
                old_job, owner.get("durable_root"), owner.get("scope"),
                f"/{owner['run']}" if owner.get("run") else "",
            )
            return _relaunch_unmanaged_session(mirror, config, ctx, logger, False, session, overrides, target_name)
        try:
            report = manager.codex_state_drain(
                mctx, old_job, mode="renew", timeout_seconds=drain_timeout,
                requester=f"sucoder renew on {_socket.gethostname()}",
            )
        except MirrorError as exc:
            logger.warning("Draining job %s's managed owner failed (%s); asking again next turn.", old_job, exc)
            return None
        if report.run is None:
            logger.warning(
                "Job %s records no managed run (%s): relaunching with the owner's command and a fresh "
                "managed history.", old_job, report.outcome,
            )
            return _relaunch_unmanaged_session(mirror, config, ctx, logger, False, session, overrides, target_name)
        try:
            token = transfer_token_from_drain(report)
        except ValueError as why:
            logger.info("Job %s: %s; deferring the replacement (asked again next turn while time remains).", old_job, why)
            return None
        attempt = ReplacementAttempt(
            attempt=new_attempt_id(), old_job=old_job, old_node=session.compute_node, old_run=report.run,
            token=token, created_at=now(), updated_at=now(),
        )
        session.replacement = attempt.as_json()
        session.save()
        logger.info("Job %s drained: sealed generation %s (nonce %s); launching its replacement.",
                    old_job, token.selector, token.nonce)

    # 3. Token held, nothing submitted: launch the replacement.
    failure_count = sum(not failure.startswith("cancel:") for failure in attempt.failures)
    if failure_count >= _MANAGED_REPLACEMENT_MAX_FAILURES:
        try:
            old_state = manager._confined_job_state(old_job)
        except MirrorError as exc:
            logger.warning("Cannot tell whether job %s is still allocated (%s); asking again next turn.", old_job, exc)
            return None
        if old_state is None:
            # The predecessor is gone and its sealed generation could not
            # be continued: presence matters more than the history, which
            # stays durable for an explicit continuation.  The record is
            # retired first, or it would name a predecessor the session no
            # longer does.
            logger.warning(
                "Job %s is gone after %d failed replacements (%s): relaunching with the owner's command and a "
                "fresh managed history.  Generation %s stays under %s/codex/%s/runs for an explicit "
                "`--codex-state-from`.", old_job, failure_count, attempt.failures[-1],
                attempt.token.selector, owner.get("durable_root"), owner.get("scope"),
            )
            session.replacement = None
            session.save()
            return _relaunch_unmanaged_session(mirror, config, ctx, logger, False, session, overrides, target_name)
        logger.error(
            "Mirror %s: %d replacement attempts failed (%s); not submitting another.  Job %s stays "
            "allocated with its owner drained on generation %s: fix the cause and remove the replacement "
            "record from the session file, or `sucoder release` it.",
            mirror, failure_count, attempt.failures[-1], old_job, attempt.token.selector,
        )
        return None
    failure = None
    try:
        manager.launch_agent(
            mctx, sync=False, detached=True, codex_state_from=attempt.token.selector,
            codex_state_unattended=True, replace_job=old_job, **overrides,
        )
    except Exception as exc:  # noqa: BLE001 - relaunch must not crash the loop
        failure = str(exc)
        logger.warning("replacement launch failed: %s", exc)
    session = RemoteSession.load(mirror, target_name=target_name)
    try:
        attempt = ReplacementAttempt.from_json(session.replacement) if session.replacement is not None else None
    except ValueError:
        attempt = None
    if attempt is None:
        logger.error("Mirror %s's replacement record vanished during the launch; nothing more is submitted.", mirror)
        return None
    if attempt.new_job is None:
        attempt.failures.append(f"launch: {failure or 'no job was submitted'}")
        attempt.updated_at = now()
        session.replacement = attempt.as_json()
        session.save()
        return None

    # 4. Submitted: readiness within this turn's budget.
    return _managed_replacement_turn(manager, mctx, session, attempt, logger)


def _cancel_managed_job(manager, job_id):
    """Cancel a recorded job; None confirms success, otherwise the reason to retry."""
    try:
        result = manager.executor.run_agent(["scancel", str(job_id)], check=False, capture_output=True)
    except Exception as exc:  # noqa: BLE001 - keep the job recorded for another turn
        return str(exc)
    if result.returncode != 0:
        return f"scancel returned {result.returncode}: {(result.stderr or '').strip() or 'no error output'}"
    return None


def _managed_replacement_turn(manager, mctx, session, attempt, logger, clock=time.time):
    """Step 1 of :func:`_relaunch_managed_session`: the recorded replacement job's readiness.

    Pending with no status at all is bounded here by the time since the
    first RUNNING observation after each non-RUNNING state
    (``_MANAGED_NO_STATUS_BOUND_SECONDS``): a runner
    that refused before placing a run writes no ``latest-run``, so its
    job would otherwise read as pending on every turn and never be
    cancelled.  ``clock`` is the test seam.
    """
    import datetime as _dt
    from .codex_state import Readiness
    from .mirror import MirrorError

    new_job = attempt.new_job
    try:
        state = manager._confined_job_state(new_job)
    except Exception as exc:  # noqa: BLE001 - a failed probe is not absence
        logger.warning("Cannot tell whether replacement job %s is running (%s); asking again next turn.", new_job, exc)
        return None
    if state == "RUNNING" and attempt.running_since is None:
        attempt.running_since = clock()
        session.replacement = attempt.as_json()
        session.save()
    elif state != "RUNNING" and attempt.running_since is not None:
        attempt.running_since = None
        session.replacement = attempt.as_json()
        session.save()
    try:
        result = manager.codex_state_readiness(
            mctx, new_job, attempt.token, budget_seconds=_MANAGED_READINESS_BUDGET_SECONDS,
        )
    except MirrorError as exc:
        logger.warning("Cannot tell whether replacement job %s is ready (%s); asking again next turn.", new_job, exc)
        return None
    if result.outcome == "pending" and result.no_status and attempt.running_since is not None:
        age = clock() - attempt.running_since
        if age >= _MANAGED_NO_STATUS_BOUND_SECONDS:
            result = Readiness(
                "failed", f"no managed run recorded {age:.0f} s after first RUNNING: the runner never placed one "
                          "(a refused launch writes no latest-run); see the job's log under ~/.cache/sucoder",
            )
    stamp = _dt.datetime.now(_dt.timezone.utc).isoformat()
    if result.ready:
        session.slurm_job_id = new_job
        session.compute_node = attempt.new_node
        attempt.state, attempt.updated_at = "ready", stamp
        session.replacement = attempt.as_json()
        session.save()
        cancel_error = _cancel_managed_job(manager, attempt.old_job)
        if cancel_error is None:
            session.replacement = None
            session.save()
            logger.info("Replacement job %s owns the managed history now (%s); job %s's cancellation is confirmed.",
                        new_job, result.reason, attempt.old_job)
        else:
            attempt.failures.append(f"cancel: predecessor job {attempt.old_job}: {cancel_error}")
            session.replacement = attempt.as_json()
            session.save()
            logger.warning("Replacement job %s owns the managed history now (%s); predecessor job %s is still "
                           "allocated (%s).  Keeping the ready record for cancellation on the next poll or release.",
                           new_job, result.reason, attempt.old_job, cancel_error)
        return new_job
    if result.outcome == "pending":
        attempt.updated_at = stamp
        session.replacement = attempt.as_json()
        session.save()
        logger.info("Replacement job %s is not ready yet (%s); job %s stays; asking again next turn.",
                    new_job, result.reason, attempt.old_job)
        return None
    logger.warning(
        "Replacement job %s failed readiness: %s.  Cancelling it; generation %s stays sealed and durable, "
        "and a new replacement can be submitted once cancellation is confirmed.", new_job, result.reason, attempt.token.selector,
    )
    if not result.reason.startswith(f"job {new_job} left the queue"):
        cancel_error = _cancel_managed_job(manager, new_job)
        if cancel_error is not None:
            attempt.failures.append(f"cancel: job {new_job}: {cancel_error}")
            attempt.state, attempt.updated_at = "submitted", stamp
            session.replacement = attempt.as_json()
            session.save()
            logger.warning("Failed replacement job %s is still allocated (%s); keeping it recorded and retrying "
                           "cancellation next turn.", new_job, cancel_error)
            return None
    attempt.failures.append(f"job {new_job}: {result.reason}")
    attempt.state, attempt.new_job, attempt.new_node, attempt.updated_at = "drained", None, None, stamp
    attempt.running_since = None
    session.replacement = attempt.as_json()
    session.save()
    return None


def _reconcile_ready_record(session, scancel, logger):
    """Retry a promoted predecessor's cancellation once per poll, including HOLD."""
    from .codex_state import ReplacementAttempt
    from .session import RemoteSession

    record = session.replacement
    if not isinstance(record, dict) or record.get("state") != "ready" or record.get("new_job") != session.slurm_job_id:
        return
    try:
        attempt = ReplacementAttempt.from_json(record)
        if attempt.old_job == session.slurm_job_id:
            return
        result = scancel(attempt.old_job)
        if result.returncode != 0:
            logger.warning("Predecessor job %s cancellation returned %s: %s; keeping the ready record for next poll.",
                           attempt.old_job, result.returncode, (result.stderr or "").strip())
            return
        # Cancellation can overlap release or a new renewal. Retire only
        # the same record on the latest session, preserving its allocation.
        session = RemoteSession.load(session.mirror_name, target_name=session.target_name)
        record = session.replacement
        if (not isinstance(record, dict) or record.get("attempt") != attempt.attempt
                or record.get("new_job") != attempt.new_job):
            return
        session.replacement = None
        session.save()
        logger.info("Predecessor job %s's cancellation is confirmed; retired the ready record.", attempt.old_job)
    except Exception as exc:  # noqa: BLE001 - cleanup must not block renewal
        logger.warning("Could not reconcile the ready replacement record (%s); asking again next poll.", exc)


@app.command("renew")
def renew(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(
        None, help="Mirror name defined in configuration.",
        shell_complete=_mirror_completion,
    ),
    drain_minutes: int = typer.Option(
        20, "--drain-minutes",
        help="Start a proactive re-allocation this many minutes before --time.",
    ),
    poll_interval: int = typer.Option(
        60, "--poll-interval",
        help="Seconds between SLURM job-state probes.",
    ),
    checkpoint_grace: int = typer.Option(
        60, "--checkpoint-grace",
        help="Seconds to let the agent commit/push after the drain nudge.",
    ),
    once: bool = typer.Option(
        False, "--once",
        help="Run a single probe/act cycle and exit (for cron-driven renewal "
             "or smoke checks); pair with --poll-interval 0.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print commands without executing."),
) -> None:
    """Keep a persistent SLURM session alive across allocation turnover.

    Monitors the current allocation and, as it nears its courtesy
    ``--time`` (or if it vanishes at a maintenance reboot), re-allocates
    a fresh node and relaunches the agent in a *detached* tmux.  Reattach
    any time with ``sucoder attach``; stop with Ctrl-C (the allocation is
    left running) or ``sucoder release`` (frees it).

    Requires an existing ``sucoder collaborate`` session on a SLURM
    target.  A transient probe failure (SSH blip) never triggers a
    relaunch -- only a successful probe reporting the job gone/terminal
    does.
    """
    mirror = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    settings = config.mirrors.get(mirror)
    target = _get_active_target(ctx)
    if target is not None and settings is not None:
        from dataclasses import replace
        settings = replace(settings, remote=target)
    if not settings or not settings.remote or settings.remote.slurm is None:
        typer.echo("renew requires a SLURM-backed remote target.", err=True)
        raise typer.Exit(code=1)

    from .session import RemoteSession
    from .tunnel import SshControl, TunnelError
    from .renew import JobStatus, RenewSettings, parse_time_left, run_renew_loop
    from .agent_mode import SERVICE_LAUNCH_PROBE_SH, service_launch
    from .mirror import confined_tmux_target

    _tgt_name = ((ctx.obj or {}).get("target_name") if ctx else None)
    session = RemoteSession.load(mirror, target_name=_tgt_name)
    if not session.slurm_job_id or not session.login_node:
        typer.echo(
            f"No live SLURM session for mirror {mirror}. "
            "Run `sucoder collaborate` first.",
            err=True,
        )
        raise typer.Exit(code=1)

    remote = settings.remote
    confined = remote.slurm is not None and remote.slurm.confined
    logger = setup_logger(f"sucoder.{mirror}", config.log_dir, verbose)
    debug_ssh = _get_debug_ssh(ctx)
    # Ride the warm tunnel node rather than a stale mirror pin.
    _reconcile_login_node(remote, session, _tgt_name, logger)
    login_node = session.login_node

    # Establish (or reuse) the gateway + login-node ControlMasters once;
    # probe/scancel multiplex through them for the life of the loop.
    gw_control = SshControl(
        gateway=remote.gateway, **remote.ssh_control_kwargs(), debug=debug_ssh,
    )
    ln_control = SshControl(
        gateway=login_node, **remote.ssh_control_kwargs(),
        jump_host=remote.gateway, jump_control=gw_control, debug=debug_ssh,
    )
    try:
        _connect_with_retry(gw_control, remote.gateway, logger, config=config)
        _connect_with_retry(ln_control, login_node, logger)
    except TunnelError as exc:
        typer.echo(f"Failed to reach the cluster: {exc}" + _ssh_debug_hint(debug_ssh), err=True)
        raise typer.Exit(code=1) from exc

    mode_checked = set()

    def probe(job_id):
        cur = RemoteSession.load(mirror, target_name=_tgt_name)
        if cur.slurm_job_id == job_id and not dry_run:
            _reconcile_ready_record(cur, scancel, logger)
        cmd = f"squeue --job {shlex.quote(str(job_id))} -h -o '%T|%L'"
        result = _run_remote_capture(ln_control, login_node, cmd, debug=debug_ssh)
        if result.returncode != 0:
            logger.debug("probe failed rc=%s: %s", result.returncode, result.stderr.strip())
            return JobStatus(ok=False)
        line = result.stdout.strip()
        if not line:
            return JobStatus(ok=True, state=None)  # job no longer queued
        state, _, left = line.partition("|")
        if state.strip() == "RUNNING" and job_id not in mode_checked:
            # Live metadata heals records adopted by scheduler name, including
            # CLI overrides that were never present in config.yaml (ledger 4).
            cur = RemoteSession.load(mirror, target_name=_tgt_name)
            name, socket = confined_tmux_target(mirror)
            query = shlex.join([
                "bash", "-c", SERVICE_LAUNCH_PROBE_SH, "_",
                name if confined else f"sucoder-{mirror}", socket if confined else "",
            ])
            if confined:
                query = (
                    f"TMPDIR=/tmp srun --jobid={job_id} --overlap --quiet --chdir=/tmp "
                    + query
                )
                metadata = _run_remote_capture(ln_control, login_node, query, debug=debug_ssh)
            elif cur.compute_node:
                cn = SshControl(
                    gateway=cur.compute_node, **remote.ssh_control_kwargs(),
                    jump_host=login_node, jump_control=ln_control,
                    extra_options=["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null"],
                    debug=debug_ssh,
                )
                metadata = _run_remote_capture(cn, cur.compute_node, query, debug=debug_ssh)
            else:
                return JobStatus(ok=False)
            if metadata.returncode != 0:
                logger.warning("Cannot inspect job %s's launch mode; renewal will retry.", job_id)
                return JobStatus(ok=False)
            cur = RemoteSession.load(mirror, target_name=_tgt_name)
            if cur.slurm_job_id != job_id:
                return JobStatus(ok=False)  # Another launcher replaced the record.
            try:
                launch = service_launch(metadata.stdout)
                # New panes set their marker asynchronously. Keep a launch
                # saved by submission while that pane is still starting.
                launch = launch or service_launch(cur.service_launch)
            except ValueError as exc:
                logger.warning("Cannot inspect service launch: %s", exc)
                return JobStatus(ok=False)
            cur.service_launch = launch
            cur.save()
            mode_checked.add(job_id)
            if launch is not None:
                typer.echo(
                    "Remote-control service: renewal restarts the server. Checkpoint requests "
                    "are sentinel files, not chat messages; active chats are not automatically resumed."
                )
        return JobStatus(
            ok=True, state=state.strip() or None, mins_left=parse_time_left(left),
        )

    def scancel(job_id):
        return _run_remote_capture(
            ln_control, login_node, f"scancel {shlex.quote(str(job_id))}", debug=debug_ssh,
        )

    def request_checkpoint():
        cur = RemoteSession.load(mirror, target_name=_tgt_name)
        if cur.service_launch is not None:
            logger.info(
                "Writing the remote-control checkpoint sentinel; use the connected "
                "Codex client to checkpoint active chats."
            )
        msg = "renew: re-allocation imminent -- commit, push, write handoff now"
        write = (
            'mkdir -p "$HOME/.cache/sucoder" && '
            f'printf %s {shlex.quote(msg)} > "$HOME/.cache/sucoder/renew-requested"'
        )
        if confined:
            # The sentinel lives on NFS $HOME (visible from the login node)
            # and the confined agent polls it from inside its cgroup -- no
            # compute-node SSH (which would land OUTSIDE the cgroup) needed.
            _run_remote_capture(ln_control, login_node, write, debug=debug_ssh)
            return
        cur = RemoteSession.load(mirror, target_name=_tgt_name)
        node = cur.compute_node
        if not node:
            return
        cn = SshControl(
            gateway=node, **remote.ssh_control_kwargs(),
            jump_host=login_node, jump_control=ln_control,
            extra_options=[
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
            ],
            debug=debug_ssh,
        )
        _run_remote_capture(cn, node, write, debug=debug_ssh)

    def _log(message):
        logger.info(message)
        typer.echo(message)

    rs = RenewSettings(
        poll_interval=poll_interval,
        drain_minutes=drain_minutes,
        checkpoint_grace=checkpoint_grace,
    )
    typer.echo(
        f"Renewing mirror {mirror}: watching job {session.slurm_job_id} on "
        f"{session.compute_node or '?'} (drain {drain_minutes}m, poll "
        f"{poll_interval}s). Ctrl-C to stop."
    )
    try:
        run_renew_loop(
            session.slurm_job_id, rs,
            probe=probe,
            relaunch=lambda: _relaunch_session(mirror, config, ctx, logger, dry_run),
            scancel=scancel,
            request_checkpoint=request_checkpoint,
            log=_log,
            max_iterations=1 if once else None,
        )
    except KeyboardInterrupt:
        typer.echo(
            "\nrenew stopped; the allocation is left running "
            "(`sucoder release` to free it)."
        )


# SLURM partition names are alphanumeric plus `_`, `-`, `.`; a comma lets
# `sinfo -p` take a list (e.g. `savio3,savio4_htc`).  Restricting to this
# set (and rejecting a leading `-`) keeps shell metacharacters out and
# stops a value being mistaken for an `sinfo` option.
# `\Z` (not `$`) so a trailing newline can't sneak through.
_PARTITION_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_,.-]*\Z")


def _observation_output(ctx, operation, timeout, **flags):
    from .observation_cli import dispatch, exit_code
    obj = ctx.obj or {}
    value = dispatch(dict(operation=operation, timeout=timeout,
                          config=obj.get("observation_config"), target=obj.get("target_name"),
                          relay=ctx.parent is not None and ctx.parent.info_name == "relay", **flags))
    typer.echo(json.dumps(value, ensure_ascii=True))
    raise typer.Exit(exit_code(value))


@app.command("context")
def context(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Inspect this local git workspace."),
    timeout: int = typer.Option(5, "--timeout", min=1, max=30),
) -> None:
    """Observe local workspace identity without allocation or relay setup."""
    if not json_output:
        raise typer.BadParameter("context requires --json")
    _observation_output(ctx, "session_context", timeout)


@app.command("sessions")
def sessions(
    ctx: typer.Context,
    fast: bool = typer.Option(
        False, "--fast",
        help="Skip the per-job tmux probe (faster; no 'agent exited' reporting).",
    ),
    login_nodes: bool = typer.Option(
        True, "--login-nodes/--no-login-nodes",
        help="Ask each login node for SuCoder tmux sessions. "
             "--no-login-nodes skips that sweep; sessions there are then "
             "reported as not inspected, never as absent.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Bounded noninteractive observation."),
    timeout: int = typer.Option(30, "--timeout", min=1, max=45, help="JSON observation budget in seconds."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
) -> None:
    """List every SuCoder job on the configured clusters, with its state.

    Enumerated from ``squeue``, not from the session files.  Those hold one
    job id per (mirror, target), so a file-driven listing shows exactly the
    jobs that are *not* the problem; the ones worth finding are those a file
    has lost -- overwritten by a later launch, unreadable, or written under a
    different ``-T`` spelling.  They are unreachable by ``attach``,
    ``release`` and ``renew``, which all resolve through the same file, and
    only ``scancel`` can touch them.  They are flagged ``no session record``.
    The reverse sweep flags records naming jobs the scheduler has forgotten.

    Targets with the same verified SSH route through a gateway share a
    query, then are sorted by partition/account/qos. Groups whose route
    cannot be verified are left uninspected. No ``-T`` is needed.

    Unless ``--fast``, each job's tmux pane is probed for what is actually
    running in it.  A confined job's window ends in ``exec bash -l``, so it
    outlives the agent by design and the allocation runs to its full
    ``--time`` afterwards; a live tmux session therefore does not mean a live
    agent, and ``agent exited`` is the only signal that says so.  Read-only
    throughout: nothing here submits, cancels or writes.
    """
    from .session import RemoteSession
    from .sessions_report import (
        LOGIN_SESSION_PANES_SH, SQUEUE_FORMAT, build_report, fuse_scripts,
        group_targets_by_cluster, parse_squeue, render_report, split_fused,
    )  # noqa: F401 -- PANE_PROBE_SH is imported by the probe helper

    if json_output is True:
        _observation_output(ctx, "list_sessions", timeout, fast=fast, login_nodes=login_nodes)
        return
    config = _get_config(ctx)
    _delegate_to_session_relay(config, "sessions", [
        *(["--fast"] if fast else []), "--login-nodes" if login_nodes else "--no-login-nodes",
        *(["--verbose"] if verbose else []),
    ])
    if not config.targets:
        typer.echo("No targets configured; nothing to list.", err=True)
        raise typer.Exit(code=0)

    logger = setup_logger("sucoder.sessions", config.log_dir, verbose)
    debug_ssh = _get_debug_ssh(ctx)
    # Every round trip announces itself: this listing is minutes of waiting
    # on ~8s session opens, and silence for that long is indistinguishable
    # from a hang -- which is what it was reported as.
    set_progress(True)
    probed = not fast
    report, _hosts = _collect_sessions(
        config, probed=probed, login_nodes=login_nodes, logger=logger, debug_ssh=debug_ssh,
    )
    typer.echo(render_report(report, probed=probed).rstrip("\n"))
    if report.uninspected:
        typer.echo(
            f"! not inspected: {', '.join(report.uninspected)}; sessions there are unknown, "
            "not absent." + _unavailable_hint(config), err=True,
        )
        raise typer.Exit(code=EXIT_UNAVAILABLE)


@app.command("attention")
def attention(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Print the collected statuses as JSON."),
    tmux_line: bool = typer.Option(
        False, "--tmux",
        help="Print one status-bar line from the cache that --watch keeps; never connects.",
    ),
    cached: bool = typer.Option(
        False, "--cached",
        help="List from the cache that --watch keeps instead of collecting; never connects.",
    ),
    show_all: bool = typer.Option(
        False, "--all", help="Also show older ended sessions in the table (default cutoff: 48 hours).",
    ),
    local_only: bool = typer.Option(
        False, "--local-only", help="Read only this host's records; skip the clusters.",
    ),
    watch: int = typer.Option(
        0, "--watch", min=0, metavar="SECONDS",
        help="Collect every SECONDS, refresh the cache and run attention.notify_command "
             "for sessions that start waiting. Uses warm connections only; never prompts.",
    ),
    cache: Optional[Path] = typer.Option(
        None, "--cache", help="Cache file (default ~/.sucoder/attention.json). Local --cached and "
                              "--tmux reads also accept SUCODER_ATTENTION_CACHE.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
) -> None:
    """Which agent sessions need you: waiting, idle, working, ended.

    Reads the status records that SuCoder-launched Claude sessions write
    when ``attention.hooks`` is enabled (docs/attention.org): this host's
    agent account's ``~/.sucoder/attention/`` and, unless --local-only,
    the same directory on every configured cluster, one round trip each.
    Sessions waiting on you sort first.  Read-only on every host.

    On an account with ``session_relay``, everything but --local-only and
    --tmux runs as the relay's user, whose connections and cache it uses.
    """
    import time as _time

    from .attention import cache_payload, render_json, render_table, render_tmux, statuses_from_cache

    if sum(bool(x) for x in (tmux_line, cached, watch)) > 1:
        raise typer.BadParameter("choose one of --tmux, --cached and --watch")
    if ctx.meta.get("attention_cached") and not cached:
        # An option value that looks like a flag must never skip startup for
        # a collection. Use --cache=--cached for a file literally so named.
        raise typer.BadParameter("use --cache=--cached for a file named --cached")
    # A reader's override must never redirect a collection or a relay read.
    cache_path = cache or Path.home() / ".sucoder" / "attention.json"
    override = os.environ.get("SUCODER_ATTENTION_CACHE")
    if cache is None and override and (tmux_line or cached) and "relay_caller" not in (ctx.obj or {}):
        cache_path = Path(override)
    if tmux_line:
        typer.echo(_attention_tmux_line(cache_path, render_tmux, statuses_from_cache))
        return
    config = _get_config(ctx)
    if _session_relay_applies(config) and not local_only:
        if watch:
            typer.echo(f"attention --watch runs as {config.session_relay.user}, who holds the "
                       "cluster connections; use --local-only to watch this account's records.", err=True)
            raise typer.Exit(code=2)
        if cache is not None:
            typer.echo("attention: --cache is not relayed; the relay reads its own cache.", err=True)
            raise typer.Exit(code=2)
        _delegate_to_session_relay(config, "attention", [
            *(["--json"] if json_output else []), *(["--cached"] if cached else []),
            *(["--all"] if show_all else []),
            *(["--verbose"] if verbose else []),
        ])
    # --all changes the table only. JSON always includes every session and
    # marks stale ended rows according to the configured display cutoff.
    hours = 0 if show_all and not json_output else config.attention.ended_ttl_hours
    if cached:
        _attention_print_cached(cache_path, json_output=json_output, ended_ttl_hours=hours)
        return
    logger = setup_logger("sucoder.attention", config.log_dir, verbose)
    debug_ssh = _get_debug_ssh(ctx)
    if not watch:
        inventory: Dict[str, Any] = {}
        statuses, errors = _collect_attention(
            config, local_only=local_only, warm_only=False, logger=logger, debug_ssh=debug_ssh,
            inventory=inventory,
        )
        now = _time.time()
        payload = cache_payload(statuses, errors=errors, now=now, inventory=inventory or None)
        _write_attention_cache(cache_path, payload)
        if json_output:
            typer.echo(render_json(payload, now, ended_ttl_hours=hours, indent=2))
        else:
            typer.echo(render_table(statuses, now, ended_ttl_hours=hours))
        for line in errors:
            typer.echo(f"! {line}", err=True)
        if errors:
            raise typer.Exit(code=EXIT_UNAVAILABLE)
        return
    _attention_watch(config, watch, cache_path, local_only=local_only, logger=logger,
                     debug_ssh=debug_ssh, json_output=json_output, ended_ttl_hours=hours)


def _attention_print_cached(path: Path, *, json_output: bool, ended_ttl_hours: int) -> None:
    """The watcher's last collection, as collected; says how old it is."""
    import time as _time

    from .attention import format_age, render_json, render_table, statuses_from_cache

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except PermissionError as exc:
        typer.echo(f"Cannot read attention cache at {path}: {exc.strerror}", err=True)
        raise typer.Exit(code=EXIT_UNAVAILABLE) from exc
    except (OSError, ValueError):
        typer.echo(f"No attention cache at {path}; is `sucoder attention --watch` running?", err=True)
        raise typer.Exit(code=EXIT_UNAVAILABLE)
    now = _time.time()
    collected = payload.get("collected_at")
    age = now - collected if isinstance(collected, (int, float)) else None
    if json_output:
        typer.echo(render_json(payload, now, ended_ttl_hours=ended_ttl_hours, indent=2))
    else:
        typer.echo(f"(cached {format_age(age)} ago)")
        typer.echo(render_table(statuses_from_cache(payload), now, ended_ttl_hours=ended_ttl_hours))
        for line in payload.get("errors") or []:
            typer.echo(f"! {line}", err=True)


def _attention_local_dir(config) -> Path:
    """The agent account's record directory on this host."""
    from .attention import DIR_ENV, RECORD_DIR

    override = os.environ.get(DIR_ENV)
    if override:
        return Path(override)
    try:
        home = Path(pwd.getpwnam(config.agent_user).pw_dir)
    except KeyError:
        home = Path.home()
    return home / RECORD_DIR


def _collect_attention(config, *, local_only: bool, warm_only: bool, logger, debug_ssh, inventory=None):
    """``(statuses, errors)`` from this host and, unless *local_only*, each cluster.

    The clusters come from one capture (sucoder.inventory, issue 172): one
    round trip per query group, whose targets share an ``ssh -G``
    resolution, returns squeue, the remote's user and Slurm cluster and the
    hook records.  Each running allocation is one row, with its scheduler
    source, job ID, classification and hook binding.  *inventory*, a dict,
    receives the capture's sessions view for the cache and ``--json``.
    *warm_only* uses existing connections and never authenticates, for the
    unattended watcher.
    """
    from . import inventory as inv
    from .attention import (
        RECORD_SUFFIX, mark_untracked, merge_statuses, parse_listing, parse_record,
        synthesize_idle_waits,
    )
    from .sessions_report import group_targets_by_cluster, login_hosts_for

    statuses = []
    errors: List[str] = []
    live = _attention_local_live(config, logger)
    local_dir = _attention_local_dir(config)
    try:
        for path in sorted(local_dir.glob(f"*{RECORD_SUFFIX}")):
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as handle:
                    text = handle.read(70000)
            except OSError as exc:
                errors.append(f"local: could not read {path.name} ({exc.strerror})")
                continue
            statuses.append(parse_record(path.name[: -len(RECORD_SUFFIX)], text, source="local"))
    except OSError as exc:
        errors.append(f"local: could not list {local_dir} ({exc.strerror})")
    capture = None
    cluster: list = []
    if not local_only and config.targets:
        from .attention import live_from_tmux, records_and_live_sh, split_records_and_live
        from .sessions_report import LOGIN_SESSION_SH

        capture = _attention_capture(config, warm_only=warm_only, logger=logger, debug_ssh=debug_ssh)
        errors.extend(inv.query_errors(capture))
        # A login-node target's records in a shared $HOME stay on the login
        # path, exactly as before the inventory.
        cluster, others = inv.split_records(capture)
        statuses.extend(others)
        mirror_tokens = {name: _sanitize_session_token(name) for name in config.mirrors}
        _, schedulerless = group_targets_by_cluster(config.targets)
        for label in schedulerless:
            remote = config.targets[label]
            hosts = login_hosts_for(label, remote, {})
            host = (hosts[0] if hosts else "") or getattr(remote, "gateway", None) or ""
            if not host:
                continue
            # The records and the host's tmux, in one round trip: running
            # sessions with no record are shown as untracked.
            script = records_and_live_sh(LOGIN_SESSION_SH)
            try:
                control = _control_for_host(remote, host, debug_ssh)
                if warm_only:
                    result = _run_remote_capture(control, host, script, debug=debug_ssh)
                else:
                    result = _capture_over_tunnel(control, host, script,
                                                  logger=logger, config=config, debug=debug_ssh)
            except Exception as exc:  # noqa: BLE001 -- one host must not sink the rest
                errors.append(f"{label}: not inspected ({exc})")
                continue
            if result.returncode != 0:
                detail = (result.stderr or "").strip().splitlines()[-1:] or ["(no output)"]
                errors.append(f"{label}: not inspected (exit {result.returncode}: {detail[0]})")
                continue
            records, live_text, live_rc = split_records_and_live(result.stdout)
            statuses.extend(parse_listing(records, source=label))
            if live_text is None:
                errors.append(f"{label}: running sessions not inspected (tmux did not answer)")
            elif live_rc != 0:
                errors.append(f"{label}: running sessions not inspected (tmux exit {live_rc})")
            else:
                live.extend(live_from_tmux(live_text, target=label, host=host, mirror_tokens=mirror_tokens))
    # Newest record per key wins, as before, except that no other copy ever
    # displaces a scheduler target's record the capture read (and may bind).
    claimed = {status.key for _, status in cluster}
    rows = mark_untracked(merge_statuses([s for s in statuses if s.key not in claimed]), live)
    scheduled = {name for name, remote in config.targets.items() if getattr(remote, "slurm", None)}
    for row in rows:
        row.row_kind = inv.LOCAL if row.source == "local" else inv.LOGIN_NODE
        if row.row_kind == inv.LOGIN_NODE and row.target in scheduled:
            # A scheduler target's record seen only through a login listing
            # (the capture failed): unresolved, its state kept.
            row.row_kind, row.hook_binding = inv.UNMATCHED_HOOK, inv.UNMATCHED
    if capture is not None:
        rows += inv.attention_rows(capture, cluster, time.time())
        if inventory is not None:
            inventory.update(inv.inventory_payload(capture))
    # Compare actual event times to live processes before advancing a
    # Codex Stop timestamp for the synthesized idle wait.
    return synthesize_idle_waits(rows, time.time()), errors


def _attention_capture(config, *, warm_only: bool, logger, debug_ssh):
    """The scheduler half of ``attention``: one inventory capture.

    The runner keeps attention's transports: the warm mux alone for the
    watcher, the interactive tunnel for a listing.  A query prefers a login
    node a session already pins (``_cluster_query_host``).
    """
    from . import inventory as inv
    from .observations import identity

    script = inv.capture_script(records=True)

    def run(query):
        host = _cluster_query_host(query.targets) or getattr(query.remote, "gateway", None) or ""
        try:
            control = _control_for_host(query.remote, host, debug_ssh)
            if warm_only:
                result = _run_remote_capture(control, host, script, debug=debug_ssh)
            else:
                result = _capture_over_tunnel(control, host, script,
                                              logger=logger, config=config, debug=debug_ssh)
        except Exception as exc:  # noqa: BLE001 -- one cluster must not sink the rest
            raise inv.QueryFailed("unavailable", "ROUTE_UNAVAILABLE", f"not inspected ({exc})") from None
        if result.returncode != 0:
            detail = (result.stderr or "").strip().splitlines()[-1:] or ["(no output)"]
            timeout = result.returncode == 124
            raise inv.QueryFailed("timeout" if timeout else "unavailable", "TIMEOUT" if timeout else "PROBE_FAILED",
                                  f"not inspected (exit {result.returncode}: {detail[0]})")
        return result.stdout

    authority = identity()["configuration_authority"]
    queries = inv.plan(config.targets, authority,
                       lambda name, remote: _ssh_resolution(remote, remote.gateway, debug_ssh))
    return inv.take(queries, run, targets=config.targets, mirrors=list(config.mirrors), authority=authority)


def _ssh_resolution(remote, host: str, debug_ssh: bool) -> Optional[str]:
    """``ssh -G`` for *host* as attention reaches it; evaluates config, never connects.

    Targets whose output is identical share one capture query; ``None``
    (resolution failed) keeps a target apart.
    """
    try:
        control = _control_for_host(remote, host, debug_ssh)
        result = subprocess.run(["ssh", "-G", *control.ssh_options(with_fallback=True), "--", host],
                                capture_output=True, text=True, timeout=10, check=False,
                                stdin=subprocess.DEVNULL)
    except Exception:  # noqa: BLE001 -- unresolved stays apart
        return None
    return result.stdout if result.returncode == 0 and result.stdout else None


def _attention_local_live(config, logger) -> list:
    """Agent sessions running on this host, from the process table."""
    from .attention import AGENT_COMMANDS, local_live_sessions, scan_local_launches, scan_local_project_servers

    try:
        entry = pwd.getpwnam(config.agent_user)
        agent_uid, agent_home = entry.pw_uid, entry.pw_dir
    except KeyError:
        agent_uid, agent_home = None, str(Path.home())
    agents = set(AGENT_COMMANDS)
    launchers = [getattr(config, "agent_launcher", None)]
    launchers += [getattr(m, "agent_launcher", None) for m in config.mirrors.values()]
    for launcher in launchers:
        command = getattr(launcher, "command", None) or []
        if command:
            agents.add(os.path.basename(str(command[0])))
    try:
        launches = scan_local_launches(agent_user=config.agent_user, agent_uid=agent_uid, agents=agents)
    except Exception as exc:  # noqa: BLE001 -- the records still stand on their own
        logger.warning("attention: could not scan local processes: %s", exc)
        return []
    mirror_paths = {
        str(Path(config.mirror_root) / settings.mirror_dirname).rstrip("/"): name
        for name, settings in config.mirrors.items()
    }
    host = socket.gethostname()
    return (local_live_sessions(launches, mirror_paths=mirror_paths,
                                mirror_root=str(config.mirror_root), agent_home=agent_home, host=host)
            + scan_local_project_servers(agent_user=config.agent_user, agent_uid=agent_uid,
                                         agent_home=agent_home, host=host))


def _write_attention_cache(path: Path, payload) -> None:
    """Atomic replace, so the tmux status line never reads a torn file."""
    import tempfile

    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory = path.parent.stat()
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump(payload, out)
                out.flush()
                # As for hook records, honor group sharing even under umask
                # 077. Require group read/search, no access for others and
                # the same group on the directory and file.
                shared = directory.st_mode & 0o057 == 0o050 and os.fstat(fd).st_gid == directory.st_gid
                os.fchmod(fd, 0o640 if shared else 0o600)
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    except OSError:
        pass  # A cache write failure must not prevent the listing.


def _attention_tmux_line(path: Path, render_tmux, statuses_from_cache, *, stale_after: float = 300.0) -> str:
    import time as _time

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "attn: no data"
    now = _time.time()
    line = render_tmux(statuses_from_cache(payload), now)
    collected = payload.get("collected_at")
    if not isinstance(collected, (int, float)) or now - collected > stale_after:
        line = "attn STALE | " + line
    if payload.get("errors"):
        line += " | !" + str(len(payload["errors"]))
    return line


def _attention_notify(command: List[str], status, now: float, logger) -> None:
    from .attention import format_age

    env = dict(os.environ)
    env.update({
        "SUCODER_ATTENTION_KEY": status.key,
        "SUCODER_ATTENTION_MIRROR": status.mirror,
        "SUCODER_ATTENTION_TARGET": status.target,
        "SUCODER_ATTENTION_HOST": status.host or "",
        "SUCODER_ATTENTION_STATE": status.state,
        "SUCODER_ATTENTION_KIND": status.kind or "other",
        "SUCODER_ATTENTION_AGE": format_age(status.age(now)),
        "SUCODER_ATTENTION_MESSAGE": status.message or f"{status.mirror} is waiting",
    })
    try:
        subprocess.run(command, env=env, timeout=30, check=False,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("attention notify_command failed for %s: %s", status.key, exc)


def _attention_watch(config, interval: int, cache_path: Path, *, local_only: bool, logger,
                     debug_ssh: bool, json_output: bool, ended_ttl_hours: int) -> None:
    """Collect, cache, notify, redraw; until interrupted.

    The first pass sets the baseline: requests already waiting when the
    watcher starts are shown but not notified.  Later requests notify once,
    filtered by ``attention.notify_kinds`` and ``notify_after_minutes``.
    """
    import time as _time

    from .attention import cache_payload, due_notifications, render_json, render_table, waiting_requests

    settings = config.attention
    notified = None
    try:
        while True:
            inventory: Dict[str, Any] = {}
            statuses, errors = _collect_attention(
                config, local_only=local_only, warm_only=True, logger=logger, debug_ssh=debug_ssh,
                inventory=inventory,
            )
            now = _time.time()
            payload = cache_payload(statuses, errors=errors, now=now, inventory=inventory or None)
            _write_attention_cache(cache_path, payload)
            if notified is None:
                notified = waiting_requests(statuses)
            elif settings.notify_command:
                for status in due_notifications(statuses, notified, now, kinds=settings.notify_kinds,
                                                after_seconds=settings.notify_after_minutes * 60):
                    _attention_notify(settings.notify_command, status, now, logger)
            if json_output:
                typer.echo(render_json(payload, now, ended_ttl_hours=ended_ttl_hours))
            else:
                stamp = _time.strftime("%H:%M:%S", _time.localtime(now))
                typer.echo("\033[H\033[2J" + f"sucoder attention  {stamp}  (every {interval}s)\n")
                typer.echo(render_table(statuses, now, ended_ttl_hours=ended_ttl_hours))
                for line in errors:
                    typer.echo(f"! {line}")
            _time.sleep(interval)
    except KeyboardInterrupt:
        raise typer.Exit(code=0)


@app.command("message")
def message(
    ctx: typer.Context,
    recipient: str = typer.Argument(
        ..., metavar="MIRROR|TEXT",
        help="The mirror whose session gets the message; with --all, the text itself.",
    ),
    text: Optional[str] = typer.Argument(None, help="The message. Optional for local:NAME_agent --dry-run."),
    everyone: bool = typer.Option(
        False, "--all", help="Send to every live SuCoder session on every cluster.",
    ),
    sender: Optional[str] = typer.Option(
        None, "--from", help="Who the message says it is from (default: user@host here).",
    ),
    wait: float = typer.Option(
        0, "--wait", metavar="SECONDS",
        help="After sending, poll this long for the recipient's `REPLY <id>:` line "
             "(from its transcript, or its pane when no transcript is identified), and "
             "print it.  Exit 4 when the message was delivered but not answered.  "
             "0 sends and returns.",
    ),
    force: bool = typer.Option(
        False, "--force",
        help="Also send to an agent pane whose interaction mode could not be "
             "probed.  It never stands in for a verified pane: a shell, a pane "
             "that was not probed, or one of several agent panes is never sent to.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show who would get it, and in which pane, and stop.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
) -> None:
    """Send a line to a local Codex conversation or a cluster agent.

    A name first selects a loaded top-level conversation in a local managed
    Codex mirror or NAME_agent project. local:NAME requires local delivery;
    local:THREAD-UUID selects an exact conversation. -T selects a cluster.

    Two agents on one mirror have no channel (issue 26): the only link on
    2026-09-21 was a human copying between terminals.  For a terminal agent
    stdin is the API and tmux owns it, so this is ``tmux send-keys`` into
    the session's pane -- through ``srun --overlap`` for a job, where the
    tmux server lives inside the allocation.  Recipients are the sessions
    ``sucoder sessions`` shows, enumerated from the scheduler and the
    login nodes, so a job whose record was lost can still be reached.

    The text is framed with an id, who sent it and when: it lands with the
    same authority as the human typing, and the prompt's bulletin
    convention tells the agent to treat it as a peer's report.  A session
    whose pane is a bare shell is never sent to, because Enter there runs
    the text as a command.  ``-T`` narrows to one target when a mirror
    runs on two.

    Nothing on a cluster can reach a laptop behind NAT, so a reply cannot
    be pushed back; it is pulled.  ``--wait`` polls for a line ``REPLY
    <id>: ...``, which the default system prompt asks agents to answer
    with, and prints it: read from the agent's transcript by the reply
    probe when the session record identifies it (Claude ``--session-id``,
    managed Codex), else from the pane (docs/reply-from-transcript.org).
    Every delivery is appended to ``~/.sucoder/sent.jsonl``, which
    ``sucoder peek --reply <id>`` reads to ask again later.
    """
    import datetime as _dt
    import getpass
    import socket as _socket

    from . import replies as _replies
    from .messaging import (
        capture_pane_command, extract_reply, frame, frame_header, new_message_id,
        parse_send_output, send_keys_command, stale_sends, unsubmitted_sends,
    )

    if everyone:
        if text is not None:
            typer.echo("With --all, give only the text (no mirror).", err=True)
            raise typer.Exit(code=2)
        mirror, text = None, recipient
    else:
        if text is None and dry_run is True and recipient.startswith("local:"):
            from .local_message_broker import _project_name
            if _project_name(recipient[6:]):
                # Older brokers also validate the text before checking dry_run.
                # A dry run stops at discovery, before delivery or a receipt.
                text = "project dry run"
        if text is None:
            typer.echo("Usage: sucoder message MIRROR TEXT, or sucoder message --all TEXT.", err=True)
            raise typer.Exit(code=2)
        mirror = recipient
    if not text.strip():
        typer.echo("The message is empty.", err=True)
        raise typer.Exit(code=2)
    if wait < 0:
        typer.echo("--wait must not be negative.", err=True)
        raise typer.Exit(code=2)

    config = _get_config(ctx)
    target_name = ((ctx.obj or {}).get("target_name") if ctx else None)
    if mirror and not target_name and not (ctx.obj or {}).get("relay_caller"):
        from .local_messages import send_local
        if send_local(config, _get_use_sudo_for_agent(ctx, config), mirror, text,
                      sender, wait, dry_run):
            return
    elif mirror and mirror.startswith("local:"):
        raise typer.BadParameter("Local addresses cannot be combined with a cluster target or relay")
    if _session_relay_applies(config):
        if force:
            typer.echo("--force is not available through session_relay: the relay only "
                       "types into panes probed as a live agent.", err=True)
            raise typer.Exit(code=2)
        _delegate_to_session_relay(config, "message", [
            *(["-T", target_name] if target_name else []),
            *(["--all"] if everyone else []),
            *(["--from", sender] if sender else []),
            "--wait", str(wait), *(["--dry-run"] if dry_run else []),
            *(["--verbose"] if verbose else []),
            "--", *([text] if everyone else [recipient, text]),
        ])
    if not config.targets:
        typer.echo("No targets configured; nothing to send to.", err=True)
        raise typer.Exit(code=1)
    logger = setup_logger("sucoder.message", config.log_dir, verbose)
    debug_ssh = _get_debug_ssh(ctx)
    set_progress(True)

    chosen, skipped, report, hosts = _plan_session_recipients(
        config, mirror=mirror, target=target_name, everyone=everyone, force=force,
        logger=logger, debug_ssh=debug_ssh,
    )
    for note in skipped:
        typer.echo(f"  skipped {note}")
    for err in report.errors:
        typer.echo(f"! {err}", err=True)
    unseen = _uninspected_clusters(config, report, target_name)
    if not chosen:
        if unseen:
            _exit_unavailable(config, unseen, mirror, target_name, "Nothing was sent.")
        what = "no live session found" if everyone else f"no live session found for mirror {mirror}"
        typer.echo(f"{what}" + (f" on target {target_name}" if target_name else "") + ".")
        raise typer.Exit(code=1)

    who = sender or f"{getpass.getuser()}@{_socket.gethostname()}"
    when = _dt.datetime.now().strftime("%Y-%m-%d %H:%M %Z").strip()
    # One id per recipient, not per send.  A mailbox reply is named by the
    # id alone, and recipients under one uid share ``~/.sucoder/mail`` (and
    # two sessions of one mirror share its mailbox), so a broadcast with one
    # id would credit A's mailbox answer to B as well.
    ids: Dict[int, str] = {}
    for r in chosen:
        msg_id = new_message_id()
        for _ in range(8):             # 32 bits rarely collide; never loop forever
            if msg_id not in ids.values():
                break
            msg_id = new_message_id()
        ids[id(r)] = msg_id
    lines = {id(r): frame(text, who, when, ids[id(r)]) for r in chosen}
    for r in chosen:
        typer.echo(f"  {'would send' if dry_run else 'sending'} to {r.label}, "
                   f"pane {r.pane_id} ({r.pane})")
    if dry_run:
        for r in chosen:
            typer.echo(f"  line: {lines[id(r)]}")
        return

    # One round trip per host, every recipient there in one script.
    by_host: Dict[str, List] = {}
    for r in chosen:
        by_host.setdefault(r.host, []).append(r)
    failures = 0
    delivery_unknown = False
    unreachable = bool(unseen and everyone)   # a broadcast that missed a cluster
    delivered = []
    sent_at: List[float] = []                 # per delivered recipient, taken before its trip
    for host, recipients in by_host.items():
        scripts = []
        for r in list(recipients):
            try:
                scripts.append(send_keys_command(r, lines[id(r)]))
            except ValueError as exc:   # no verified pane: refused, never guessed at
                typer.echo(f"! not delivered to {r.label}: {exc}", err=True)
                failures += 1
                recipients.remove(r)
        if not recipients:
            continue
        script = "\n".join(scripts)
        control = _control_for_recipient(config, hosts, host, recipients[0], debug_ssh)
        if control is None:
            typer.echo(f"! {host}: no target configuration to reach it with", err=True)
            failures += len(recipients)
            continue
        stamp = time.time()
        try:
            # Discovery already used these connections. Neither reconnect nor a
            # busy-mux retry may replay a script that could have typed a frame.
            result = _run_remote_capture(
                control, host, script, debug=debug_ssh, timeout=90, retry_busy=False,
            )
            problem = f"SSH send exited {result.returncode}" if result.returncode else None
        except Exception as exc:  # noqa: BLE001 -- report and go on to the next host
            problem = f"SSH send raised {type(exc).__name__}"
        if problem is not None:
            # Partial output does not confirm the batch. In particular a frame
            # may have been typed but not submitted. Do not log or wait on it.
            delivery_unknown = True
            for r in recipients:
                typer.echo(
                    f"! delivery unknown to {r.label} (message {ids[id(r)]}, {problem}). "
                    "Check the pane before sending again.", err=True,
                )
            continue
        sent, failed = parse_send_output(result.stdout)
        stale = stale_sends(result.stdout)
        unsubmitted = unsubmitted_sends(result.stdout)
        for r in recipients:
            if r.session in sent:
                typer.echo(f"  sent to {r.label}")
                delivered.append(r)
                sent_at.append(stamp)
            elif r.session in stale:
                failures += 1
                typer.echo(
                    f"! not delivered to {r.label}: pane {r.pane_id} ({r.pane}) failed its check "
                    "at delivery (gone, running something else, or no longer the only agent); "
                    "nothing was typed", err=True,
                )
            elif r.session in unsubmitted:
                # Not retried, here or by the caller: the frame is in the
                # agent's input line, and a second send would join two
                # frames into one submission.
                failures += 1
                typer.echo(
                    f"! not submitted to {r.label}: the text was typed into pane {r.pane_id} "
                    f"({r.pane}) but the pane failed its check before Enter (gone, running "
                    "something else, or no longer the only agent); clear that pane's input "
                    "line before sending again", err=True,
                )
            else:
                failures += 1
                detail = result.stderr.strip()
                typer.echo(
                    f"! not delivered to {r.label}" + (f": {detail}" if detail else ""), err=True,
                )

    # The sent-message log: what `peek --reply <id>` and the relay's
    # own-ids rule read back.  Through the relay, the sending account is
    # the caller (SUDO_USER), not this one.
    relay_caller = (ctx.obj or {}).get("relay_caller") if ctx else None
    account = relay_caller or getpass.getuser()
    waits: List[_ReplyWait] = []
    for r, stamp in zip(delivered, sent_at):
        msg_id = ids[id(r)]
        header = frame_header(who, when, msg_id)
        identity = _reply_identity(config, r)
        spec = None if identity is None else _replies.probe_spec(
            identity, msg_id=msg_id, header=header, sent_at=stamp)
        waits.append(_ReplyWait(r, spec, msg_id))
        entry = {
            "id": msg_id, "frame": lines[id(r)], "header": header,
            "sent_at": _replies.utc_iso(stamp), "sent_epoch": stamp,
            "account": account, "relay_account": getpass.getuser() if relay_caller else None,
            "recipient": _recipient_fields(r), "identity": identity,
        }
        try:
            _replies.append_sent(entry)
        except OSError as exc:
            logger.warning("could not append to the sent-message log: %s", exc)

    codes: List[int] = []
    if wait > 0 and waits:
        shown = sorted({w.msg_id for w in waits})
        tag = shown[0] if len(shown) == 1 else "<id>"
        typer.echo(f"  waiting up to {int(wait)}s for a `REPLY {tag}:` line"
                   + ("" if len(shown) == 1 else f" (ids {', '.join(shown)})") + " ...")
        pending = list(waits)
        deadline = time.monotonic() + wait
        while pending:
            for w in list(pending):
                if _poll_reply(config, hosts, w, w.msg_id, logger=logger, debug_ssh=debug_ssh):
                    pending.remove(w)
            if not pending or time.monotonic() >= deadline:
                break
            _message_sleep(_MESSAGE_POLL_SECONDS)
        for w in waits:
            codes.append(_report_reply(w, w.msg_id, within=f"within {int(wait)}s",
                                       peek_hint=mirror or w.recipient.session[len('sucoder-'):]))
    if unreachable:
        if unseen and everyone:
            typer.echo(f"! not inspected: {', '.join(unseen)}; sessions there got nothing.", err=True)
        typer.echo("! delivery was unavailable for some recipients." + _unavailable_hint(config), err=True)
        codes.append(EXIT_UNAVAILABLE)
    if failures:
        codes.append(1)
    if delivery_unknown:
        raise typer.Exit(code=EXIT_DELIVERY_UNKNOWN)
    worst = _replies.worst_exit(codes)
    if worst:
        raise typer.Exit(code=worst)


class _ReplyWait:
    """One delivered recipient's reply search: the probe while it has an
    identity and answers, the screen reader otherwise."""

    def __init__(self, recipient, spec, msg_id: str = ""):
        self.recipient = recipient
        self.spec = spec               # None: no recorded identity, screen only
        self.msg_id = msg_id           # this recipient's own id (one per recipient)
        self.route = "login"           # where the probe runs; "job" once the login host saw nothing
        self.answer = None             # the probe's last answer
        self.failed = 0                # polls that failed in transport
        self.timed_out = False         # a probe ran out of time: never re-run blind
        self.screen_reply = None       # a reply read from the screen (no-adapter only)


def _recipient_fields(r) -> Dict[str, Any]:
    return {
        "label": r.label, "host": r.host, "session": r.session, "socket": r.socket,
        "job_id": r.job_id, "node": r.node, "target": r.target, "pane": r.pane,
        "agent_mode": r.agent_mode, "mirror": r.mirror, "session_keys": list(r.session_keys),
        "pane_id": r.pane_id,
    }


def _recipient_from_fields(fields: Dict[str, Any]):
    from .messaging import Recipient

    known = {k: fields[k] for k in (
        "label", "host", "session", "socket", "job_id", "node", "target", "pane", "agent_mode", "mirror",
        "pane_id",
    ) if k in fields and fields[k] is not None}
    return Recipient(session_keys=tuple(fields.get("session_keys") or ()), **known)


def _reply_identity(config, r) -> Optional[Dict[str, Any]]:
    """The transcript identity of recipient *r*, from the session record
    for its mirror and target (the report's ``session_keys`` for a job, the
    configured mirror whose token the session carries otherwise); None when
    no record identifies the agent, and the screen path is used."""
    from .replies import transcript_identity
    from .session import RemoteSession

    target = r.target
    if not target:
        return None
    token = r.session[len("sucoder-"):] if r.session.startswith("sucoder-") else r.session
    suffix = f"--{target}"
    keys = list(r.session_keys) or [
        f"{name}{suffix}" for name in config.mirrors if _sanitize_session_token(name) == token
    ]
    remote = config.targets.get(target)
    for key in keys:
        if not key.endswith(suffix):
            continue
        name = key[:-len(suffix)]
        record = RemoteSession.load(name, target_name=target)
        settings = config.mirrors.get(name)
        root = record.remote_mirror_root or (str(remote.mirror_root) if getattr(remote, "mirror_root", None) else None)
        dirname = getattr(settings, "mirror_dirname", None) or name
        local_root = None
        slurm = getattr(remote, "slurm", None)
        if r.job_id is not None and slurm is not None:
            disk = getattr(slurm, "local_disk", None)
            base = disk if isinstance(disk, str) and disk else "/local"
            local_root = f"{base.rstrip('/')}/job{r.job_id}"
        identity = transcript_identity(
            record, r, mirror_path=f"{root.rstrip('/')}/{dirname}" if root else None,
            local_root=local_root, token=token,
        )
        if identity is not None:
            return identity
    return None


def _run_probe(config, hosts, w, route: str, *, logger, debug_ssh) -> Optional[Dict[str, Any]]:
    """One probe run on *route*; None when it failed in transport or never
    answered.  A run that outlived the local wall clock (exit 124) is the
    probe's timeout answer, so neither this poll nor a later one re-runs it
    blind (15c9510): the read may still be stuck on the far side.  That is
    also why this calls :func:`_run_remote_capture` itself rather than
    :func:`_capture_over_tunnel`, which reconnects and re-runs on a 124;
    only an ssh failure (255, or a transient transport error) reconnects
    and tries once more."""
    from .messaging import _in_job
    from .replies import PROBE_SCHEMA, PROBE_TIMEOUT, PROBE_TRANSPORT_TIMEOUT, parse_probe_output, probe_command

    r = w.recipient
    control = _control_for_recipient(config, hosts, r.host, r, debug_ssh)
    if control is None:
        return None
    target = config.targets.get(r.target or "")
    command = probe_command(w.spec, python=target.python if target is not None else "python3")
    if route == "job" and r.job_id is not None:
        command = _in_job(r, command)
    timed_out = {"schema": PROBE_SCHEMA, "status": "unrecognized", "why": PROBE_TIMEOUT, "replies": []}
    try:
        got = _run_remote_capture(control, r.host, command, debug=debug_ssh, timeout=PROBE_TRANSPORT_TIMEOUT)
        if got is not None and got.returncode == 124:
            return timed_out
        if _needs_tunnel_setup(got):
            _connect_with_retry(control, r.host, logger, config=config)
            got = _run_remote_capture(control, r.host, command, debug=debug_ssh,
                                      timeout=PROBE_TRANSPORT_TIMEOUT)
    except Exception as exc:  # noqa: BLE001 -- a failed poll; the caller counts it
        logger.info("%s: reply probe failed (%s)", r.host, exc)
        return None
    if getattr(got, "returncode", 0) == 124:
        return timed_out
    if getattr(got, "returncode", 0) in _SSH_TRANSPORT_RC:
        return None
    return parse_probe_output(getattr(got, "stdout", "") or "")


def _probe_timed_out(answer: Optional[Dict[str, Any]]) -> bool:
    from .replies import PROBE_TIMEOUT

    return answer is not None and answer.get("why") == PROBE_TIMEOUT


def _probe_reply(config, hosts, w, *, logger, debug_ssh) -> Optional[Dict[str, Any]]:
    """The probe's answer for *w*.  It runs on the login host first, where
    shared storage holds a login-node Claude transcript, a compute-node one
    on the shared home, and the managed-Codex replica; when nothing is
    identified there and the recipient is a job, it runs inside the job
    (``job_tmux_command``'s route) and stays there."""
    answer = _run_probe(config, hosts, w, w.route, logger=logger, debug_ssh=debug_ssh)
    # Not after a timeout: the login host's read may still be running.
    if (w.route == "login" and w.recipient.job_id is not None and not _probe_timed_out(answer)
            and (answer is None or answer.get("status") == "no-adapter")):
        inside = _run_probe(config, hosts, w, "job", logger=logger, debug_ssh=debug_ssh)
        if inside is not None and (answer is None or inside.get("status") != "no-adapter"):
            w.route, answer = "job", inside
    return answer


def _echo_reply(label: str, text: str, source: Optional[str] = None) -> None:
    """Print a peer's reply, sanitised and capped, labelled as its text."""
    from .messaging import sanitize_reply
    from .replies import clean_field

    lines = sanitize_reply(text).split("\n")
    tag = f" ({clean_field(source)})" if source else ""
    typer.echo(f"  {label} replied{tag}: {lines[0]}")
    for extra in lines[1:]:
        typer.echo(f"    {extra}")


def _poll_reply(config, hosts, w, msg_id: str, *, logger, debug_ssh) -> bool:
    """One poll of *w*; True when its search is over (a reply, or a turn
    that ended after the delivery, or a probe that timed out and must not
    be re-run blind).

    The screen is read only for ``no-adapter`` (or no recorded identity):
    when the reader found the transcript but could not read or interpret
    it, the answer is "could not look" (exit 3), and a ``REPLY <id>`` row on
    the pane -- which may be a tool call quoting the protocol -- does not
    overrule it."""
    from .messaging import capture_pane_command, extract_reply

    r = w.recipient
    if w.spec is not None:
        answer = _probe_reply(config, hosts, w, logger=logger, debug_ssh=debug_ssh)
        if answer is None:
            w.failed += 1
            return False
        if _probe_timed_out(answer):
            w.timed_out = True
            # A timeout says nothing new: an earlier answer still stands.
            if w.answer is None:
                w.answer = answer
            return True
        w.answer = answer
        status = answer.get("status")
        if status == "replied":
            for item in answer.get("replies") or [{"source": answer.get("source"), "text": answer.get("reply") or ""}]:
                _echo_reply(r.label, item.get("text") or "", item.get("source") or "transcript")
            return True
        if status == "seen" and answer.get("turn_ended"):
            return True
        if status != "no-adapter":
            return False
    control = _control_for_recipient(config, hosts, r.host, r, debug_ssh)
    try:
        got = _capture_over_tunnel(
            control, r.host, capture_pane_command(r), logger=logger,
            config=config, debug=debug_ssh, timeout=90,
        )
    except Exception as exc:  # noqa: BLE001 -- keep polling the others
        logger.info("%s: pane read failed (%s)", r.host, exc)
        return False
    reply = extract_reply(got.stdout or "", msg_id)
    if reply is not None:
        w.screen_reply = reply
        _echo_reply(r.label, reply)
        return True
    return False


_STATUS_TEXT = {
    "seen": "took the message in but has not replied",
    "queued": "has the message queued; the agent has not taken it up yet",
    "absent": "its transcript was read past the send and shows no delivery",
    "ambiguous": "several transcripts hold the message, so which one is the session's is unknown",
    "unreadable": "its transcript could not be read",
    "unrecognized": "its transcript could not be interpreted",
}


def _report_reply(w, msg_id: str, *, within: str, peek_hint: str) -> int:
    """Say how *w*'s search ended; its exit code (0 replied, 4 no answer,
    1 ambiguous, 3 could not look; the screen path's 0 without an identity)."""
    from .replies import STATUS_EXIT

    from .replies import clean_field

    r = w.recipient
    answer = w.answer
    if answer is not None and answer.get("status") == "replied":
        return 0
    if w.screen_reply is not None and (answer is None or answer.get("status") == "no-adapter"):
        return 0
    if _probe_timed_out(answer):
        typer.echo(f"! {r.label}: the reply probe timed out, so whether it replied is unknown; "
                   f"it is not re-run blind; `sucoder peek --reply {msg_id}` asks again later", err=True)
        return EXIT_UNAVAILABLE
    if w.spec is not None and answer is None and w.failed:
        typer.echo(f"! {r.label}: every reply probe failed in transport, so whether it replied "
                   "is unknown", err=True)
        return EXIT_UNAVAILABLE
    if answer is None or answer.get("status") == "no-adapter":
        typer.echo(f"  no reply from {r.label} {within}; `sucoder peek {peek_hint}` reads its pane later")
        return 0
    status = answer["status"]
    code = STATUS_EXIT.get(status)
    detail = _STATUS_TEXT.get(status, status)
    if status == "seen" and answer.get("turn_ended"):
        detail += " (its turn has ended since)"
    why = answer.get("why")
    if why and status in ("unreadable", "unrecognized"):
        detail += f" ({clean_field(why)})"
    if status == "ambiguous":
        detail += ": " + ", ".join(clean_field(c) for c in answer.get("candidates") or [])
    if w.timed_out:
        detail += " (a later probe timed out and was not re-run)"
    later = f"; `sucoder peek --reply {msg_id}` asks again later"
    if code in (EXIT_UNAVAILABLE, 1):
        typer.echo(f"! {r.label}: {status}: {detail}{later}", err=True)
    else:
        typer.echo(f"  {r.label}: {status}: {detail} {within}{later}")
    return code if code is not None else 0


# Exit status when discovery or delivery could not reach a cluster (issue
# 52): the outcome is unknown, which a caller must not read as exit 1's
# "inspected, and no live session found".
EXIT_UNAVAILABLE = 3
EXIT_DELIVERY_UNKNOWN = 5


def _uninspected_clusters(config, report, target_name) -> List[str]:
    """The clusters *report* could not inspect that could hold the session
    asked for: the target's own cluster under ``-T``, else every one."""
    from .sessions_report import cluster_key

    if not report.uninspected:
        return []
    remote = config.targets.get(target_name) if target_name else None
    if remote is not None:
        key = cluster_key(remote) or report.unverified_login_targets.get(target_name)
        return [c for c in report.uninspected if c == key]
    return list(report.uninspected)


def _unavailable_hint(config) -> str:
    """What an account whose own SSH route failed can do about it."""
    from . import tunnel

    if getattr(config, "session_relay", None) is not None:
        return ""
    me = pwd.getpwuid(os.getuid()).pw_name
    if me == getattr(config, "human_user", None):
        return (
            "\n  Refresh this account's connection: `sucoder -T <target> cert` (a 12h "
            "certificate) or `sucoder -T <target> tunnel up`."
            + (" The relay cannot prompt for a PIN/OTP, so the human has to do this."
               if tunnel._NONINTERACTIVE else "")
        )
    return (
        "\n  If this account's gateway certificate is missing or expired "
        "(`sucoder -T <target> tunnel doctor`), ask the human to mint a fresh one "
        f"(`sudo -iu {me} sucoder -T <target> cert`), or configure `session_relay` to go "
        "through the human's warm connections (README: Messaging from the agent account)."
    )


def _exit_unavailable(config, unseen, mirror, target_name, consequence: str) -> None:
    where = f"mirror {mirror}" if mirror else "any session"
    typer.echo(
        f"discovery unavailable: could not inspect {', '.join(unseen)}, so whether {where} "
        f"is live" + (f" on target {target_name}" if target_name else "")
        + f" is unknown. {consequence}" + _unavailable_hint(config),
        err=True,
    )
    raise typer.Exit(code=EXIT_UNAVAILABLE)


def _session_relay_applies(config) -> bool:
    relay = getattr(config, "session_relay", None)
    return relay is not None and relay.user != pwd.getpwuid(os.getuid()).pw_name


def _delegate_to_session_relay(config, command: str, args: List[str]) -> None:
    """Run *command* as ``session_relay.user`` and exit with its status.

    No-op without a relay or when already running as that user.  ``sudo
    -n -l`` asks first whether the rule exists, so a missing rule is
    reported as the relay being unavailable rather than surfacing sudo's
    exit 1, which a caller would read as "no live session".
    """
    import subprocess

    if not _session_relay_applies(config):
        return
    relay = config.session_relay
    argv = [*relay.command, "relay", command, *args]
    sudo = ["sudo", "-n", "-u", relay.user]
    try:
        allowed = subprocess.run([*sudo, "-l", *argv], capture_output=True, text=True)
    except FileNotFoundError:
        typer.echo("session_relay: sudo is not installed here.", err=True)
        raise typer.Exit(code=EXIT_UNAVAILABLE)
    if allowed.returncode != 0:
        typer.echo(
            f"session_relay unavailable: sudo does not let {pwd.getpwuid(os.getuid()).pw_name} run "
            f"`{shlex.join(relay.command)} relay ...` as {relay.user} without a password "
            "(README: Messaging from the agent account)."
            + (f"\n  sudo: {allowed.stderr.strip()}" if allowed.stderr.strip() else ""),
            err=True,
        )
        raise typer.Exit(code=EXIT_UNAVAILABLE)
    raise typer.Exit(code=subprocess.run([*sudo, *argv]).returncode)


relay_app = typer.Typer(
    help="sessions/message/peek/attention on behalf of another local account, run as this one "
         "through sudo (session_relay; issue 52).",
)
app.add_typer(relay_app, name="relay")


@relay_app.callback()
def relay_main(ctx: typer.Context) -> None:
    """Refuse unless this process runs with its own account's home and config.

    The caller is another account (``SUDO_USER``), so nothing it controls
    may choose the configuration, the session records or the SSH sockets:
    those all hang off ``~``, which must be this uid's home directory.
    """
    home = pwd.getpwuid(os.geteuid()).pw_dir
    if os.path.realpath(os.path.expanduser("~")) != os.path.realpath(home):
        typer.echo(
            f"relay refused: HOME is not {home}; run it through `sudo -u <user>` with "
            "sudo's default env_reset (or -H).", err=True,
        )
        raise typer.Exit(code=2)
    obj = ctx.obj or {}
    path = obj.get("config_path")
    if path is None or os.path.realpath(path) != os.path.realpath(_default_config_path()):
        typer.echo(f"relay refused: it reads only {_default_config_path()}.", err=True)
        raise typer.Exit(code=2)
    # Who is asking, for the sent-message log (``message`` records the
    # caller as the sending account) and ``peek --reply``'s own-ids rule.
    if isinstance(ctx.obj, dict):
        ctx.obj["relay_caller"] = os.environ.get("SUDO_USER") or "unknown"
    # Nobody at the relay can type a PIN/OTP: reuse live connections or a
    # valid certificate, and otherwise fail fast as unavailable.
    from .tunnel import set_noninteractive
    set_noninteractive()


def _relay_target(ctx: typer.Context, target: Optional[str]) -> None:
    if target is None:
        return
    config = _get_config(ctx)
    try:
        ctx.obj["target"] = config.resolve_target(target)
    except ConfigError as exc:
        typer.echo(f"Target error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    ctx.obj["target_name"] = target


def _relay_sender(sender: Optional[str]) -> str:
    """Who a relayed message says it is from: always naming the caller."""
    caller = os.environ.get("SUDO_USER") or "unknown"
    return f"{sender} (via {caller})" if sender else f"{caller}@{socket.gethostname()} (relay)"


@relay_app.command("capabilities")
def relay_capabilities(json_output: bool = typer.Option(False, "--json")) -> None:
    """Report structured observation support; never connect or provision."""
    if not json_output:
        raise typer.BadParameter("capabilities requires --json")
    typer.echo(json.dumps({"schema_version": "1.0", "operations": ["list_sessions"]}))


@relay_app.command("sessions")
def relay_sessions(
    ctx: typer.Context,
    fast: bool = typer.Option(False, "--fast"),
    login_nodes: bool = typer.Option(True, "--login-nodes/--no-login-nodes"),
    json_output: bool = typer.Option(False, "--json"),
    timeout: int = typer.Option(30, "--timeout", min=1, max=45),
    target: Optional[str] = typer.Option(None, "--target", "-T"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """``sucoder sessions``, for the relay's caller."""
    if json_output is True:
        ctx.obj["target_name"] = target
        _observation_output(ctx, "list_sessions", timeout, fast=fast, login_nodes=login_nodes)
    sessions(ctx, fast=fast, login_nodes=login_nodes, verbose=verbose, json_output=False)


@relay_app.command("message")
def relay_message(
    ctx: typer.Context,
    recipient: str = typer.Argument(..., metavar="MIRROR|TEXT"),
    text: Optional[str] = typer.Argument(None),
    target: Optional[str] = typer.Option(None, "--target", "-T"),
    everyone: bool = typer.Option(False, "--all"),
    sender: Optional[str] = typer.Option(None, "--from"),
    wait: float = typer.Option(0, "--wait", metavar="SECONDS"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """``sucoder message`` for the relay's caller: no ``--force``, sender tagged."""
    _relay_target(ctx, target)
    message(ctx, recipient=recipient, text=text, everyone=everyone, sender=_relay_sender(sender),
            wait=wait, force=False, dry_run=dry_run, verbose=verbose)


@relay_app.command("peek")
def relay_peek(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None),
    target: Optional[str] = typer.Option(None, "--target", "-T"),
    lines: int = typer.Option(40, "-n", "--lines"),
    reply: Optional[str] = typer.Option(None, "--reply", metavar="ID"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """``sucoder peek``, for the relay's caller; ``--reply`` answers only
    for messages that caller sent."""
    _relay_target(ctx, target)
    peek(ctx, mirror=mirror, lines=lines, reply=reply, verbose=verbose)


@relay_app.command("attention")
def relay_attention(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json"),
    cached: bool = typer.Option(False, "--cached"),
    show_all: bool = typer.Option(False, "--all"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """``sucoder attention`` for the relay's caller: a one-shot collection or
    the cache, never --watch and never a caller-chosen file."""
    attention(ctx, json_output=json_output, tmux_line=False, cached=cached, show_all=show_all, local_only=False,
              watch=0, cache=None, verbose=verbose)


# A pane read is one ssh session open (~10s on a BRC login node), so a poll
# tighter than this would only queue behind itself.
_MESSAGE_POLL_SECONDS = 5.0
_message_sleep = time.sleep


@app.command("peek")
def peek(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(None, help="The mirror whose session's pane to read."),
    lines: int = typer.Option(40, "-n", "--lines", help="How many rows of the pane to show."),
    reply: Optional[str] = typer.Option(
        None, "--reply", metavar="ID",
        help="Instead of the pane, the status and reply of message ID, from the "
             "sent-message log and the recipient's transcript.  MIRROR narrows "
        "a broadcast to one recipient. Use local:ID for the distinct-account local broker.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
) -> None:
    """Show the tail of a running session's pane, from here.

    The read half of ``message``: a cluster cannot reach a laptop, so an
    agent's answer is whatever it printed on its own screen, and this is
    how that screen is read -- through ``srun --overlap`` for a job, as the
    pane probe does.  A pane that is a bare shell is fine to read; only
    typing into one is refused.

    ``--reply ID`` asks once what ``message --wait`` polls for: whether the
    agent took message ID in and what it answered, read from its transcript
    (docs/reply-from-transcript.org), with the same statuses and exit codes.
    """
    from .messaging import capture_pane_command, pane_tail
    from .agent_mode import CODEX_REMOTE_CONTROL

    reply = reply if isinstance(reply, str) else None
    mirror = mirror if isinstance(mirror, str) else None
    config = _get_config(ctx)
    target_name = ((ctx.obj or {}).get("target_name") if ctx else None)
    if reply and reply.startswith("local:"):
        if mirror or target_name or (ctx.obj or {}).get("relay_caller"):
            raise typer.BadParameter("A local broker reply cannot be combined with a mirror, cluster target or relay.")
        from .local_message_broker import peek_delegated_reply
        peek_delegated_reply(reply[6:])
        return
    if reply and not target_name and not (ctx.obj or {}).get("relay_caller"):
        from .local_messages import peek_local
        if peek_local(config, _get_use_sudo_for_agent(ctx, config), reply, mirror):
            return
    _delegate_to_session_relay(config, "peek", [
        *(["-T", target_name] if target_name else []), "--lines", str(lines),
        *(["--reply", reply] if reply is not None else []),
        *(["--verbose"] if verbose else []), "--", *([mirror] if mirror else []),
    ])
    if reply is not None:
        _peek_reply(ctx, config, reply, mirror=mirror, verbose=verbose)
        return
    if mirror is None:
        typer.echo("Usage: sucoder peek MIRROR, or sucoder peek --reply ID.", err=True)
        raise typer.Exit(code=2)
    if not config.targets:
        typer.echo("No targets configured; nothing to read.", err=True)
        raise typer.Exit(code=1)
    if lines <= 0:
        typer.echo("--lines must be positive.", err=True)
        raise typer.Exit(code=2)
    logger = setup_logger("sucoder.peek", config.log_dir, verbose)
    debug_ssh = _get_debug_ssh(ctx)
    set_progress(True)

    chosen, skipped, report, hosts = _plan_session_recipients(
        config, mirror=mirror, target=target_name, everyone=False, force=True,
        logger=logger, debug_ssh=debug_ssh, for_reading=True,
    )
    for note in skipped:
        typer.echo(f"  skipped {note}")
    for err in report.errors:
        typer.echo(f"! {err}", err=True)
    if not chosen:
        unseen = _uninspected_clusters(config, report, target_name)
        if unseen:
            _exit_unavailable(config, unseen, mirror, target_name, "Nothing was read.")
        typer.echo(
            f"no live session found for mirror {mirror}"
            + (f" on target {target_name}" if target_name else "") + "."
        )
        raise typer.Exit(code=1)
    failures = 0
    for r in chosen:
        control = _control_for_recipient(config, hosts, r.host, r, debug_ssh)
        if control is None:
            typer.echo(f"! {r.host}: no target configuration to reach it with", err=True)
            failures += 1
            continue
        try:
            got = _capture_over_tunnel(
                control, r.host, capture_pane_command(r, lines=max(lines, 200), name_pane=True),
                logger=logger, config=config, debug=debug_ssh, timeout=90,
            )
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"! {r.label}: could not read the pane ({exc})", err=True)
            failures += 1
            continue
        if got.returncode != 0:
            typer.echo(f"! {r.label}: pane read failed: {got.stderr.strip() or '(no output)'}", err=True)
            failures += 1
            continue
        screen = got.stdout or ""
        if r.pane_id:
            typer.echo(f"--- {r.label}" + (f" ({r.pane})" if r.pane else ""))
        else:
            # No single agent pane: the session's active pane was read, and
            # the capture named it on its first line.
            named, _, screen = screen.partition("\n")
            pane_id, _, command = named.strip().partition(" ")
            typer.echo(f"--- {r.label}, active pane {pane_id or '?'}"
                       + (f" ({command})" if command else ""))
        if r.agent_mode == CODEX_REMOTE_CONTROL:
            typer.echo("Remote-control service log; read and steer chats in the connected Codex client.")
        typer.echo(pane_tail(screen, lines))
    if failures:
        raise typer.Exit(code=1)


@app.command("resume")
def resume(
    ctx: typer.Context,
    receipt: str = typer.Argument(
        ..., metavar="local:ID",
        help="A delegated local message receipt ID, as `message local:NAME_agent` printed it.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report what resume would do and change nothing."),
    as_json: bool = typer.Option(False, "--json", help="Print one machine-readable object."),
    retry: bool = typer.Option(
        False, "--retry",
        help="Start the resume unit again after this receipt's earlier start failed or ended. "
             "A plain repeat never starts it twice.",
    ),
) -> None:
    """Bring back the local Codex conversation a delegated message receipt names.

    For a distinct account using the operator's local message broker. The
    broker resumes only the conversation recorded in the caller's own receipt
    of an allowlisted project, as the agent account and in headless server
    mode. It never starts a fresh conversation, sends a message or starts a
    turn. Exit 0 when the conversation is loaded; 4 while it is starting, or
    after a dry run that would act (repeat the same ID to check); 1 for an
    unknown receipt or a project busy with another conversation; 3 when
    resume is refused before anything was placed, is unavailable, or when
    this receipt's earlier unit start failed or ended (only --retry starts
    it again).
    """
    if not receipt.startswith("local:"):
        raise typer.BadParameter("Expected local:ID, a delegated local message receipt.")
    if (ctx.obj or {}).get("target_name") or (ctx.obj or {}).get("relay_caller"):
        raise typer.BadParameter("A local resume cannot be combined with a cluster target or relay.")
    from .local_message_broker import resume_delegated
    resume_delegated(receipt[6:], dry_run, as_json, retry)


def _peek_reply(ctx, config, msg_id: str, *, mirror: Optional[str], verbose: bool) -> None:
    """``peek --reply``: one probe (or screen read) per logged recipient of
    *msg_id*.  Through the relay only ids the caller sent are answered; any
    other id is as unknown as one never sent."""
    from . import replies as _replies

    if not _replies.valid_message_id(msg_id):
        typer.echo(f"--reply needs a message id of 8 hex characters, not {msg_id!r}.", err=True)
        raise typer.Exit(code=2)
    entries = [entry for entry in _replies.lookup_sent(msg_id) if not entry.get("local_codex")]
    caller = (ctx.obj or {}).get("relay_caller") if ctx else None
    if caller is not None:
        entries = [e for e in entries if e.get("account") == caller]
    if mirror is not None:
        token = _sanitize_session_token(mirror)
        entries = [e for e in entries if (e.get("recipient") or {}).get("mirror") == mirror
                   or (e.get("recipient") or {}).get("session") == f"sucoder-{token}"]
    if not entries:
        typer.echo(f"unknown message id {msg_id}: it is not in the sent-message log "
                   f"({_replies.sent_log_path()})" + (f" for mirror {mirror}" if mirror else "") + ".", err=True)
        raise typer.Exit(code=2)
    logger = setup_logger("sucoder.peek", config.log_dir, verbose)
    debug_ssh = _get_debug_ssh(ctx)
    set_progress(True)
    codes: List[int] = []
    for entry in entries:
        r = _recipient_from_fields(entry.get("recipient") or {})
        identity = entry.get("identity")
        spec = None
        if isinstance(identity, dict) and isinstance(entry.get("sent_epoch"), (int, float)):
            spec = _replies.probe_spec(identity, msg_id=msg_id, header=entry.get("header") or "",
                                       sent_at=float(entry["sent_epoch"]))
        w = _ReplyWait(r, spec, msg_id)
        if _control_for_recipient(config, {}, r.host, r, debug_ssh) is None:
            typer.echo(f"! {r.host}: no target configuration to reach it with", err=True)
            codes.append(EXIT_UNAVAILABLE)
            continue
        _poll_reply(config, {}, w, msg_id, logger=logger, debug_ssh=debug_ssh)
        codes.append(_report_reply(w, msg_id, within="so far",
                                   peek_hint=r.mirror or r.session[len("sucoder-"):]))
    worst = _replies.worst_exit(codes)
    if worst:
        raise typer.Exit(code=worst)


def _plan_session_recipients(
    config, *, mirror, target, everyone, force, logger, debug_ssh, for_reading=False,
):
    """The sessions a message (or a peek) addresses, from the same
    collection ``sessions`` prints, with the warm controls it used."""
    from .messaging import plan_recipients
    from .sessions_report import group_targets_by_cluster

    # Panes probed: the probe is what tells a live agent from the shell
    # left behind when it exited.
    report, cluster_hosts = _collect_sessions(
        config, probed=True, login_nodes=True, logger=logger, debug_ssh=debug_ssh,
    )
    clusters, _ = group_targets_by_cluster(config.targets)
    target_cluster = {name: cluster for cluster, names in clusters.items() for name in names}
    confined_targets = {
        name for name, remote in config.targets.items()
        if getattr(getattr(remote, "slurm", None), "confined", False)
    }
    gateway_hosts = {
        getattr(remote, "gateway", None) for remote in config.targets.values()
    } - {None}
    chosen, skipped = plan_recipients(
        report, cluster_hosts=cluster_hosts, target_cluster=target_cluster,
        confined_targets=confined_targets, mirror=mirror, target=target,
        everyone=everyone, force=force, gateway_hosts=gateway_hosts,
        for_reading=for_reading,
    )
    return chosen, skipped, report, cluster_hosts


def _control_for_recipient(config, cluster_hosts, host, recipient, debug_ssh):
    """A warm control for *host* if the collection already has one, else
    one built from the recipient's target; ``None`` when nothing configured
    can reach it."""
    for _cluster, (h, ctl) in cluster_hosts.items():
        if h == host:
            return ctl
    remote = config.targets.get(recipient.target or "")
    if remote is None:
        return None
    return _control_for_host(remote, host, debug_ssh)


def _shared_session_route(targets, host, debug_ssh) -> bool:
    """Can these targets use one account's answer from this SSH route?"""
    from .observations import account_for

    resolution = None
    for remote in targets:
        # The legacy tunnel does not apply per-target route options. Equal
        # output from it cannot vouch for those configured destinations.
        if not getattr(remote, "host", None) and any(
            key.lower() != "user" for key in (getattr(remote, "ssh_options", None) or {})
        ):
            return False
        resolved = _ssh_resolution(remote, host, debug_ssh)
        if not resolved or (resolution is not None and resolution != resolved):
            return False
        user = next((line.partition(" ")[2].strip() for line in resolved.splitlines()
                     if line.startswith("user ")), None)
        if not user or account_for(remote) not in (None, user):
            return False
        resolution = resolved
    return True


def _collect_sessions(config, *, probed: bool, login_nodes: bool, logger, debug_ssh):
    """Everything ``sessions`` knows, as a :class:`Report`, plus the warm
    ``{cluster: (host, control)}`` it queried so a caller can reuse them.

    Split out so ``message`` can address the same sessions the listing
    shows -- enumerated from the scheduler and the login nodes, not from
    the session records -- rather than keeping a second, narrower idea of
    what is running.
    """
    import subprocess

    from .session import RemoteSession
    from .sessions_report import (
        LOGIN_SESSION_PANES_SH, SQUEUE_FORMAT, build_report, fuse_scripts,
        group_targets_by_cluster, parse_squeue, split_fused,
    )

    clusters, schedulerless = group_targets_by_cluster(config.targets)

    mirror_tokens = {
        name: _sanitize_session_token(name) for name in config.mirrors
    }
    jobs_by_cluster: Dict[str, list] = {}
    errors: List[str] = []
    sweep_logins = probed and login_nodes
    login_targets_by_gateway: Dict[str, List[str]] = {}
    if sweep_logins:
        for name in schedulerless:
            remote = config.targets[name]
            gateway = getattr(remote, "gateway", None) or getattr(remote, "host", None)
            if gateway:
                login_targets_by_gateway.setdefault(gateway, []).append(name)
    unverified_login_targets: Dict[str, str] = {}

    # Where each cluster is queried, resolved before anything is asked: a
    # host that answers BOTH the scheduler query and the login sweep must be
    # asked once, with the two scripts fused, because its master carries one
    # session at a time.
    cluster_hosts: Dict[str, Tuple[str, Any]] = {}
    for cluster, names in clusters.items():
        login_names = login_targets_by_gateway.get(cluster, [])
        shared_names = [*names, *login_names]
        if len(shared_names) > 1 and not _shared_session_route(
            [config.targets[name] for name in shared_names], cluster, debug_ssh,
        ):
            # The legacy mux and the downstream pane routes are keyed by
            # host. Merely issuing distinct squeue commands would not make
            # those sockets (or a fused login answer) account-specific.
            errors.append(f"{cluster}: SSH account or scheduler grouping is unverified for "
                          f"{', '.join(shared_names)}; not inspected")
            unverified_login_targets.update(dict.fromkeys(login_names, cluster))
            continue
        remote = config.targets[names[0]]
        try:
            # Resolved inside the try: ssh_control_kwargs() reads a direct
            # target's config through ``ssh -G`` and raises when that config
            # is unusable, which is one more way this cluster is unreachable
            # -- not a reason to discard the clusters already queried.
            host = _cluster_query_host(names) or remote.gateway
            cluster_hosts[cluster] = (host, _control_for_host(remote, host, debug_ssh))
        except Exception as exc:  # noqa: BLE001 -- one cluster must not sink the rest
            errors.append(f"{cluster}: could not connect ({exc})")

    # Ask the login nodes NOW, in the background, and read the answers at the
    # end.  A login-node session has no allocation, so nothing in this sweep
    # depends on squeue -- it was only ever sequenced after the cluster
    # queries by accident of where the call sat.  Started here, its remote
    # session setup (the dominant cost) overlaps the scheduler queries and
    # the pane probe instead of following them.  The sweep is BatchMode
    # throughout, so it cannot collide with a credential prompt below.
    login_plan = None
    if sweep_logins:
        login_plan = _start_login_probes(
            _plan_login_probes(
                config, [name for name in schedulerless if name not in unverified_login_targets], debug_ssh,
            ), debug_ssh,
            deferred_hosts={host for host, _ in cluster_hosts.values()},
        )

    for cluster, names in clusters.items():
        if cluster not in cluster_hosts:
            continue
        remote = config.targets[names[0]]
        host, control = cluster_hosts[cluster]
        squeue = f'squeue --me --noheader -o {shlex.quote(SQUEUE_FORMAT)}'
        fused = login_plan is not None and host in (login_plan.deferred or {})
        try:
            result = _capture_over_tunnel(
                control, host,
                fuse_scripts(squeue, LOGIN_SESSION_PANES_SH) if fused else squeue,
                logger=logger, config=config, debug=debug_ssh,
            )
        except Exception as exc:  # noqa: BLE001 -- one cluster must not sink the rest
            errors.append(f"{cluster}: could not connect ({exc})")
            cluster_hosts.pop(cluster, None)
            continue
        stdout = result.stdout
        if fused:
            stdout, swept = split_fused(result.stdout)
            # Unanswered stays unanswered: with no marker the sweep never
            # ran, and the host goes back on the reconnect-and-ask path
            # rather than being recorded as having no sessions.
            if swept is not None:
                login_plan.deferred[host] = subprocess.CompletedProcess(
                    args=[], returncode=0, stdout=swept, stderr="",
                )
        if result.returncode != 0 and host != remote.gateway and _needs_tunnel_setup(result):
            # The pinned login node is gone.  The gateway always resolves,
            # so ask it instead rather than losing the whole cluster --- and
            # plainly, because the sweep's half of a fused answer would
            # belong to the wrong host.
            logger.info(
                "%s: %s did not answer; falling back to %s",
                cluster, host, remote.gateway,
            )
            try:
                gateway_control = _control_for_host(remote, remote.gateway, debug_ssh)
                result = _capture_over_tunnel(
                    gateway_control, remote.gateway, squeue,
                    logger=logger, config=config, debug=debug_ssh,
                )
                stdout = result.stdout
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{cluster}: could not connect ({exc})")
                cluster_hosts.pop(cluster, None)
                continue
            # The route that answered is the cluster's route from here on:
            # the pane probe, the recipients and their delivery all read
            # ``cluster_hosts``, and sending them back to the node that just
            # failed refused a live Savio session (2026-12-02).
            if result.returncode == 0:
                cluster_hosts[cluster] = (remote.gateway, gateway_control)
        if result.returncode != 0:
            detail = result.stderr.strip() or stdout.strip() or "(no output)"
            errors.append(f"{cluster}: squeue failed (exit {result.returncode}): {detail}")
            # No answer, no route: nothing is probed or sent through a host
            # that was never shown to reach this cluster.
            cluster_hosts.pop(cluster, None)
            continue
        jobs, bad = parse_squeue(stdout)
        for line in bad:
            errors.append(f"{cluster}: could not parse squeue row: {line}")
        jobs_by_cluster[cluster] = jobs

    report = build_report(
        jobs_by_cluster=jobs_by_cluster, clusters=clusters, targets=config.targets,
        mirror_tokens=mirror_tokens,
        holders={
            job.job_id: RemoteSession.holders_of_job(job.job_id)
            for jobs in jobs_by_cluster.values() for job in jobs
        },
        recorded=RemoteSession.recorded_jobs(),
        schedulerless=schedulerless, errors=errors,
        uninspected=[cluster for cluster in clusters if cluster not in jobs_by_cluster],
        unverified_login_targets=unverified_login_targets,
    )

    if probed:
        _probe_session_panes(
            report, config, clusters, logger, debug_ssh, hosts=cluster_hosts,
        )
    # Left as `login_probed = False`, which the renderer prints as "login-node
    # sessions not inspected".  Saying "no sessions" would be a claim the
    # sweep never made -- an unanswered probe is not evidence, and a session
    # nothing reaps is the one worth not losing track of.
    if login_plan is not None:
        _finish_login_probes(report, login_plan, logger, config, debug_ssh)
    return report, cluster_hosts


@app.command("snapshots")
def snapshots(
    ctx: typer.Context,
    retire: bool = typer.Option(
        False, "--retire",
        help="Delete the snapshots the listing marks as past retention.  "
             "Without it the command is read-only.",
    ),
    recovery_window: float = typer.Option(
        DEFAULT_RECOVERY_WINDOW_DAYS, "--recovery-window",
        help="Days after a job's end before its snapshot is past retention.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
) -> None:
    """List every WIP snapshot on the configured clusters, and retire the
    ones whose job ended long enough ago.

    The launch-independent half of issue 14.  The prepare script retires
    ended jobs' snapshots, but only when a job is launched against that
    mirror; a mirror no longer in use keeps its refs forever, and each ref
    pins a snapshot tree.  This sweeps them from here, with no allocation.

    A snapshot goes by *when its job ended* (``sacct``), never by the age of
    the ref alone: the ref freezes at the last change while the allocation
    can run on for days.  Where accounting cannot place the job, ref age is
    used against the cluster's longest ``slurm.time`` plus the window, and
    where even that has no finite bound, nothing is deleted.  Read-only
    unless ``--retire``; every deletion is guarded by the hash the listing
    saw, so a snapshot rewritten in between is left alone.
    """
    from .renew import parse_time_left
    from .sessions_report import group_targets_by_cluster
    from .snapshots_report import (
        SNAPSHOT_LIST_SH, ClusterSnapshots, decide, parse_listing,
        parse_retire_output, render, retire_script,
    )

    config = _get_config(ctx)
    if not config.targets:
        typer.echo("No targets configured; nothing to list.", err=True)
        raise typer.Exit(code=0)
    if recovery_window < 0:
        typer.echo("--recovery-window must not be negative.", err=True)
        raise typer.Exit(code=2)

    logger = setup_logger("sucoder.snapshots", config.log_dir, verbose)
    debug_ssh = _get_debug_ssh(ctx)
    set_progress(True)
    clusters, _schedulerless = group_targets_by_cluster(config.targets)

    results: List[ClusterSnapshots] = []
    for cluster, names in clusters.items():
        remote = config.targets[names[0]]
        summary = ClusterSnapshots(cluster=cluster, targets=list(names))
        results.append(summary)

        # The fallback threshold: the longest allocation any of this
        # cluster's targets can hold, plus the window.  A target whose
        # --time is not finite leaves no safe bound, and the fallback is
        # then declined rather than guessed.
        fallback_seconds: Optional[int] = None
        fallback_reason = ""
        minutes = []
        for name in names:
            slurm = getattr(config.targets[name], "slurm", None)
            parsed = parse_time_left(getattr(slurm, "time", None)) if slurm else None
            if parsed is None:
                fallback_reason = (
                    f"target {name} has no finite slurm.time, so ref age has no safe bound"
                )
                minutes = []
                break
            minutes.append(parsed)
        if minutes:
            fallback_seconds = max(minutes) * 60 + int(recovery_window * 86400)

        roots = sorted({
            str(getattr(config.targets[name], "mirror_root", "") or "~/mirrors")
            for name in names
        })
        script = (
            f"bash -c {shlex.quote(SNAPSHOT_LIST_SH)} _ "
            + " ".join(_remote_home_word(r) for r in roots)
        )
        try:
            host = _cluster_query_host(names) or remote.gateway
            control = _control_for_host(remote, host, debug_ssh)
            result = _capture_over_tunnel(
                control, host, script, logger=logger, config=config,
                debug=debug_ssh, timeout=120,
            )
            if result.returncode != 0 and host != remote.gateway and _needs_tunnel_setup(result):
                logger.info("%s: %s did not answer; falling back to %s", cluster, host, remote.gateway)
                host = remote.gateway
                control = _control_for_host(remote, host, debug_ssh)
                result = _capture_over_tunnel(
                    control, host, script, logger=logger, config=config,
                    debug=debug_ssh, timeout=120,
                )
        except Exception as exc:  # noqa: BLE001 -- one cluster must not sink the rest
            summary.errors.append(f"could not connect ({exc})")
            continue
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "(no output)"
            summary.errors.append(f"listing failed (exit {result.returncode}): {detail}")
            continue

        listing = parse_listing(result.stdout)
        summary.errors.extend(listing.errors)
        if listing.sacct_available is False:
            summary.notes.append(
                "sacct is not on this cluster's PATH: job end times are unknown, "
                "so every snapshot is judged by ref age alone"
            )
        elif listing.sacct_rc not in (None, 0):
            summary.notes.append(
                f"sacct failed (exit {listing.sacct_rc}): job end times are unknown, "
                "so every snapshot is judged by ref age alone"
            )
        summary.decisions = decide(
            listing, window_days=recovery_window,
            fallback_seconds=fallback_seconds, fallback_reason=fallback_reason,
        )
        if fallback_seconds is None and any(
            d.snapshot.job_id is None or d.snapshot.job_id not in listing.jobs
            for d in summary.decisions
        ):
            summary.notes.append(fallback_reason)

        if not retire:
            continue
        doomed = [d for d in summary.decisions if d.retire]
        if not doomed:
            continue
        try:
            done = _capture_over_tunnel(
                control, host, retire_script(doomed), logger=logger, config=config,
                debug=debug_ssh, timeout=120,
            )
        except Exception as exc:  # noqa: BLE001
            summary.errors.append(f"retire failed ({exc}); nothing was deleted")
            continue
        retired, failed = parse_retire_output(done.stdout)
        for path, ref in retired:
            summary.notes.append(f"retired {ref} on {path.rsplit('/', 1)[-1]}")
        for path, ref in failed:
            summary.errors.append(
                f"could not retire {ref} on {path.rsplit('/', 1)[-1]} "
                "(moved since the listing, or not writable); left in place"
            )
        if done.returncode != 0 and not retired and not failed:
            summary.errors.append(
                f"retire failed (exit {done.returncode}): "
                f"{done.stderr.strip() or '(no output)'}; nothing was deleted"
            )

    typer.echo(render(results, retiring=retire).rstrip("\n"))


class _LoginProbes(NamedTuple):
    """An in-flight login-node sweep: what was asked, and of whom.

    ``pool`` is left open while the warm queries fly, so the caller can get
    on with unrelated work; :func:`_finish_login_probes` always shuts it
    down.
    """

    probes: List[Tuple[str, str, Any]]        # (target name, host, control)
    errors: List[str]
    pool: Optional[ThreadPoolExecutor]
    futures: List[Any]                        # None where the host is deferred
    # Hosts whose answer another query is collecting (see `fuse_scripts`):
    # ``{host: CompletedProcess | None}``, filled in before the fold-in.
    # ``None`` there means nobody answered for it after all, which puts the
    # host back on the ordinary reconnect-and-ask path.
    deferred: Optional[Dict[str, Any]] = None


def _cluster_query_host(names) -> Optional[str]:
    """A login node this cluster's sessions already pin, if any.

    Prefer it over the gateway for the scheduler queries.  Both answer
    ``squeue`` identically -- one Slurm, one ``$HOME`` -- but a session
    open costs ~8s on the gateway against ~4.5s on a login node (measured
    2026-09-20 over warm masters), and the gateway is the hop everything
    else contends for, including the login sweep and every jumped
    connection's ``-W`` channel.

    A recorded node can be retired, so the caller falls back to the
    gateway when it does not answer; the gateway always resolves.
    Returns ``None`` when nothing is pinned.
    """
    from .session import RemoteSession

    for name in names:
        for node in RemoteSession.login_nodes_for_target(name).values():
            if node:
                return node
    return None


def _control_for_host(remote, host: str, debug_ssh: bool, gw_control=None):
    """An :class:`SshControl` reaching *host* the way *remote* reaches it.

    A host that is not the gateway is reached THROUGH the gateway: its
    name resolves only inside, and its hop authenticates by publickey over
    the gateway's mux rather than prompting for itself.
    """
    from .tunnel import SshControl

    kwargs = remote.ssh_control_kwargs()
    gateway = getattr(remote, "gateway", None)
    if not gateway or host == gateway:
        return SshControl(gateway=host, **kwargs, debug=debug_ssh)
    if gw_control is None:
        gw_control = SshControl(gateway=gateway, **kwargs, debug=debug_ssh)
    return SshControl(
        gateway=host, **kwargs, debug=debug_ssh,
        jump_host=gateway, jump_control=gw_control,
    )


def _plan_login_probes(config, schedulerless, debug_ssh) -> _LoginProbes:
    """Decide which hosts to ask for tmux sessions.  Performs no I/O.

    Nothing connects here, so a target whose SSH config will not resolve is
    recorded as an error and skipped without having cost a round trip.
    """
    from .sessions_report import login_hosts_for
    from .session import RemoteSession
    from .tunnel import SshControl

    probes: List[Tuple[str, str, Any]] = []
    errors: List[str] = []
    for name in schedulerless:
        remote = config.targets.get(name)
        if remote is None:
            continue
        hosts = login_hosts_for(
            name, remote, RemoteSession.login_nodes_for_target(name)
        )
        gateway = getattr(remote, "gateway", None)
        gw_control = None
        for host in hosts:
            # Reach a NAMED login node through the gateway, never by
            # reconnecting to the gateway and hoping: the node it lands on
            # depends on the account class, so the round-robin cannot be
            # steered and some nodes are otherwise unreachable.
            jump_kwargs = {}
            if gateway and host != gateway:
                if gw_control is None:
                    try:
                        gw_control = SshControl(
                            gateway=gateway, **remote.ssh_control_kwargs(),
                            debug=debug_ssh,
                        )
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{name}: login-node probe skipped ({exc})")
                        break
                jump_kwargs = {"jump_host": gateway, "jump_control": gw_control}
            try:
                control = SshControl(
                    gateway=host, **remote.ssh_control_kwargs(),
                    debug=debug_ssh, **jump_kwargs,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    f"{name}: {host} not reached ({exc}); "
                    "login-node sessions there not listed"
                )
                continue
            probes.append((name, host, control))
    return _LoginProbes(probes=probes, errors=errors, pool=None, futures=[])


def _start_login_probes(
    plan: _LoginProbes, debug_ssh: bool, *, deferred_hosts=frozenset(),
) -> _LoginProbes:
    """Fan the warm queries out and return without waiting for them.

    Two independent savings, and they compose:

    * *Across hosts.*  These hosts have nothing to do with each other and
      the cost is almost entirely remote session setup -- ~10s per open on
      a BRC login node, before the command runs at all (measured
      2026-09-19: 3 hosts serially 23.1s, concurrently 10.7s).  Asking
      concurrently makes the wall time the slowest host, not the sum.
    * *Against the scheduler query.*  Nothing here reads ``squeue``: a
      login-node session has no job.  So the sweep needs no ordering
      against the cluster queries at all and is started before them,
      leaving only the fold-in to happen afterwards.

    Warm path ONLY.  ``_run_remote_capture`` is ``BatchMode``, so no thread
    can block on a ``/dev/tty`` credential prompt while the caller is
    running its own -- and anything that does need authenticating is left
    to :func:`_finish_login_probes`, which does it serially.

    *deferred_hosts* are hosts somebody else is already asking (the cluster
    query, with the sweep's script fused onto it).  Sending them a second
    request would be refused on a ``MaxSessions 1`` master -- the very
    collision the fusing exists to avoid -- so they are left to the caller
    to fill in through ``plan.deferred``.
    """
    from .sessions_report import LOGIN_SESSION_PANES_SH

    if not plan.probes:
        return plan
    deferred = {
        host: None for _, host, _ in plan.probes if host in deferred_hosts
    }
    submit = [
        (index, host, control)
        for index, (_, host, control) in enumerate(plan.probes)
        if host not in deferred
    ]
    futures: List[Any] = [None] * len(plan.probes)
    pool = (
        ThreadPoolExecutor(max_workers=min(8, len(submit))) if submit else None
    )
    for index, host, control in submit:
        futures[index] = pool.submit(
            _try_remote_capture, control, host, LOGIN_SESSION_PANES_SH,
            debug=debug_ssh, timeout=60,
        )
    return plan._replace(pool=pool, futures=futures, deferred=deferred)


def _open_login_gateways(pending, logger, config) -> None:
    """Bring up each distinct jump gateway, one at a time.

    The gateway is the ONLY hop in this sweep that can ask for credentials,
    so it is authenticated serially and before any fan-out.  Two reasons,
    and the second is the expensive one:

    * two threads prompting for an OTP would overwrite each other on
      ``/dev/tty`` -- the hazard :func:`_ensure_ssh_visible` exists to
      avoid; and
    * N connections racing to authenticate the *same* gateway is how you
      earn ``Too many authentication failures`` from sshd, which can cost
      more than the serial connect ever did.

    Once it is up, the login nodes behind it authenticate by publickey
    through its mux with nothing to prompt for, which is exactly what makes
    :func:`_reconnect_login_probes`' fan-out safe.  A gateway that will not
    come up is not reported here: every host behind it then fails on its
    own and says so with its own name.
    """
    seen = set()
    for _, _, _, control in pending:
        gateway = getattr(control, "jump_control", None)
        if gateway is None or id(gateway) in seen:
            continue
        seen.add(id(gateway))
        try:
            _connect_with_retry(gateway, gateway.gateway, logger, config=config)
        except Exception:  # noqa: BLE001 -- surfaces per host, with its name
            pass


def _reconnect_login_probes(pending, logger, config, debug_ssh) -> Dict[int, Any]:
    """Connect and re-query every host the warm sweep could not answer.

    This is the path a *cold* start takes, and it is the one that hurt: a
    freshly minted certificate leaves no live masters at all, so the warm
    sweep fails fast for every host and all of them land here.  Connecting
    them one after another made a cold listing cost the sum of the hops --
    the ``Connecting to ln001 ... Connecting to ln002 ...`` crawl.

    Hosts behind a gateway go concurrently: :func:`_open_login_gateways`
    has already authenticated it, so each is a publickey hop through a live
    mux with no prompt to serialise.  A direct-SSH host has no such gateway
    and may still prompt for itself, so those stay serial.

    Returns ``{index into pending's probe list: CompletedProcess | Exception}``;
    a raise is carried rather than thrown so one unreachable host cannot
    cancel the others' answers.
    """
    from .sessions_report import LOGIN_SESSION_PANES_SH

    def _connect_then_query(control, host):
        _connect_with_retry(control, host, logger, config=config)
        return _run_remote_capture(
            control, host, LOGIN_SESSION_PANES_SH, debug=debug_ssh, timeout=60,
        )

    jumped = [row for row in pending
              if getattr(row[3], "jump_control", None) is not None]
    direct = [row for row in pending
              if getattr(row[3], "jump_control", None) is None]

    out: Dict[int, Any] = {}
    for index, _, host, control in direct:
        try:
            out[index] = _connect_then_query(control, host)
        except Exception as exc:  # noqa: BLE001
            out[index] = exc
    if jumped:
        with ThreadPoolExecutor(max_workers=min(8, len(jumped))) as pool:
            futures = [
                (index, pool.submit(_connect_then_query, control, host))
                for index, _, host, control in jumped
            ]
            for index, future in futures:
                try:
                    out[index] = future.result()
                except Exception as exc:  # noqa: BLE001
                    out[index] = exc
    return out


def _finish_login_probes(
    report, plan: _LoginProbes, logger, config, debug_ssh
) -> None:
    """Collect the sweep, authenticate what it could not reach, fold in.

    Two tiers of concurrency, because they have different hazards: the warm
    queries were already in flight (no auth, so unrestricted), while the
    hosts needing credentials are handled here -- gateways serially, then
    everything behind them at once.
    """
    from .sessions_report import LoginSession, parse_login_session_status

    report.login_probed = True
    report.errors.extend(plan.errors)
    if not plan.probes:
        return
    deferred = plan.deferred or {}
    try:
        warm = [
            deferred.get(host) if future is None else future.result()
            for (_, host, _), future in zip(plan.probes, plan.futures)
        ]
    finally:
        if plan.pool is not None:
            plan.pool.shutdown(wait=True)

    # A warm query can also have been collateral damage: if the caller
    # re-authenticated the shared gateway while this sweep was in flight,
    # probes jumping through it saw the socket rebuilt under them.  Those
    # land here too and are simply retried.
    pending = [
        (index, name, host, control)
        for index, ((name, host, control), result)
        in enumerate(zip(plan.probes, warm))
        if _needs_tunnel_setup(result)
    ]
    if pending:
        _open_login_gateways(pending, logger, config)
        for index, result in _reconnect_login_probes(
            pending, logger, config, debug_ssh,
        ).items():
            warm[index] = result

    for (name, host, control), result in zip(plan.probes, warm):
        if isinstance(result, Exception):
            report.errors.append(
                f"{name}: {host} not reached ({result}); "
                "login-node sessions there not listed"
            )
            continue
        if result is None or result.returncode != 0:
            code = "no result" if result is None else f"exit {result.returncode}"
            report.errors.append(
                f"{name}: tmux query failed on {host} ({code})"
            )
            continue
        # One round trip gave both the session list and each pane's command;
        # an absent pane stays None, which renders as unknown rather than as
        # a dead agent -- an unanswered probe is not evidence.
        found, statuses = parse_login_session_status(result.stdout)
        for sess in found:
            report.logins.append(LoginSession(
                host=host, name=sess, target=name, pane=statuses[sess].command,
                agent_mode=statuses[sess].agent_mode, panes=statuses[sess].panes,
            ))


def _probe_login_sessions(report, config, schedulerless, logger, debug_ssh) -> None:
    """Fill ``report.logins`` with SuCoder tmux sessions on login hosts.

    A schedulerless target holds no allocation, so ``squeue`` says nothing
    about it -- but ``collaborate`` still launches a tmux session there,
    with the same ``exec bash -l`` tail, and a login node has no walltime
    to ever reap it.  The tmux server is the registry here, filtered on the
    same ``sucoder-`` prefix the job names carry, so a session whose local
    record was lost is still found.

    One connection per distinct host, and a host that cannot be reached is
    reported as an error rather than as an absence: an unanswered probe is
    not evidence, the same rule the scheduler and pane queries follow.

    Plan, sweep and fold in one call.  ``sessions`` splits them instead, to
    overlap the sweep with its scheduler queries; this is the form for
    callers with nothing else to be getting on with.
    """
    plan = _start_login_probes(
        _plan_login_probes(config, schedulerless, debug_ssh), debug_ssh,
    )
    _finish_login_probes(report, plan, logger, config, debug_ssh)


def _remote_home_word(path: str) -> str:
    """Shell-quote a remote path, keeping a leading ``~`` expandable.

    ``shlex.quote("~/mirrors/K Agg")`` quotes the tilde too, so the remote
    shell looks for a directory literally named ``~``.  Anchor on ``$HOME``
    instead and quote only the remainder.
    """
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def _probe_session_panes(
    report, config, clusters, logger, debug_ssh, hosts=None,
) -> None:
    """Fill in each entry's ``pane`` with the command its tmux pane runs.

    One ssh per cluster, not one per job: the probe loops over the jobs
    inside a single remote shell, so a listing of N jobs costs one round
    trip rather than N.  *hosts* maps cluster -> ``(host, control)`` as the
    caller already resolved it, so the probe reuses the connection the
    scheduler query just warmed instead of opening a second one to the
    gateway.  Every failure leaves ``pane`` as ``None``, which
    renders as ``-`` and is never reported as a dead agent -- an
    unanswered probe is not evidence, the same rule the scheduler queries
    follow.
    """
    from .mirror import confined_tmux_target
    from .sessions_report import SESSION_PANE_PROBE_SH, job_tmux_command, parse_pane_status

    by_cluster: Dict[str, list] = {}
    for group in report.groups:
        remote = config.targets.get(group.name)
        confined = bool(
            remote is not None and remote.slurm is not None and remote.slurm.confined
        )
        # ``mirror_root`` travels with the group, not with the cluster:
        # targets sharing a gateway need not share a mirror root, and
        # reading it off the cluster's first target would silently aim the
        # WIP lookup at another target's path.
        root = str(getattr(remote, "mirror_root", "") or "~/mirrors")
        for cluster, names in clusters.items():
            if group.name in names:
                by_cluster.setdefault(cluster, []).append(
                    (group.entries, confined, root)
                )
                break

    for cluster, buckets in by_cluster.items():
        entries = [
            (e, confined, root) for bucket, confined, root in buckets for e in bucket
        ]
        if not entries:
            continue
        names = clusters[cluster]
        remote = config.targets[names[0]]
        host, control = (hosts or {}).get(cluster, (None, None))
        lines = []
        for entry, confined, root in entries:
            mirror = entry.mirror or entry.job.token
            session_name, socket = confined_tmux_target(mirror)
            job = shlex.quote(str(entry.job.job_id))
            probe = (
                f"bash -c {shlex.quote(SESSION_PANE_PROBE_SH)} _ "
                f"{shlex.quote(session_name)} {shlex.quote(socket if confined else '')}"
            )
            routed = job_tmux_command(
                probe, job_id=entry.job.job_id, session=session_name,
                socket=socket if confined else "", node=entry.job.node or None,
            )
            lines.append(f'printf "%s\\t" {job}; {routed} 2>/dev/null; echo')
            # Age of this job's own WIP snapshot on the shared mirror.  The
            # ref is per job now, so it answers for this allocation and not
            # for whichever one wrote last.
            if entry.mirror:
                mirror_path = _remote_home_word(f"{root.rstrip('/')}/{entry.mirror}")
                ref = shlex.quote(wip_job_ref(entry.mirror, entry.job.job_id))
                lines.append(
                    f'printf "wip%s\\t" {job}; '
                    f"git -C {mirror_path} log -1 --format=%cr {ref} 2>/dev/null; echo"
                )
        try:
            if control is None:
                host = remote.gateway
                control = _control_for_host(remote, host, debug_ssh)
            result = _capture_over_tunnel(
                control, host, "\n".join(lines), logger=logger,
                config=config, debug=debug_ssh, timeout=90,
            )
        except Exception as exc:  # noqa: BLE001 -- probe is advisory
            report.errors.append(f"{cluster}: pane probe skipped ({exc})")
            continue
        if result.returncode != 0:
            report.errors.append(
                f"{cluster}: pane probe failed (exit {result.returncode}); "
                "'agent exited' not reported for these jobs"
            )
            continue
        panes, wips = {}, {}
        for line in result.stdout.splitlines():
            key, _, value = line.partition("\t")
            key = key.strip()
            if not value.strip():
                continue
            if key.startswith("wip") and key[3:].isdigit():
                wips[int(key[3:])] = value.strip()
            elif key.isdigit():
                panes[int(key)] = parse_pane_status(value)
        for entry, _, _ in entries:
            status = panes.get(entry.job.job_id)
            if status is not None:
                entry.pane, entry.agent_mode, entry.panes = status
            entry.wip = wips.get(entry.job.job_id)


@app.command("nodes")
def nodes(
    ctx: typer.Context,
    partition: Optional[str] = typer.Argument(
        None,
        help="SLURM partition to query (defaults to the target's slurm.partition).",
    ),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Increase console logging."
    ),
) -> None:
    """Show compute-node availability for a SLURM partition (read-only).

    Reuses the target's warm gateway ControlMaster, so it costs no OTP
    when a tunnel is already up (and falls back to a fresh,
    OTP-prompting connection otherwise).  Runs ``sinfo`` on the login
    node and prints one row per node --- state, CPUs
    (Allocated/Idle/Other/Total) and load --- followed by the
    drained/down nodes and their reasons.

    The partition defaults to the target's ``slurm.partition``; an
    optional positional argument overrides it (e.g. ``savio3_gpu``).
    Composes with ``collaborate --node`` / ``--local-disk``: see which
    nodes are free, then aim at one.

    Caveat: ``sinfo`` reports SLURM state, not Lustre health.  A node can
    show ``idle`` while its filesystem mount is wedged, so weigh the
    drain reasons and any anomalous load on an otherwise-idle node --- the
    query cannot promise a node's filesystem is healthy.
    """
    config = _get_config(ctx)
    remote = _get_active_target(ctx)
    if remote is None:
        typer.echo(
            "`nodes` needs a remote target; pass one with -T, "
            "e.g. `sucoder -T savio-node nodes`.",
            err=True,
        )
        raise typer.Exit(code=2)

    part = partition or (remote.slurm.partition if remote.slurm else None)
    if not part:
        typer.echo(
            "No partition given and the target has no `slurm.partition`. "
            "Pass one explicitly, e.g. `sucoder -T <target> nodes savio3`.",
            err=True,
        )
        raise typer.Exit(code=2)

    if not _PARTITION_RE.match(part):
        typer.echo(
            f"Invalid partition name {part!r}; expected letters, digits, and "
            "'_', '-', '.', ',' (e.g. savio3 or savio3,savio4_htc).",
            err=True,
        )
        raise typer.Exit(code=2)

    logger = setup_logger("sucoder.nodes", config.log_dir, verbose)
    debug_ssh = _get_debug_ssh(ctx)

    from .tunnel import SshControl

    # A jump-less control to the gateway.  On BRC `ssh <gateway>` lands
    # on a login node (the same host `_build_executor` pins via `ssh
    # <gateway> hostname`), where the SLURM client commands live, so we
    # can run sinfo directly over this socket without pinning a node.
    gw_control = SshControl(
        gateway=remote.gateway,
        **remote.ssh_control_kwargs(),
        debug=debug_ssh,
    )
    try:
        _connect_with_retry(gw_control, remote.gateway, logger, config=config)
    except Exception as exc:  # noqa: BLE001 -- surface any setup failure
        typer.echo(f"Failed to reach gateway {remote.gateway}: {exc}" + _ssh_debug_hint(debug_ssh), err=True)
        raise typer.Exit(code=1) from exc

    q = shlex.quote(part)
    avail = _run_remote_capture(
        gw_control,
        remote.gateway,
        f'sinfo -p {q} -N -o "%N %6t %.15C %.6O"',
        debug=debug_ssh,
    )
    if avail.returncode != 0:
        detail = avail.stderr.strip() or avail.stdout.strip() or "(no output)"
        typer.echo(
            f"`sinfo -p {part}` failed on {remote.gateway} "
            f"(exit {avail.returncode}): {detail}",
            err=True,
        )
        raise typer.Exit(code=1)

    drain = _run_remote_capture(
        gw_control, remote.gateway, f"sinfo -p {q} -R", debug=debug_ssh
    )

    typer.echo(f"Partition {part}:")
    typer.echo(avail.stdout.rstrip("\n"))
    typer.echo("")
    typer.echo("Drained/down nodes (admins often drain sick nodes):")
    if drain.returncode != 0:
        # Don't masquerade a failed query as a healthy partition.
        typer.echo("  (could not query drain reasons)")
        detail = drain.stderr.strip()
        if detail:
            typer.echo(f"  sinfo -R failed: {detail}", err=True)
    else:
        # `sinfo -R` prints a header row even when nothing is drained, so
        # a header-only result (<= 1 line) means "none".
        drain_lines = drain.stdout.strip().splitlines()
        if len(drain_lines) <= 1:
            typer.echo("  (none reported)")
        else:
            typer.echo(drain.stdout.rstrip("\n"))

    typer.echo(
        "\nNote: sinfo reports SLURM state, not Lustre health --- a node can "
        "show 'idle' while its filesystem mount is wedged. Weigh drain "
        "reasons and anomalous load on idle nodes accordingly.",
        err=True,
    )


# ----------------------------------------------------------------------
# Persistent (warm) tunnels — the cheap hops cost no compute money, so
# keeping the gateway / login-node / DTN ControlMasters alive removes the
# OTP friction from every `collaborate` and lets plain ssh / Emacs TRAMP
# ride the same mux.  This is the `up`/`status` spike; `down` is included
# so the warm sockets can be torn down and re-tested.
# ----------------------------------------------------------------------

tunnel_app = typer.Typer(
    help="Keep the cheap SSH tunnels (gateway/login/DTN) to a target warm.",
)
app.add_typer(tunnel_app, name="tunnel")


def _resolve_tunnel_target(ctx: typer.Context):
    """Return ``(RemoteConfig, target_name)`` for a `tunnel` subcommand.

    The tunnel commands are target-scoped, not mirror-scoped: they bring
    up the hops shared by every mirror on that cluster.  A ``-T <target>``
    is therefore required.
    """
    remote = _get_active_target(ctx)
    target_name = (ctx.obj or {}).get("target_name") if ctx.obj else None
    if remote is None or not target_name:
        typer.echo(
            "`tunnel` requires a target: `sucoder -T <target> tunnel ...`",
            err=True,
        )
        raise typer.Exit(code=2)
    return remote, target_name


@app.command("cert")
def cert(
    ctx: typer.Context,
    user: Optional[str] = typer.Option(
        None, "--user",
        help="BRC username (default: $BRC_USER or your local login name).",
    ),
    lifetime: str = typer.Option(
        "12h", "--lifetime",
        help="Requested cert lifetime (the MSM CA caps this at 12h).",
    ),
) -> None:
    """Mint a short-lived BRC SSH certificate for this target's gateway.

    Prompts for your BRC PIN + one-time code, POSTs them to the MSM CA, and
    writes the cert to the target's ``cert_file`` so subsequent connections
    (and `tunnel up`) are OTP-free until it expires.  Requires ``-T <target>``.
    """
    from . import cert as cert_mod

    remote, target_name = _resolve_tunnel_target(ctx)
    if not remote.cert_file:
        typer.echo(
            f"Target {target_name} has no `cert_file`; nothing to mint into. "
            "Add e.g. `cert_file: ~/.ssh/ssh_certs/brc_cert` under the target.",
            err=True,
        )
        raise typer.Exit(code=2)
    config = _get_config(ctx)
    username = user or os.environ.get("BRC_USER") or remote.remote_user or config.human_user
    typer.echo(f"Minting a {lifetime} BRC cert for {username} @ {remote.gateway} ...")
    pin = typer.prompt("BRC PIN", hide_input=True)
    otp = typer.prompt("BRC OTP")
    try:
        data = cert_mod.mint(
            remote.cert_file, cert_mod.DEFAULT_CA_URL, username, pin, otp, lifetime,
        )
    except cert_mod.CertError as exc:
        typer.echo(f"Cert request failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    glyph, msg = _cert_status(str(remote.cert_file))
    typer.echo(f"  {glyph} {msg}")
    key_id = data.get("key_id")
    typer.echo(
        f"Minted for {username}{f' (key id {key_id})' if key_id else ''}. "
        f"`sucoder -T {target_name} tunnel up` is OTP-free until it expires."
    )


def _tunnel_session_name(target_name: str) -> str:
    """Session key for a target's warm-tunnel state (login-node pin)."""
    return f"tunnel-{target_name}"


def _warm_free_tunnels(remote, session, logger, *, debug_ssh: bool, config=None):
    """Bring the gateway, login-node, and DTN ControlMasters online.

    Returns ``(gw_control, ln_control, dtn_control)``.  ``ln_control``
    may be ``None`` if the login node could not be pinned; ``dtn_control``
    may be ``None`` if the DTN is unreachable (it is optional).  Pins and
    persists the login node into *session* on first run.
    """
    import subprocess as _sp
    from .tunnel import SshControl, TunnelError

    if remote.host:
        control = _direct_control(remote, session, logger, debug_ssh=debug_ssh, config=config)
        return control, control, control

    gw_control = SshControl(
        gateway=remote.gateway,
        **remote.ssh_control_kwargs(),
        debug=debug_ssh,
    )
    _connect_with_retry(gw_control, remote.gateway, logger, config=config)

    # Pin a login node through the (now warm) gateway if we don't have one.
    if not session.login_node:
        pin_cmd = ["ssh", *gw_control.ssh_options(), remote.gateway, "hostname"]
        try:
            result = _sp.run(pin_cmd, capture_output=True, text=True, check=True)
            session.login_node = result.stdout.strip()
            session.save()
            logger.info("Pinned login node: %s", session.login_node)
        except _sp.CalledProcessError as exc:
            logger.warning(
                "Could not pin login node: %s", (exc.stderr or "").strip(),
            )

    ln_control = None
    if session.login_node:
        ln_control = SshControl(
            gateway=session.login_node,
            **remote.ssh_control_kwargs(),
            jump_host=remote.gateway,
            jump_control=gw_control,
            debug=debug_ssh,
        )
        try:
            _connect_with_retry(ln_control, session.login_node, logger)
        except TunnelError as exc:
            logger.warning("Login node %s unreachable: %s", session.login_node, exc)
            ln_control = None

    dtn_control = SshControl(
        gateway=remote.transfer_host,
        **remote.ssh_control_kwargs(),
        jump_host=remote.gateway,
        jump_control=gw_control,
        debug=debug_ssh,
    )
    try:
        # DTN is optional; ride out only a brief transient blip.
        _connect_with_retry(dtn_control, remote.transfer_host, logger, max_wait=6)
    except TunnelError as exc:
        logger.warning("DTN %s unreachable: %s", remote.transfer_host, exc)
        dtn_control = None

    return gw_control, ln_control, dtn_control


@tunnel_app.command("up")
def tunnel_up(
    ctx: typer.Context,
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    no_config_edit: bool = typer.Option(
        False,
        "--no-config-edit",
        help="Warm the sockets but do not touch ~/.ssh/config.",
    ),
) -> None:
    """Authenticate once and warm the gateway/login/DTN ControlMasters.

    Subsequent `sucoder -T <target> collaborate`, plain `ssh`, and Emacs
    TRAMP reuse these warm sockets without a fresh OTP prompt.  Unless
    `--no-config-edit` is given, writes a managed `~/.ssh/config` block of
    `<target>-gw`/`-ln`/`-dtn` aliases pointing at the same sockets.
    """
    import getpass
    from . import sshconfig
    from .session import RemoteSession
    from .tunnel import TunnelError

    config = _get_config(ctx)
    remote, target_name = _resolve_tunnel_target(ctx)
    logger = setup_logger("sucoder.tunnel", config.log_dir, verbose)
    debug_ssh = _get_debug_ssh(ctx)
    session = RemoteSession.load(_tunnel_session_name(target_name))

    try:
        gw, ln, dtn = _warm_free_tunnels(
            remote, session, logger, debug_ssh=debug_ssh, config=config,
        )
    except TunnelError as exc:
        typer.echo(str(exc) + _ssh_debug_hint(debug_ssh), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Warm tunnels for target {target_name} (ControlPersist {remote.control_persist}):")
    if remote.host:
        typer.echo(f"  {'✓' if gw.is_active() else '✗'} host     {remote.host}")
        typer.echo("Direct target: using the configured SSH host; no cluster aliases needed.")
        return
    typer.echo(f"  {'✓' if gw and gw.is_active() else '✗'} gateway  {remote.gateway}")
    if session.login_node:
        typer.echo(f"  {'✓' if ln and ln.is_active() else '✗'} login    {session.login_node}")
    else:
        typer.echo("  ✗ login    (not pinned)")
    typer.echo(f"  {'✓' if dtn and dtn.is_active() else '✗'} DTN      {remote.transfer_host}")

    if no_config_edit:
        return

    # ssh_control_kwargs() already carries a ``user`` (the target's bare
    # ``remote_user``, possibly None) so SshControl gets it too; override it
    # here with the human_user fallback so the written ssh_config block still
    # emits a ``User`` line for plain ``ssh <target>-gw`` / TRAMP even when
    # ``remote_user`` is unset.  Passing ``user=`` alongside the splat would
    # collide (TypeError: multiple values for keyword argument 'user').
    ssh_kwargs = remote.ssh_control_kwargs()
    ssh_kwargs["user"] = remote.remote_user or config.human_user
    block = sshconfig.render_block(
        target_name,
        remote.gateway,
        remote.transfer_host,
        login_node=session.login_node,
        **ssh_kwargs,
    )
    path = sshconfig.write_block(block, target_name)
    aliases = sshconfig.alias_names(target_name)
    typer.echo(
        f"Wrote ~/.ssh/config block: {aliases['gw']}, {aliases['ln']}, {aliases['dtn']}  ({path})"
    )


@tunnel_app.command("status")
def tunnel_status(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    deep: Annotated[bool, typer.Option(
        "--deep", help="Probe remote connectivity too (can take about 90s per hop).",
    )] = False,
) -> None:
    """Check local SSH masters; use --deep to test remote connectivity."""
    from . import sshconfig
    from .session import RemoteSession
    from .tunnel import SshControl

    remote, target_name = _resolve_tunnel_target(ctx)
    session = RemoteSession.load(_tunnel_session_name(target_name))

    gw = SshControl(gateway=remote.gateway, **remote.ssh_control_kwargs())
    hops = [("gateway", remote.gateway, gw)]
    if session.login_node and not remote.host:
        hops.append((
            "login", session.login_node,
            SshControl(
                gateway=session.login_node,
                **remote.ssh_control_kwargs(),
                jump_host=remote.gateway,
                jump_control=gw,
            ),
        ))
    if remote.host:
        hops = [("host", remote.host, gw)]
    else:
        hops.append((
            "dtn", remote.transfer_host,
            SshControl(
                gateway=remote.transfer_host,
                **remote.ssh_control_kwargs(),
                jump_host=remote.gateway,
                jump_control=gw,
            ),
        ))

    results = []
    for name, host, ctrl in hops:
        if deep:
            typer.echo(f"Checking {name} {host} (remote liveness probe) ...", err=True)
        results.append({"hop": name, "host": host, "active": ctrl.is_active(deep=deep)})
    cfg_present = sshconfig.block_present(target_name)

    if json_output:
        import json
        typer.echo(json.dumps(
            {"target": target_name, "ssh_config": cfg_present, "hops": results},
            indent=2,
        ))
        return

    typer.echo(f"Warm tunnels for target {target_name}:")
    for r in results:
        mark = "✓ ACTIVE" if r["active"] else "✗ DEAD  "
        typer.echo(f"  {mark}  {r['hop']:<8} {r['host']}")
    typer.echo(f"  ssh_config block: {'present' if cfg_present else 'absent'}")
    if not deep:
        typer.echo("  Local master checks only; use --deep to test remote connectivity.")


def _parse_cert_time(raw: str):
    """Parse an ssh-keygen ``Valid: ... to <ts>`` timestamp; None if unknown.

    ssh-keygen prints local-time stamps whose exact format varies by
    OpenSSH version, so try the common ones and give up gracefully.
    """
    import datetime

    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def _cert_status(cert_file: str):
    """Best-effort status of a gateway SSH cert for ``tunnel doctor``.

    Returns ``(glyph, message)`` and never raises.  ``glyph`` is ``✓``
    (present/valid), ``•`` (configured but not minted / unreadable), or
    ``⚠`` (expired or expiring soon).
    """
    import datetime
    import os
    import subprocess as _sp

    key = os.path.expanduser(cert_file)
    pub = key + "-cert.pub"
    if not os.path.exists(pub):
        return ("•", f"cert configured but not minted ({pub} absent) — "
                     "mint one with `sucoder -T <target> cert`")
    try:
        out = _sp.run(
            ["ssh-keygen", "-L", "-f", pub],
            capture_output=True, text=True, timeout=5, check=False,
        ).stdout
    except (OSError, _sp.SubprocessError):
        return ("•", f"cert present ({pub}); ssh-keygen unavailable to read validity")
    valid_line = next(
        (ln.strip() for ln in out.splitlines() if "Valid:" in ln), ""
    )
    to_raw = valid_line.split(" to ", 1)[-1].strip() if " to " in valid_line else ""
    expires = _parse_cert_time(to_raw)
    if expires is None:
        return ("✓", f"cert present ({valid_line or pub})")
    now = datetime.datetime.now()
    if expires <= now:
        return ("⚠", f"cert EXPIRED ({to_raw}) — re-mint: `sucoder -T <target> cert`")
    if expires - now <= datetime.timedelta(hours=2):
        return ("⚠", f"cert expires soon ({to_raw}) — re-mint before it lapses")
    return ("✓", f"cert valid to {to_raw}")


@tunnel_app.command("doctor")
def tunnel_doctor(ctx: typer.Context) -> None:
    """Diagnose ssh_config / session issues that silently break tunnel reuse.

    The headline check is *shadowing*: a ``Host *`` (or other matching)
    block earlier in ``~/.ssh/config`` that sets ``ControlPath``/
    ``ControlMaster`` overrides the managed aliases (ssh uses the first
    value per keyword), so ssh looks for the wrong socket and
    re-authenticates.  Also flags a missing block and login-node pin
    drift.  Exits non-zero if any problem is found.
    """
    from . import sshconfig
    from .session import RemoteSession

    remote, target_name = _resolve_tunnel_target(ctx)
    if remote.host:
        typer.echo(f"Direct SSH target {target_name}: {remote.host}")
        typer.echo("Uses the configured host/SSH alias; no cluster aliases or login-node pin required.")
        typer.echo("Run `tunnel status` to check the connection.")
        return
    session = RemoteSession.load(_tunnel_session_name(target_name))
    aliases = sshconfig.alias_names(target_name)
    problems = 0

    typer.echo(f"tunnel doctor — target {target_name}:")

    # 1. Managed block present?
    if sshconfig.block_present(target_name):
        typer.echo(
            f"  ✓ ssh_config block present "
            f"({aliases['gw']}, {aliases['ln']}, {aliases['dtn']})"
        )
    else:
        problems += 1
        typer.echo(
            "  ✗ ssh_config block missing — run "
            f"`sucoder -T {target_name} tunnel up`"
        )

    # 2. Shadowing Host/Match blocks before ours (the ControlPath trap).
    shadow = sshconfig.find_shadowing_hosts(target_name)
    if shadow:
        problems += 1
        typer.echo(
            "  ✗ a block BEFORE the managed block shadows its connection "
            "sharing (ssh uses the first value per keyword):"
        )
        for label, key in shadow:
            typer.echo(f"      `{label}` sets {key} — the alias's {key} is ignored.")
        typer.echo(
            f"    Fix: re-run `sucoder -T {target_name} tunnel up` (writes the "
            "block at the top), or move the block above that stanza."
        )
    else:
        typer.echo("  ✓ no preceding block shadows the managed aliases")

    # 3. Login-node pin drift: alias HostName vs the pinned node.
    if session.login_node:
        configured = sshconfig.managed_hostnames(target_name).get(aliases["ln"])
        if configured and configured != session.login_node:
            problems += 1
            typer.echo(
                f"  ✗ login alias HostName ({configured}) != pinned login "
                f"node ({session.login_node}) — re-run "
                f"`sucoder -T {target_name} tunnel up` to re-pin."
            )
        else:
            typer.echo(f"  ✓ login node pinned: {session.login_node}")
    else:
        typer.echo(
            f"  • login node not pinned yet — run "
            f"`sucoder -T {target_name} tunnel up`"
        )

    # 3b. Mirror-vs-tunnel login-node drift.  collaborate/attach/renew dial the
    #     *mirror* session's login node, pinned independently of this tunnel
    #     session, so it can drift onto a stale node.  Informational only: it
    #     self-heals (each mirror command adopts the warm tunnel node), so it
    #     doesn't fail the exit code -- but surfacing it explains a transient
    #     wedge and the auto-repin.
    if session.login_node:
        mirror_pins = RemoteSession.login_nodes_for_target(target_name)
        drifted = {k: n for k, n in mirror_pins.items() if n != session.login_node}
        if drifted:
            typer.echo(
                f"  • mirror session pin(s) differ from the warm login node "
                f"({session.login_node}) — they auto-reconcile on the next "
                "collaborate/attach/renew:"
            )
            for key, node in sorted(drifted.items()):
                typer.echo(f"      {key}: {node}")
        elif mirror_pins:
            typer.echo("  ✓ mirror sessions agree with the warm login node")

    # 4. Gateway SSH certificate (optional; enables passwordless gateway auth).
    #    Informational only — a missing/expired cert just means a password
    #    prompt, it doesn't break tunnel reuse, so it never fails the exit code.
    if remote.cert_file:
        glyph, msg = _cert_status(str(remote.cert_file))
        typer.echo(f"  {glyph} {msg}")

    typer.echo("  (run `tunnel status` to check whether the sockets are live)")
    if problems:
        typer.echo(f"\n{problems} problem(s) found.", err=True)
        raise typer.Exit(code=1)
    typer.echo("\nAll checks passed.")


@tunnel_app.command("down")
def tunnel_down(
    ctx: typer.Context,
    prune: bool = typer.Option(
        False, "--prune", help="Also remove the ~/.ssh/config block.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
) -> None:
    """Close the warm tunnels for a target (`ssh -O exit` on each socket)."""
    from . import sshconfig
    from .session import RemoteSession
    from .tunnel import SshControl

    config = _get_config(ctx)
    remote, target_name = _resolve_tunnel_target(ctx)
    logger = setup_logger("sucoder.tunnel", config.log_dir, verbose)
    session = RemoteSession.load(_tunnel_session_name(target_name))

    # Close children before the gateway they ride on.
    hosts = [h for h in (session.login_node, remote.transfer_host, remote.gateway) if h]
    if remote.host:
        hosts = [remote.host]
    for host in hosts:
        SshControl(gateway=host, **remote.ssh_control_kwargs()).close(logger)
        typer.echo(f"  closed {host}")

    if prune and sshconfig.remove_block(target_name):
        typer.echo(f"Removed ~/.ssh/config block for {target_name}.")


def _forward_spec(local_port: int, remote_port: int) -> str:
    """The ssh ``-L`` spec used for compute-node service forwards.

    The connection terminates *on the node* (``localhost`` is resolved
    there), so services bound to 127.0.0.1 — the common default for
    Jupyter-style token URLs — are reachable.
    """
    return f"{local_port}:localhost:{remote_port}"


def _mux_forward(action: str, spec: str, socket_path: str, node: str):
    """Run ``ssh -O forward|cancel -L <spec>`` against *node*'s mux socket.

    Returns ``(returncode, stderr)``.  ``-O`` requests are mux *control*
    operations: they open no remote session, so they succeed even when
    the master is session-saturated (sshd ``MaxSessions`` — the
    "Session open refused by peer" state), unlike spawning a shell.
    """
    import subprocess as _sp

    try:
        result = _sp.run(
            ["ssh", "-O", action, "-L", spec,
             "-o", f"ControlPath={socket_path}", node],
            capture_output=True,
            stdin=_sp.DEVNULL,
            text=True,
            check=False,
            timeout=15,
        )
    except _sp.TimeoutExpired:
        return -1, "mux request timed out"
    return result.returncode, (result.stderr or "").strip()


def _resolve_forward_node(target_name: str, explicit: Optional[str]):
    """Pick the compute node for a forward; raise typer.Exit if ambiguous."""
    from .session import RemoteSession

    if explicit:
        return explicit
    nodes = RemoteSession.compute_nodes_for_target(target_name)
    distinct = sorted({n for n in nodes.values() if n})
    if len(distinct) == 1:
        return distinct[0]
    if not distinct:
        typer.echo(
            f"No collaborate session records a compute node for target "
            f"{target_name} — pass --node (e.g. from `squeue --me`).",
            err=True,
        )
        raise typer.Exit(code=2)
    typer.echo("Multiple compute nodes in play — pick one with --node:", err=True)
    for key, n in sorted(nodes.items()):
        typer.echo(f"  {n}  (session {key})", err=True)
    raise typer.Exit(code=2)


@tunnel_app.command("forward")
def tunnel_forward(
    ctx: typer.Context,
    port: int = typer.Argument(
        ..., min=1, max=65535,
        help="Port the service listens on, on the compute node.",
    ),
    node: Optional[str] = typer.Option(
        None, "--node",
        help="Compute node running the service (default: the node recorded "
             "by this target's collaborate session).",
    ),
    local_port: Optional[int] = typer.Option(
        None, "--local-port", min=1, max=65535,
        help="Local listen port (default: same as PORT).",
    ),
    cancel: bool = typer.Option(
        False, "--cancel", help="Tear down a previously created forward.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
) -> None:
    """Forward localhost:PORT to a compute node's localhost:PORT.

    Rides the warm ControlMasters: if a collaborate session already
    holds a mux to the node, the forward is added to it with **zero new
    authentication**; otherwise a node master is established through the
    gateway/login sockets (no OTP).  The forward terminates on the node,
    so loopback-bound services (Jupyter, claude-science, …) work.  After
    this, open the service's printed URL with the host replaced by
    ``localhost``.
    """
    from .session import RemoteSession
    from .tunnel import SshControl, TunnelError

    config = _get_config(ctx)
    remote, target_name = _resolve_tunnel_target(ctx)
    logger = setup_logger("sucoder.tunnel", config.log_dir, verbose)
    debug_ssh = _get_debug_ssh(ctx)
    session = RemoteSession.load(_tunnel_session_name(target_name))
    local = local_port or port

    if cancel:
        record = next(
            (f for f in session.forwards
             if f.get("local_port") == local
             and (node is None or f.get("node") == node)),
            None,
        )
        if record is None:
            typer.echo(
                f"No recorded forward on localhost:{local} for target "
                f"{target_name} (see `tunnel forwards`).",
                err=True,
            )
            raise typer.Exit(code=1)
        spec = _forward_spec(record["local_port"], record["remote_port"])
        sock = SshControl(
            gateway=record["node"], **remote.ssh_control_kwargs(),
        ).socket_path
        rc, err = _mux_forward("cancel", spec, str(sock), record["node"])
        session.forwards = [f for f in session.forwards if f is not record]
        session.save()
        if rc == 0:
            typer.echo(
                f"✓ cancelled localhost:{record['local_port']} → "
                f"{record['node']}:{record['remote_port']}"
            )
        else:
            # A dead master already dropped its listeners; removing the
            # record is all that's left to do.
            typer.echo(
                f"Removed the record; mux cancel failed ({err or f'rc={rc}'}) "
                "— the node master is probably gone, so the listener is too."
            )
        return

    if remote.host and node and node != remote.host:
        typer.echo("--node cannot override a direct SSH target.", err=True)
        raise typer.Exit(code=1)
    node = remote.host or _resolve_forward_node(target_name, node)

    existing = next(
        (f for f in session.forwards if f.get("local_port") == local), None,
    )
    if existing:
        typer.echo(
            f"localhost:{local} already forwards to {existing.get('node')}:"
            f"{existing.get('remote_port')} — cancel it first:\n"
            f"  sucoder -T {target_name} tunnel forward {local} --cancel",
            err=True,
        )
        raise typer.Exit(code=1)

    if remote.host:
        try:
            node_control = _direct_control(remote, session, logger, debug_ssh=debug_ssh, config=config)
        except TunnelError as exc:
            typer.echo(str(exc) + _ssh_debug_hint(debug_ssh), err=True)
            raise typer.Exit(code=1) from exc
    else:
        # Reuse a live node master (e.g. a running collaborate session's)
        # outright; only when there is none do we walk the gw -> ln -> node
        # chain, and the warm gw/ln sockets make that OTP-free.
        gw_control = SshControl(
            gateway=remote.gateway, **remote.ssh_control_kwargs(), debug=debug_ssh,
        )
        ln_control = SshControl(
            gateway=session.login_node, **remote.ssh_control_kwargs(),
            jump_host=remote.gateway, jump_control=gw_control, debug=debug_ssh,
        ) if session.login_node else None
        node_control = SshControl(
            gateway=node, **remote.ssh_control_kwargs(),
            jump_host=session.login_node,
            jump_control=ln_control, debug=debug_ssh,
        )
        try:
            if not node_control.is_active():
                if not session.login_node:
                    typer.echo(
                        f"Login node not pinned — run `sucoder -T {target_name} "
                        "tunnel up` first.",
                        err=True,
                    )
                    raise typer.Exit(code=1)
                _connect_with_retry(gw_control, remote.gateway, logger, config=config)
                _connect_with_retry(ln_control, session.login_node, logger)
                _connect_with_retry(node_control, node, logger)
        except TunnelError as exc:
            typer.echo(str(exc) + _ssh_debug_hint(debug_ssh), err=True)
            raise typer.Exit(code=1) from exc

    spec = _forward_spec(local, port)
    rc, err = _mux_forward("forward", spec, str(node_control.socket_path), node)
    if rc != 0:
        hint = ""
        if "address already in use" in err.lower():
            hint = (
                f"\nlocalhost:{local} is taken on this machine — pick "
                "another with --local-port."
            )
        typer.echo(f"Could not add forward ({err or f'rc={rc}'}).{hint}", err=True)
        raise typer.Exit(code=1)

    session.forwards.append(
        {"local_port": local, "node": node, "remote_port": port},
    )
    session.save()
    typer.echo(f"✓ forwarding localhost:{local} → {node}:{port}")
    typer.echo(f"  open:    http://localhost:{local}/")
    typer.echo(
        f"  cancel:  sucoder -T {target_name} tunnel forward {local} --cancel"
    )


@tunnel_app.command("forwards")
def tunnel_forwards(ctx: typer.Context) -> None:
    """List this target's recorded port forwards and probe their masters."""
    from .session import RemoteSession
    from .tunnel import SshControl

    remote, target_name = _resolve_tunnel_target(ctx)
    session = RemoteSession.load(_tunnel_session_name(target_name))
    if not session.forwards:
        typer.echo(f"No forwards recorded for target {target_name}.")
        return
    typer.echo(f"Forwards for target {target_name}:")
    for f in session.forwards:
        node_name = f.get("node", "?")
        live = SshControl(
            gateway=node_name, **remote.ssh_control_kwargs(),
        ).is_active(deep=False)
        glyph = "✓" if live else "✗"
        status = (
            "mux live" if live
            else "mux DOWN — re-run `tunnel forward` to re-establish"
        )
        typer.echo(
            f"  {glyph} localhost:{f.get('local_port')} → "
            f"{node_name}:{f.get('remote_port')}  ({status})"
        )


@app.command("mirrors-list")
def mirrors_list(ctx: typer.Context) -> None:
    """Display configured mirrors with their canonical repositories."""
    config = _get_config(ctx)
    entries = sorted(config.mirrors.items())
    if not entries:
        typer.echo("No mirrors configured.")
        return

    name_width = max(len("Mirror"), *(len(name) for name, _ in entries))
    branch_width = max(
        len("Base"),
        *(len(settings.default_base_branch or "(auto)") for _, settings in entries),
    )

    header = f"{'Mirror':<{name_width}}  {'Base':<{branch_width}}  Canonical Repo  Mirror Path"
    typer.echo(header)
    typer.echo("-" * len(header))

    for name, settings in entries:
        canonical = str(settings.canonical_repo)
        mirror_path = str(config.mirror_root / settings.mirror_dirname)
        base = settings.default_base_branch or "(auto)"
        typer.echo(f"{name:<{name_width}}  {base:<{branch_width}}  {canonical}  {mirror_path}")


@list_app.command("mirrors")
def list_mirrors(ctx: typer.Context) -> None:
    """Display configured mirrors (nested spelling of ``mirrors-list``)."""
    mirrors_list(ctx)


@list_app.command("harnesses")
def list_harnesses(ctx: typer.Context) -> None:
    """List built-in harness profiles and configured custom harnesses."""
    config = _get_config(ctx)
    configured: Dict[str, Set[str]] = defaultdict(set)
    configured_models: Dict[str, Set[str]] = defaultdict(set)

    if config.agent_launcher is not None and config.agent_launcher.command:
        name = Path(config.agent_launcher.command[0]).name
        configured[name].add("global")
        if config.agent_launcher.model:
            configured_models[name].add(config.agent_launcher.model)

    for mirror_name, settings in config.mirrors.items():
        launcher = settings.agent_launcher
        if not launcher.command:
            continue
        name = Path(launcher.command[0]).name
        configured[name].add(mirror_name)
        if launcher.model:
            configured_models[name].add(launcher.model)

    builtin_types = {
        agent_type.name.lower(): agent_type
        for agent_type in AGENT_PROFILES
        if agent_type is not AgentType.UNKNOWN
    }
    names = sorted(set(builtin_types) | set(configured))
    rows = []
    for name in names:
        agent_type = builtin_types.get(name, AgentType.UNKNOWN)
        capabilities = HARNESS_CAPABILITIES[agent_type]
        rows.append((
            name,
            "built-in" if name in builtin_types else "custom",
            capabilities.shell,
            capabilities.files,
            capabilities.skills,
            capabilities.mcp,
            capabilities.subagents,
            capabilities.providers,
            capabilities.approval,
            ", ".join(sorted(configured.get(name, set()))) or "-",
            ", ".join(sorted(configured_models.get(name, set()))) or "-",
        ))

    headers = (
        "Harness", "Profile", "Shell", "Files", "Skills", "MCP",
        "Subagents", "Providers", "Approval", "Configured for",
    )
    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]
    header = "  ".join(
        f"{label:<{widths[index]}}" for index, label in enumerate(headers)
    ) + "  Default model(s)"
    typer.echo(header)
    typer.echo("-" * len(header))
    for row in rows:
        typer.echo("  ".join(
            f"{value:<{widths[index]}}" for index, value in enumerate(row[:-1])
        ) + f"  {row[-1]}")


@list_app.command("models")
def list_models(
    ctx: typer.Context,
    pattern: Optional[str] = typer.Argument(
        None,
        help="Optional model-name pattern for provider or harness discovery.",
    ),
    harness: Optional[str] = typer.Option(
        None,
        "--harness",
        "-H",
        help="Ask a harness for available models (supported for aider, opencode, and kimi).",
    ),
    provider: Optional[str] = typer.Option(
        None,
        "--provider",
        "-P",
        help="Ask a configured provider for available models.",
    ),
) -> None:
    """List available models from a provider or harness catalog."""
    config = _get_config(ctx)
    if harness is not None and provider is not None:
        typer.echo("Choose either --harness or --provider, not both.", err=True)
        raise typer.Exit(code=2)

    configured_providers = sorted(
        name
        for name, settings in config.providers.items()
        if settings.credential in config.credentials
    )
    if harness is None and provider is None:
        if len(configured_providers) == 1:
            provider = configured_providers[0]
        elif len(configured_providers) > 1:
            typer.echo(
                "More than one model provider is configured: "
                + ", ".join(configured_providers),
                err=True,
            )
            typer.echo(
                "Select one with: sucoder list models --provider NAME [PATTERN]",
                err=True,
            )
            raise typer.Exit(code=2)

    if provider is not None:
        settings = config.providers.get(provider)
        if settings is None:
            typer.echo(f"Unknown provider: {provider}", err=True)
            raise typer.Exit(code=2)
        if settings.credential not in config.credentials:
            typer.echo(
                f"Provider {provider!r} has no configured credential. "
                "See `sucoder list providers`.",
                err=True,
            )
            raise typer.Exit(code=2)
        if provider != "openrouter":
            typer.echo(
                f"Provider {provider!r} does not have a SuCoder "
                "model-discovery adapter yet.",
                err=True,
            )
            raise typer.Exit(code=2)

        logger = setup_logger("sucoder.models", config.log_dir, False)
        executor = _build_executor(
            config,
            logger,
            dry_run=False,
            use_sudo_for_agent=_get_use_sudo_for_agent(ctx, config),
            cli_ctx=ctx,
        )
        credential = config.credentials[settings.credential]
        try:
            result = executor.run_human(
                ["pass", "show", credential.pass_entry],
                check=False,
                capture_output=True,
            )
        except FileNotFoundError:
            typer.echo(
                "Could not resolve provider credentials because `pass` is "
                "not installed or not on PATH.",
                err=True,
            )
            raise typer.Exit(code=1) from None
        if result.returncode != 0:
            typer.echo(
                f"Could not read credential {settings.credential!r} from pass "
                f"entry {credential.pass_entry!r} (exit {result.returncode}).",
                err=True,
            )
            raise typer.Exit(code=1)
        secret_lines = result.stdout.splitlines()
        if not secret_lines or not secret_lines[0]:
            typer.echo(
                f"Pass entry {credential.pass_entry!r} has an empty first line.",
                err=True,
            )
            raise typer.Exit(code=1)

        query = urllib.parse.urlencode({"q": pattern}) if pattern else ""
        url = settings.base_url.rstrip("/") + "/models"
        if query:
            url += "?" + query
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {secret_lines[0]}",
                "User-Agent": f"sucoder/{__version__}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            typer.echo(
                f"{provider} model discovery failed with HTTP {exc.code}.",
                err=True,
            )
            raise typer.Exit(code=1) from None
        except urllib.error.URLError as exc:
            typer.echo(
                f"Could not reach {provider} for model discovery: {exc.reason}",
                err=True,
            )
            raise typer.Exit(code=1) from None
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            typer.echo(
                f"Could not parse {provider}'s model catalog: {exc}",
                err=True,
            )
            raise typer.Exit(code=1) from None

        records = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(records, list):
            typer.echo(
                f"Could not parse {provider}'s model catalog: `data` is not a list.",
                err=True,
            )
            raise typer.Exit(code=1)
        needle = pattern.casefold() if pattern else None
        models: Set[str] = set()
        for record in records:
            if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                continue
            model_id = record["id"]
            model_name = record.get("name", "")
            if needle and needle not in model_id.casefold() and (
                not isinstance(model_name, str) or needle not in model_name.casefold()
            ):
                continue
            prefix = f"{provider}/"
            models.add(model_id if model_id.startswith(prefix) else prefix + model_id)
        if models:
            typer.echo("\n".join(sorted(models)))
        else:
            message = (
                f"No {provider} models matched {pattern!r}."
                if pattern
                else f"No {provider} models found."
            )
            typer.echo(message)
        return

    if harness is None:
        rows: List[Tuple[str, str, str]] = []
        if config.agent_launcher is not None and config.agent_launcher.model:
            command = config.agent_launcher.command
            name = Path(command[0]).name if command else "(unknown)"
            rows.append(("global", name, config.agent_launcher.model))
        for mirror_name, settings in sorted(config.mirrors.items()):
            launcher = settings.agent_launcher
            if launcher.model:
                name = Path(launcher.command[0]).name if launcher.command else "(unknown)"
                rows.append((mirror_name, name, launcher.model))
        if not rows:
            typer.echo("No default models configured.")
            typer.echo(
                "Configure a provider credential, or use: "
                "sucoder list models --harness aider|opencode|kimi [PATTERN]"
            )
            return
        context_width = max(len("Context"), *(len(row[0]) for row in rows))
        harness_width = max(len("Harness"), *(len(row[1]) for row in rows))
        header = f"{'Context':<{context_width}}  {'Harness':<{harness_width}}  Model"
        typer.echo(header)
        typer.echo("-" * len(header))
        for context, name, model in rows:
            typer.echo(f"{context:<{context_width}}  {name:<{harness_width}}  {model}")
        return

    normalized = Path(harness).name
    if normalized not in {"aider", "opencode", "kimi"}:
        typer.echo(
            f"Harness {harness!r} does not have a SuCoder model-discovery adapter yet.",
            err=True,
        )
        raise typer.Exit(code=2)

    logger = setup_logger("sucoder.models", config.log_dir, False)
    executor = _build_executor(
        config,
        logger,
        dry_run=False,
        use_sudo_for_agent=_get_use_sudo_for_agent(ctx, config),
        cli_ctx=ctx,
    )
    if normalized == "aider":
        command = [harness, "--list-models", pattern or ""]
    elif normalized == "opencode":
        command = [harness, "models"]
    else:
        command = [harness, "provider", "list", "--json"]
    try:
        result = executor.run_agent(command, check=False, capture_output=True)
    except FileNotFoundError:
        typer.echo(f"Harness executable not found: {harness}", err=True)
        raise typer.Exit(code=1) from None
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        typer.echo(detail or f"{harness} model discovery failed.", err=True)
        raise typer.Exit(code=result.returncode)
    output = result.stdout.rstrip()
    if normalized == "opencode" and pattern:
        needle = pattern.casefold()
        output = "\n".join(
            line for line in output.splitlines() if needle in line.casefold()
        )
    elif normalized == "kimi":
        try:
            data = json.loads(output)
            models = data.get("models", {})
            if not isinstance(models, dict):
                raise ValueError("the models field is not an object")
        except (json.JSONDecodeError, AttributeError, ValueError) as exc:
            typer.echo(f"Could not parse Kimi's model catalog: {exc}", err=True)
            raise typer.Exit(code=1) from None
        aliases = sorted(str(alias) for alias in models)
        if pattern:
            needle = pattern.casefold()
            aliases = [alias for alias in aliases if needle in alias.casefold()]
        output = "\n".join(aliases)
        if not output:
            output = "No Kimi model aliases configured. Run `kimi login` or `kimi provider`."
    typer.echo(output)


@list_app.command("providers")
def list_providers(ctx: typer.Context) -> None:
    """List provider metadata and credential references without resolving secrets."""
    config = _get_config(ctx)
    rows = []
    for name, provider in sorted(config.providers.items()):
        credential = config.credentials.get(provider.credential)
        source = (
            f"pass:{credential.pass_entry}"
            if credential is not None
            else "not configured"
        )
        rows.append((
            name, provider.protocol, provider.base_url,
            provider.credential, source,
        ))

    headers = ("Provider", "Protocol", "Base URL", "Credential", "Source")
    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]
    typer.echo("  ".join(
        f"{header:<{widths[index]}}" for index, header in enumerate(headers)
    ))
    typer.echo("  ".join("-" * width for width in widths))
    for row in rows:
        typer.echo("  ".join(
            f"{value:<{widths[index]}}" for index, value in enumerate(row)
        ))


@app.command("skills-list")
def skills_list(
    ctx: typer.Context,
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
) -> None:
    """List configured skill paths and highlight accessibility issues."""
    config = _get_config(ctx)
    logger = setup_logger("sucoder.skills", config.log_dir, verbose)
    executor = _build_executor(
        config,
        logger,
        dry_run=False,
        use_sudo_for_agent=_get_use_sudo_for_agent(ctx, config),
        cli_ctx=ctx,
    )

    path_usage: Dict[Path, Set[str]] = defaultdict(set)
    for mirror_name, settings in config.mirrors.items():
        for entry in settings.skills:
            path_usage[entry].add(mirror_name)

    default_skills_dir = Path("~/.sucoder/skills").expanduser()
    path_usage.setdefault(default_skills_dir, set()).add("default")

    catalog_path = MirrorManager._default_skills_catalog_path()
    if catalog_path:
        path_usage[catalog_path].add("catalog")
        path_usage.setdefault(catalog_path.parent, set()).add("catalog")

    if not path_usage:
        typer.echo("No skill paths configured.")
        raise typer.Exit(code=1)

    exit_code = 0
    for raw_path in sorted(path_usage.keys(), key=lambda p: str(p)):
        contexts = ", ".join(sorted(path_usage[raw_path]))
        try:
            path = raw_path
            exists = path.exists()
        except OSError as exc:  # pragma: no cover - defensive
            logger.warning("Failed to stat skill path %s: %s", raw_path, exc)
            typer.secho(f"[ERROR] {raw_path} (contexts: {contexts}) – {exc}", fg="red")
            exit_code = 1
            continue

        if exists:
            if path.is_dir():
                readable = path.is_dir() and _agent_can_access_path(path, executor)
                status = "OK" if readable else "UNREADABLE"
                color = "green" if readable else "yellow"
                typer.secho(
                    f"[{status}] directory {path} (contexts: {contexts})",
                    fg=color,
                )
                if readable:
                    entries = _collect_directory_preview(path, executor)
                    if entries:
                        typer.echo(f"  sample: {', '.join(entries)}")
                else:
                    exit_code = 1
            else:
                readable = _agent_can_read_file(path, executor)
                status = "OK" if readable else "UNREADABLE"
                color = "green" if readable else "yellow"
                typer.secho(
                    f"[{status}] file {path} (contexts: {contexts})",
                    fg=color,
                )
                if not readable:
                    exit_code = 1
        else:
            typer.secho(
                f"[MISSING] {path} (contexts: {contexts})",
                fg="red",
            )
            exit_code = 1

    raise typer.Exit(code=exit_code)


@list_app.command("skills")
def list_skills(
    ctx: typer.Context,
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
) -> None:
    """List configured skill paths (nested spelling of ``skills-list``)."""
    skills_list(ctx, verbose=verbose)


def _agent_can_read_file(path: Path, executor: CommandExecutor) -> bool:
    """Return True when the agent user can read the file."""
    if not path.exists() or path.is_dir():
        return False
    result = executor.run_agent(
        ["test", "-r", str(path)],
        check=False,
    )
    return result.returncode == 0


def _agent_can_access_path(path: Path, executor: CommandExecutor) -> bool:
    """Return True when the agent user can read and execute the directory."""
    if not path.exists() or not path.is_dir():
        return False
    result = executor.run_agent(
        ["test", "-r", str(path), "-a", "-x", str(path)],
        check=False,
    )
    return result.returncode == 0


def _collect_directory_preview(path: Path, executor: CommandExecutor, limit: int = 6) -> List[str]:
    """Return a small, sorted sample of entries from a directory."""
    try:
        result = executor.run_agent(
            ["ls", "-1", str(path)],
            check=False,
        )
        if result.returncode != 0:
            typer.secho(f"  failed to list {path}: {result.stderr.strip()}", fg="yellow")
            return []
        entries = sorted(line.strip() for line in result.stdout.splitlines() if line.strip())
    except OSError as exc:  # pragma: no cover - defensive
        typer.secho(f"  failed to list {path}: {exc}", fg="yellow")
        return []
    if len(entries) > limit:
        extras = len(entries) - limit
        trimmed = entries[:limit]
        trimmed.append(f"...(+{extras})")
        return trimmed
    return entries


@app.command("mcp-suggest")
def mcp_suggest(
    ctx: typer.Context,
    mirror: Optional[str] = typer.Argument(
        None, help="Mirror name (auto-detected when omitted).",
        shell_complete=_mirror_completion,
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Increase console logging."),
    apply: bool = typer.Option(False, "--apply", help="Save accepted servers to mirror prefs."),
) -> None:
    """Scan mirror for tech stack indicators and suggest MCP servers."""
    import json as _json

    from .config import McpServerConfig
    from .mcp_discovery import detect_suggestions
    from .workspace_prefs import WorkspacePrefs

    mirror_name = _resolve_mirror_name(ctx, mirror)
    config = _get_config(ctx)
    logger = setup_logger(f"sucoder.{mirror_name}", config.log_dir, verbose)
    manager = _build_manager_for_mirror(config, logger, False, mirror_name, cli_ctx=ctx)
    mirror_ctx = manager.context_for(mirror_name)
    mirror_path = mirror_ctx.mirror_path

    if not mirror_path.exists():
        typer.secho(f"Mirror path does not exist: {mirror_path}", fg="red")
        raise typer.Exit(code=1)

    existing: Dict[str, McpServerConfig] = dict(mirror_ctx.settings.mcp_servers)
    repo_mcp = mirror_path / ".mcp.json"
    if repo_mcp.exists():
        try:
            repo_data = _json.loads(repo_mcp.read_text(encoding="utf-8"))
            for name in repo_data.get("mcpServers", {}):
                existing[name] = McpServerConfig(command="")
        except (_json.JSONDecodeError, OSError):
            pass

    suggestions = detect_suggestions(mirror_path, existing)

    if not suggestions:
        typer.echo("No additional MCP servers suggested for this repo.")
        raise typer.Exit()

    typer.echo(f"Suggested MCP servers for {mirror_name}:\n")
    for s in suggestions:
        env_note = f"  (requires: {', '.join(s.required_env)})" if s.required_env else ""
        if s.required_env and not all(os.environ.get(v) for v in s.required_env):
            status = typer.style("missing env", fg="yellow")
        else:
            status = typer.style("ready", fg="green")
        typer.echo(f"  {s.name}: {s.description}{env_note} [{status}]")

    if apply:
        prefs = WorkspacePrefs.load(mirror_path)
        decisions = {s.name: True for s in suggestions}
        prefs.set_mcp_discovery(decisions)
        prefs.save()
        typer.echo(f"\nSaved {len(suggestions)} server(s) to mirror prefs.")
