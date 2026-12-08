# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Opt-in ZeroMQ CURVE mutual authentication and ZAP 1.0 enforcement.

Peer control channels authenticate mutually with Curve25519 keys derived
deterministically from a 32-byte secret seed (typically mounted from a
Kubernetes Secret). Incoming peers are verified by a fail-closed per-context
ZAP 1.0 authenticator bound to ``inproc://zeromq.zap.01``.
"""

import base64
import binascii
import contextlib
import logging
import os
import string
import struct
import threading
import uuid
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import zmq
from zmq.utils import z85

from ..config import CurveAuthConfig

logger = logging.getLogger(__name__)

ENV_CONTROL_AUTH = "KVCR_CONTROL_AUTH"
ENV_CONTROL_KEY_FILE = "KVCR_CONTROL_KEY_FILE"
ENV_CONTROL_PREVIOUS_KEY_FILE = "KVCR_CONTROL_PREVIOUS_KEY_FILE"
ENV_CONTROL_AUTHORIZED_KEYS = "KVCR_CONTROL_AUTHORIZED_KEYS"

_FALSY_AUTH_VALUES = frozenset({"", "0", "false", "off", "no", "none"})
_TRUTHY_AUTH_VALUES = frozenset({"1", "true", "on", "yes", "curve"})

_CURVE_KEY_BYTES = 32
_Z85_KEY_LENGTH = 40
_HEX_KEY_LENGTH = 64
_HEX_DIGITS = frozenset(string.hexdigits)

_ZAP_ENDPOINT = "inproc://zeromq.zap.01"
_ZAP_VERSION = b"1.0"
_ZAP_MAX_DOMAIN_BYTES = 255
# ":<32-hex-uuid>" appended to zap_domain_prefix so each channel has a unique
# local ZAP domain even when sharing one zmq.Context.
_ZAP_SUFFIX_BYTES = 33
_ZAP_TIMEOUT_SECONDS = 5.0

__all__ = [
    "CurveAuthConfig",
    "CurveKeypair",
    "ENV_CONTROL_AUTH",
    "ENV_CONTROL_AUTHORIZED_KEYS",
    "ENV_CONTROL_KEY_FILE",
    "ENV_CONTROL_PREVIOUS_KEY_FILE",
    "ResolvedCurveAuth",
    "ZapDomainRegistration",
    "configure_client_socket",
    "configure_server_socket",
    "derive_curve_keypair",
    "ensure_curve_supported",
    "load_curve_auth_from_env",
    "load_secret_keys_from_file",
    "parse_authorized_keys",
    "parse_control_auth_flag",
    "parse_previous_key_files",
    "parse_public_key",
    "register_zap_domain",
    "resolve_curve_auth",
]


@dataclass(frozen=True)
class CurveKeypair:
    """Deterministic Curve25519 keypair derived from a 32-byte secret seed."""

    public_z85: bytes
    public_raw: bytes
    secret_z85: bytes = field(repr=False)


@dataclass(frozen=True)
class ResolvedCurveAuth:
    """Validated CURVE credentials and ZAP allow-list ready for ZMQ sockets."""

    active_public_z85: bytes
    active_public_raw: bytes
    active_secret_z85: bytes = field(repr=False)
    allowed_client_public_keys_raw: frozenset[bytes]
    default_server_public_z85: bytes
    peer_public_keys_z85: Mapping[str, bytes]
    zap_domain_prefix: str

    def server_public_key_for(self, endpoint: str) -> bytes:
        return self.peer_public_keys_z85.get(endpoint, self.default_server_public_z85)


def ensure_curve_supported() -> None:
    """Fail closed if the underlying pyzmq/libzmq build lacks CURVE support."""
    if not zmq.has("curve"):
        raise RuntimeError(
            "ZeroMQ CURVE support is unavailable in this pyzmq/libzmq build"
        )


def parse_control_auth_flag(value: str | None) -> bool:
    """Parse ``KVCR_CONTROL_AUTH``; unknown values fail closed."""
    if value is None:
        return False
    if not isinstance(value, str):
        raise ValueError(f"Invalid {ENV_CONTROL_AUTH} value: expected a string or None")
    normalized = value.strip().lower()
    if normalized in _FALSY_AUTH_VALUES:
        return False
    if normalized in _TRUTHY_AUTH_VALUES:
        return True
    raise ValueError(
        f"Invalid {ENV_CONTROL_AUTH} value {value!r}: expected one of "
        "'1', 'true', 'on', 'yes', 'curve', '0', 'false', 'off', 'no', 'none'"
    )


def parse_previous_key_files(value: str | None) -> tuple[str, ...]:
    """Parse ``os.pathsep``-separated previous key file paths."""
    if not value:
        return ()
    return tuple(item.strip() for item in value.split(os.pathsep) if item.strip())


def parse_authorized_keys(value: str | None) -> tuple[str, ...]:
    """Parse comma-separated explicit authorized public keys."""
    if not value:
        return ()
    return tuple(item.strip() for item in value.split(",") if item.strip())


def load_curve_auth_from_env(
    env: Mapping[str, str] | None = None,
) -> CurveAuthConfig:
    """Read CURVE control authentication settings from environment variables."""
    environ = os.environ if env is None else env
    enabled = parse_control_auth_flag(environ.get(ENV_CONTROL_AUTH))
    raw_key_file = environ.get(ENV_CONTROL_KEY_FILE)
    key_file = (
        raw_key_file.strip()
        if raw_key_file is not None and raw_key_file.strip()
        else None
    )
    previous_key_files = parse_previous_key_files(
        environ.get(ENV_CONTROL_PREVIOUS_KEY_FILE)
    )
    authorized_public_keys = parse_authorized_keys(
        environ.get(ENV_CONTROL_AUTHORIZED_KEYS)
    )
    return CurveAuthConfig(
        enabled=enabled,
        key_file=key_file,
        previous_key_files=previous_key_files,
        authorized_public_keys=authorized_public_keys,
    )


def _looks_like_text_comment_or_whitespace(raw: bytes) -> bool:
    """Detect 32-byte UTF-8 comment/blank files so they are parsed as text."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    stripped = text.strip()
    if not stripped:
        return True
    return text.lstrip().startswith("#")


def _decode_secret_key_line(line: str, source: str) -> bytes:
    """Decode one non-comment key line into an exact 32-byte secret seed."""
    if len(line) == _HEX_KEY_LENGTH and all(ch in _HEX_DIGITS for ch in line):
        return bytes.fromhex(line)
    try:
        decoded = base64.b64decode(line.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError, ValueError):
        decoded = b""
    if len(decoded) == _CURVE_KEY_BYTES:
        return decoded
    raise ValueError(
        f"Invalid KVCR CURVE secret key at {source}: expected 64 hex characters "
        "or base64-encoded 32-byte key"
    ) from None


def load_secret_keys_from_file(path: str | os.PathLike[str]) -> tuple[bytes, ...]:
    """Load one or more 32-byte secret seeds from a Kubernetes-style key file.

    Exact 32-byte files (not starting with a ``#`` comment line or blank text)
    are treated as a single raw binary secret seed. All other files are decoded
    as UTF-8 lines (ignoring blank lines and ``#`` comments), with each key
    line encoded as 64 hex characters or standard base64 of 32 bytes.
    """
    file_path = Path(path)
    raw = file_path.read_bytes()
    if not raw:
        raise ValueError(f"KVCR CURVE key file {file_path} contains no key material")
    if len(raw) == _CURVE_KEY_BYTES and not _looks_like_text_comment_or_whitespace(raw):
        return (raw,)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(
            f"KVCR CURVE key file {file_path} is neither a 32-byte raw key "
            "nor valid UTF-8 text"
        ) from None
    keys: list[bytes] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        keys.append(_decode_secret_key_line(stripped, f"{file_path}:{lineno}"))
    if not keys:
        raise ValueError(f"KVCR CURVE key file {file_path} contains no key material")
    return tuple(keys)


def parse_public_key(key: str | bytes, *, source: str = "public key") -> bytes:
    """Parse a Curve25519 public key into 32 raw binary bytes.

    Accepts 32 raw bytes, 40-char Z85 (``bytes`` or ``str``), 64-char hex, or
    base64 of 32 bytes. Never echoes key material in error messages.
    """
    if isinstance(key, bytes):
        if len(key) == _CURVE_KEY_BYTES:
            return key
        try:
            text = key.decode("ascii").strip()
        except UnicodeDecodeError:
            raise ValueError(
                f"Invalid KVCR CURVE {source}: expected 32 raw bytes, "
                "40-char Z85, 64-char hex, or base64-encoded 32-byte key"
            ) from None
    elif isinstance(key, str):
        text = key.strip()
    else:
        raise ValueError(f"Invalid KVCR CURVE {source}: expected str or bytes")

    if len(text) == _Z85_KEY_LENGTH:
        try:
            decoded = z85.decode(text.encode("ascii"))
        except (KeyError, UnicodeEncodeError, ValueError, struct.error):
            raise ValueError(
                f"Invalid KVCR CURVE {source}: malformed Z85 public key"
            ) from None
        if len(decoded) == _CURVE_KEY_BYTES:
            return decoded

    if len(text) == _HEX_KEY_LENGTH and all(ch in _HEX_DIGITS for ch in text):
        return bytes.fromhex(text)

    try:
        decoded = base64.b64decode(text.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError, ValueError):
        decoded = b""
    if len(decoded) == _CURVE_KEY_BYTES:
        return decoded

    raise ValueError(
        f"Invalid KVCR CURVE {source}: expected 32 raw bytes, "
        "40-char Z85, 64-char hex, or base64-encoded 32-byte key"
    ) from None


def derive_curve_keypair(secret_seed: bytes) -> CurveKeypair:
    """Derive a deterministic Curve25519 keypair from a 32-byte secret seed."""
    ensure_curve_supported()
    if not isinstance(secret_seed, bytes) or len(secret_seed) != _CURVE_KEY_BYTES:
        raise ValueError("KVCR CURVE secret seed must be exactly 32 bytes")
    secret_z85 = z85.encode(secret_seed)
    public_z85 = zmq.curve_public(secret_z85)
    public_raw = z85.decode(public_z85)
    return CurveKeypair(
        public_z85=public_z85,
        public_raw=public_raw,
        secret_z85=secret_z85,
    )


def resolve_curve_auth(config: CurveAuthConfig) -> ResolvedCurveAuth | None:
    """Validate and resolve a ``CurveAuthConfig``; fail closed on any error."""
    if not isinstance(config, CurveAuthConfig):
        raise TypeError("KVCR control auth must be a CurveAuthConfig instance")
    if not config.enabled:
        return None
    ensure_curve_supported()
    if not config.key_file or not str(config.key_file).strip():
        raise ValueError("KVCR CURVE authentication enabled without a key file")
    if (
        not isinstance(config.zap_domain, str)
        or not config.zap_domain.strip()
        or "\x00" in config.zap_domain
    ):
        raise ValueError(
            "KVCR CURVE zap_domain must be a non-empty string without NUL bytes"
        )
    zap_domain = config.zap_domain.strip()
    if len(zap_domain.encode("utf-8")) > _ZAP_MAX_DOMAIN_BYTES - _ZAP_SUFFIX_BYTES:
        raise ValueError("KVCR CURVE zap_domain exceeds maximum length")

    primary_seeds = load_secret_keys_from_file(config.key_file)
    active = derive_curve_keypair(primary_seeds[0])
    allowed_raw: set[bytes] = {active.public_raw}
    for previous_seed in primary_seeds[1:]:
        allowed_raw.add(derive_curve_keypair(previous_seed).public_raw)

    for previous_path in config.previous_key_files:
        if not previous_path or not str(previous_path).strip():
            raise ValueError(
                "KVCR CURVE previous_key_files entries must be non-empty paths"
            )
        for previous_seed in load_secret_keys_from_file(previous_path):
            allowed_raw.add(derive_curve_keypair(previous_seed).public_raw)

    for authorized_key in config.authorized_public_keys:
        allowed_raw.add(
            parse_public_key(authorized_key, source="authorized_public_keys")
        )

    if config.server_public_key is not None:
        default_server_z85 = z85.encode(
            parse_public_key(config.server_public_key, source="server_public_key")
        )
    else:
        default_server_z85 = active.public_z85

    peer_keys_z85: dict[str, bytes] = {}
    for endpoint, peer_key in config.peer_public_keys.items():
        if not isinstance(endpoint, str) or not endpoint:
            raise ValueError(
                "KVCR CURVE peer_public_keys endpoints must be non-empty strings"
            )
        peer_keys_z85[endpoint] = z85.encode(
            parse_public_key(peer_key, source=f"peer_public_keys[{endpoint!r}]")
        )

    return ResolvedCurveAuth(
        active_public_z85=active.public_z85,
        active_public_raw=active.public_raw,
        active_secret_z85=active.secret_z85,
        allowed_client_public_keys_raw=frozenset(allowed_raw),
        default_server_public_z85=default_server_z85,
        peer_public_keys_z85=peer_keys_z85,
        zap_domain_prefix=zap_domain,
    )


def configure_server_socket(
    sock: zmq.Socket,
    resolved: ResolvedCurveAuth,
    zap_domain: bytes,
) -> None:
    """Apply CURVE server credentials and ZAP enforcement before ``bind()``."""
    ensure_curve_supported()
    sock.setsockopt(zmq.ZAP_DOMAIN, zap_domain)
    if hasattr(zmq, "ZAP_ENFORCE_DOMAIN"):
        sock.setsockopt(zmq.ZAP_ENFORCE_DOMAIN, 1)
    sock.setsockopt(zmq.CURVE_SERVER, 1)
    sock.setsockopt(zmq.CURVE_SECRETKEY, resolved.active_secret_z85)
    sock.setsockopt(zmq.CURVE_PUBLICKEY, resolved.active_public_z85)


def configure_client_socket(
    sock: zmq.Socket,
    resolved: ResolvedCurveAuth,
    endpoint: str,
) -> None:
    """Apply CURVE client credentials and pinned server key before ``connect()``."""
    ensure_curve_supported()
    sock.setsockopt(zmq.CURVE_SECRETKEY, resolved.active_secret_z85)
    sock.setsockopt(zmq.CURVE_PUBLICKEY, resolved.active_public_z85)
    sock.setsockopt(zmq.CURVE_SERVERKEY, resolved.server_public_key_for(endpoint))


class _ZapAuthenticator:
    """Per-``zmq.Context`` fail-closed ZAP 1.0 authenticator thread."""

    def __init__(self, ctx: zmq.Context) -> None:
        self._ctx_ref: weakref.ref[zmq.Context] = weakref.ref(ctx)
        self._domains_lock = threading.Lock()
        self._domains: dict[bytes, frozenset[bytes]] = {}
        self._pipe_lock = threading.Lock()
        self._stop_read_fd, self._stop_write_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None
        self._stopped = False
        self._thread: threading.Thread | None = None

    def start(self, ctx: zmq.Context) -> None:
        ctx_holder: list[zmq.Context] = [ctx]
        thread = threading.Thread(
            target=self._run,
            args=(ctx_holder,),
            name="kvcr-zmq-zap",
            daemon=True,
        )
        self._thread = thread
        try:
            thread.start()
        except BaseException:
            ctx_holder.clear()
            self._stopped = True
            self._close_stop_pipe(close_read=True)
            raise
        if not self._ready.wait(timeout=_ZAP_TIMEOUT_SECONDS):
            ctx_holder.clear()
            self.stop()
            raise RuntimeError("Timed out starting ZeroMQ ZAP authenticator")
        if self._startup_error is not None:
            error = self._startup_error
            self._startup_error = None
            self.stop()
            raise error

    def is_alive(self) -> bool:
        return (
            not self._stopped and self._thread is not None and self._thread.is_alive()
        )

    def add_domain(self, domain: bytes, allowed_keys: frozenset[bytes]) -> None:
        with self._domains_lock:
            self._domains[domain] = allowed_keys

    def remove_domain(self, domain: bytes) -> int:
        with self._domains_lock:
            self._domains.pop(domain, None)
            return len(self._domains)

    def _signal_stop_pipe(self) -> None:
        with self._pipe_lock:
            if self._stop_write_fd >= 0:
                with contextlib.suppress(OSError):
                    os.write(self._stop_write_fd, b"\x01")

    def _close_stop_pipe(self, *, close_read: bool = True) -> None:
        with self._pipe_lock:
            if self._stop_write_fd >= 0:
                fd = self._stop_write_fd
                self._stop_write_fd = -1
                with contextlib.suppress(OSError):
                    os.close(fd)
            if close_read and self._stop_read_fd >= 0:
                fd = self._stop_read_fd
                self._stop_read_fd = -1
                with contextlib.suppress(OSError):
                    os.close(fd)

    def stop(self) -> None:
        thread = self._thread
        if self._stopped:
            if (
                thread is not None
                and thread is not threading.current_thread()
                and thread.is_alive()
            ):
                thread.join(timeout=_ZAP_TIMEOUT_SECONDS)
            self._close_stop_pipe(close_read=(thread is None or not thread.is_alive()))
            return
        self._stopped = True
        try:
            self._signal_stop_pipe()
            if (
                thread is not None
                and thread is not threading.current_thread()
                and thread.is_alive()
            ):
                thread.join(timeout=_ZAP_TIMEOUT_SECONDS)
                if thread.is_alive():
                    logger.warning(
                        "KVCR ZeroMQ ZAP authenticator thread did not stop in time"
                    )
        finally:
            self._close_stop_pipe(close_read=(thread is None or not thread.is_alive()))

    def _run(self, ctx_holder: list[zmq.Context]) -> None:
        zap_socket: zmq.Socket | None = None
        poller: zmq.Poller | None = None
        bound = False
        setup_ok = False
        try:
            with self._pipe_lock:
                stop_read_fd = self._stop_read_fd
            if stop_read_fd < 0:
                self._startup_error = RuntimeError(
                    "KVCR ZeroMQ ZAP authenticator stop pipe closed before start"
                )
                return
            ctx = ctx_holder.pop()
            try:
                zap_socket = ctx.socket(zmq.ROUTER)
                zap_socket.linger = 0
                zap_socket.sndtimeo = 1000
                zap_socket.bind(_ZAP_ENDPOINT)
                bound = True
            finally:
                # Drop strong ctx reference immediately after binding so
                # _ZAP_AUTHENTICATORS (WeakKeyDictionary) never forms a cycle.
                del ctx
            poller = zmq.Poller()
            poller.register(zap_socket, zmq.POLLIN)
            poller.register(stop_read_fd, zmq.POLLIN)
            setup_ok = True
        except BaseException as error:  # noqa: BLE001 - surfaced to starter
            self._startup_error = error
            return
        finally:
            if not setup_ok:
                self._stopped = True
                if poller is not None and zap_socket is not None:
                    with contextlib.suppress(zmq.ZMQError, KeyError):
                        poller.unregister(zap_socket)
                poller = None
                if zap_socket is not None:
                    if bound:
                        with contextlib.suppress(zmq.ZMQError):
                            zap_socket.unbind(_ZAP_ENDPOINT)
                    with contextlib.suppress(zmq.ZMQError):
                        zap_socket.close()
                    zap_socket = None
                self._close_stop_pipe()
                self._ready.set()

        self._ready.set()
        try:
            while not self._stopped:
                try:
                    events = dict(poller.poll())
                except zmq.ContextTerminated:
                    break
                except zmq.ZMQError as error:
                    if error.errno == zmq.ETERM:
                        break
                    logger.warning("KVCR ZAP poll error: %s", error)
                    continue
                if stop_read_fd in events:
                    break
                if zap_socket in events:
                    try:
                        frames = zap_socket.recv_multipart(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        continue
                    except zmq.ContextTerminated:
                        break
                    except zmq.ZMQError as error:
                        if error.errno == zmq.ETERM:
                            break
                        logger.warning("KVCR ZAP recv error: %s", error)
                        continue
                    split = self._split_router_frames(frames)
                    if split is None:
                        logger.warning(
                            "Dropping malformed KVCR ZAP request without delimiter"
                        )
                        continue
                    routing_prefix, zap_frames = split
                    reply = routing_prefix + self._evaluate_request(zap_frames)
                    try:
                        zap_socket.send_multipart(reply, flags=zmq.NOBLOCK)
                    except zmq.Again:
                        logger.warning("KVCR ZAP reply queue full; dropping reply")
                    except zmq.ContextTerminated:
                        break
                    except zmq.ZMQError as error:
                        if error.errno == zmq.ETERM:
                            break
                        logger.warning("KVCR ZAP send error: %s", error)
        finally:
            if poller is not None and zap_socket is not None:
                with contextlib.suppress(zmq.ZMQError, KeyError):
                    poller.unregister(zap_socket)
            poller = None
            if zap_socket is not None:
                if bound:
                    with contextlib.suppress(zmq.ZMQError):
                        zap_socket.unbind(_ZAP_ENDPOINT)
                with contextlib.suppress(zmq.ZMQError):
                    zap_socket.close()
                zap_socket = None
            _discard_zap_authenticator(self._ctx_ref, self, mark_stopped=True)
            self._close_stop_pipe()

    @staticmethod
    def _split_router_frames(
        frames: list[bytes],
    ) -> tuple[list[bytes], list[bytes]] | None:
        """Split ROUTER routing envelope (identities + delimiter) from ZAP body."""
        try:
            delim_idx = frames.index(b"")
        except ValueError:
            return None
        if delim_idx == 0:
            return None
        return frames[: delim_idx + 1], frames[delim_idx + 1 :]

    def _evaluate_request(self, frames: list[bytes]) -> list[bytes]:
        """Evaluate one RFC 27 ZAP 1.0 request; fail closed on anything unexpected."""
        request_id = frames[1] if len(frames) >= 2 else b""
        if len(frames) < 6:
            return [_ZAP_VERSION, request_id, b"400", b"Unauthorized", b"", b""]
        version, request_id, domain, _address, _identity, mechanism = frames[:6]
        credentials = frames[6:]
        if version != _ZAP_VERSION or mechanism != b"CURVE" or len(credentials) != 1:
            return [_ZAP_VERSION, request_id, b"400", b"Unauthorized", b"", b""]
        client_key = credentials[0]
        if len(client_key) != _CURVE_KEY_BYTES:
            return [_ZAP_VERSION, request_id, b"400", b"Unauthorized", b"", b""]
        with self._domains_lock:
            allowed_keys = self._domains.get(domain)
        if allowed_keys is not None and client_key in allowed_keys:
            user_id = client_key.hex()[:16].encode("ascii")
            return [_ZAP_VERSION, request_id, b"200", b"OK", user_id, b""]
        return [_ZAP_VERSION, request_id, b"400", b"Unauthorized", b"", b""]


_ZAP_LOCK = threading.Lock()
_ZAP_TABLE_LOCK = threading.Lock()
_ZAP_AUTHENTICATORS: weakref.WeakKeyDictionary[zmq.Context, _ZapAuthenticator] = (
    weakref.WeakKeyDictionary()
)


def _discard_zap_authenticator(
    ctx_ref: weakref.ref[zmq.Context],
    authenticator: _ZapAuthenticator,
    *,
    mark_stopped: bool = False,
) -> None:
    ctx = ctx_ref()
    try:
        with _ZAP_TABLE_LOCK:
            if mark_stopped:
                authenticator._stopped = True
            if ctx is not None and _ZAP_AUTHENTICATORS.get(ctx) is authenticator:
                del _ZAP_AUTHENTICATORS[ctx]
    finally:
        del ctx


class ZapDomainRegistration:
    """Channel-scoped ZAP domain registration with idempotent teardown."""

    def __init__(
        self,
        ctx: zmq.Context,
        authenticator: _ZapAuthenticator,
        domain: bytes,
    ) -> None:
        self._ctx_ref: weakref.ref[zmq.Context] = weakref.ref(ctx)
        self._authenticator = authenticator
        self.domain = domain
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _unregister_zap_domain(self._ctx_ref, self._authenticator, self.domain)


def register_zap_domain(
    ctx: zmq.Context,
    domain_prefix: str,
    allowed_client_public_keys_raw: frozenset[bytes],
) -> ZapDomainRegistration:
    """Register a unique ZAP domain on ``ctx``, starting ZAP if needed."""
    domain = f"{domain_prefix}:{uuid.uuid4().hex}".encode("utf-8")
    with _ZAP_LOCK:
        with _ZAP_TABLE_LOCK:
            authenticator = _ZAP_AUTHENTICATORS.get(ctx)
        if authenticator is None or not authenticator.is_alive():
            if authenticator is not None:
                with _ZAP_TABLE_LOCK:
                    if _ZAP_AUTHENTICATORS.get(ctx) is authenticator:
                        del _ZAP_AUTHENTICATORS[ctx]
                authenticator.stop()
            authenticator = _ZapAuthenticator(ctx)
            authenticator.start(ctx)
            with _ZAP_TABLE_LOCK:
                if not authenticator._stopped:
                    _ZAP_AUTHENTICATORS[ctx] = authenticator
        authenticator.add_domain(domain, allowed_client_public_keys_raw)
    return ZapDomainRegistration(ctx, authenticator, domain)


def _unregister_zap_domain(
    ctx_ref: weakref.ref[zmq.Context],
    authenticator: _ZapAuthenticator,
    domain: bytes,
) -> None:
    with _ZAP_LOCK:
        remaining = authenticator.remove_domain(domain)
        if remaining == 0:
            _discard_zap_authenticator(ctx_ref, authenticator)
            authenticator.stop()
