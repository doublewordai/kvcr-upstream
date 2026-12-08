# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unit tests for opt-in ZeroMQ CURVE mutual auth on peer control channels."""

import base64
import gc
import os
import socket
import threading
import time
import weakref
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest
import zmq
from _kvcr_test_utils import free_port, listening_socket
from zmq.utils import z85

from kvcr import CurveAuthConfig, KVCRBindings, ZmqPeerControlChannel
from kvcr.config import KVCRBackendConfigs, KVCRConfig, LocalDramOptions
from kvcr.runtime.core import _KVCRCore
from kvcr.runtime.curve_auth import (
    _ZAP_AUTHENTICATORS,
    _ZAP_ENDPOINT,
    _ZapAuthenticator,
    derive_curve_keypair,
    load_curve_auth_from_env,
    load_secret_keys_from_file,
    parse_public_key,
    register_zap_domain,
    resolve_curve_auth,
)
from kvcr.service.server import _KVCRService, _parse_args

pytestmark = pytest.mark.skipif(
    not zmq.has("curve"),
    reason="pyzmq/libzmq build does not support CURVE",
)

_SEED_A = bytes(range(1, 33))
_SEED_B = bytes(range(33, 65))
_SEED_C = bytes(range(65, 97))
# Non-UTF-8 raw binary seed to verify binary 32-byte key files bypass text decoding.
_SEED_BINARY = bytes([0xFF, 0xFE, 0x80, 0x23, 0x0A] + list(range(27)))


@pytest.fixture
def isolated_zmq_context(monkeypatch: pytest.MonkeyPatch) -> Iterator[zmq.Context]:
    """Give each test its own zmq.Context and assert term() completes promptly."""
    ctx = zmq.Context()
    monkeypatch.setattr(zmq.Context, "instance", classmethod(lambda cls: ctx))
    yield ctx
    started = time.monotonic()
    ctx.term()
    assert time.monotonic() - started < 2.0


def _write_key_file(
    tmp_path: Path,
    name: str,
    seeds: list[bytes],
    *,
    fmt: str = "hex",
    with_comments: bool = False,
) -> Path:
    path = tmp_path / name
    if fmt == "raw":
        assert len(seeds) == 1
        path.write_bytes(seeds[0])
        return path
    lines: list[str] = []
    if with_comments:
        lines.append("# KVCR cluster CURVE secret seed")
        lines.append("")
    for index, seed in enumerate(seeds):
        if with_comments and index > 0:
            lines.append(f"  # previous key {index}")
        if fmt == "hex":
            lines.append(seed.hex())
        elif fmt == "base64":
            lines.append(base64.b64encode(seed).decode("ascii"))
        else:
            raise AssertionError(f"unsupported fmt: {fmt}")
    if with_comments:
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _recv_until(
    channel: ZmqPeerControlChannel,
    expected_count: int,
    *,
    timeout: float = 2.0,
) -> list[bytes]:
    deadline = time.monotonic() + timeout
    messages: list[bytes] = []
    while len(messages) < expected_count and time.monotonic() < deadline:
        messages.extend(message for message, _ in channel.recv())
        if len(messages) < expected_count:
            time.sleep(0.005)
    return messages


def _send_and_expect(
    sender: ZmqPeerControlChannel,
    receiver: ZmqPeerControlChannel,
    payload: bytes,
    *,
    timeout: float = 2.0,
) -> None:
    assert receiver.endpoint is not None
    deadline = time.monotonic() + timeout
    assert sender.send(receiver.endpoint, payload)
    received: list[bytes] = []
    while not received and time.monotonic() < deadline:
        received.extend(message for message, _ in receiver.recv())
        if not received:
            time.sleep(0.005)
    assert received == [payload]


def _send_and_expect_rejected(
    sender: ZmqPeerControlChannel,
    receiver: ZmqPeerControlChannel,
    payload: bytes,
    *,
    wait_seconds: float = 0.25,
) -> None:
    assert receiver.endpoint is not None
    sender.send(receiver.endpoint, payload)
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        assert receiver.recv() == []
        time.sleep(0.01)


def _service_args(tmp_path: Path) -> list[str]:
    return [
        "--socket-path",
        str(tmp_path / "kvcr.sock"),
        "--pool-dir",
        str(tmp_path),
        "--guard-count",
        "1",
        "--pool-sizes-gb",
        "1",
        "--compatibility-digest",
        "digest-1",
    ]


@pytest.mark.parametrize(
    ("fmt", "seed", "with_comments"),
    [
        ("raw", _SEED_BINARY, False),
        ("raw", _SEED_A, False),
        ("hex", _SEED_A, True),
        ("base64", _SEED_A, True),
    ],
)
def test_authenticated_peer_exchange_key_formats(
    tmp_path: Path,
    isolated_zmq_context: zmq.Context,
    fmt: str,
    seed: bytes,
    with_comments: bool,
) -> None:
    del isolated_zmq_context
    key_file = _write_key_file(
        tmp_path, f"key-{fmt}.dat", [seed], fmt=fmt, with_comments=with_comments
    )
    auth = CurveAuthConfig(enabled=True, key_file=str(key_file))
    with (
        closing(
            ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1", auth=auth)
        ) as peer_a,
        closing(
            ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1", auth=auth)
        ) as peer_b,
    ):
        peer_a.initialize()
        peer_b.initialize()
        _send_and_expect(peer_a, peer_b, b"ping-a-to-b")
        _send_and_expect(peer_b, peer_a, b"pong-b-to-a")


def test_authenticated_exchange_via_env_vars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_zmq_context: zmq.Context,
) -> None:
    del isolated_zmq_context
    key_file = _write_key_file(tmp_path, "env.key", [_SEED_A], fmt="hex")
    monkeypatch.setenv("KVCR_CONTROL_AUTH", "curve")
    monkeypatch.setenv("KVCR_CONTROL_KEY_FILE", str(key_file))

    with (
        closing(ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1")) as peer_a,
        closing(ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1")) as peer_b,
    ):
        peer_a.initialize()
        peer_b.initialize()
        _send_and_expect(peer_a, peer_b, b"env-authenticated")


def test_plaintext_client_is_rejected_by_curve_server(
    tmp_path: Path,
    isolated_zmq_context: zmq.Context,
) -> None:
    key_file = _write_key_file(tmp_path, "server.key", [_SEED_A], fmt="hex")
    auth = CurveAuthConfig(enabled=True, key_file=str(key_file))
    with closing(
        ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1", auth=auth)
    ) as server:
        server.initialize()
        assert server.endpoint is not None

        plain_push = isolated_zmq_context.socket(zmq.PUSH)
        plain_push.linger = 0
        with closing(plain_push):
            plain_push.connect(server.endpoint)
            for idx in range(5):
                plain_push.send(f"plaintext-{idx}".encode())
            deadline = time.monotonic() + 0.3
            while time.monotonic() < deadline:
                assert server.recv() == []
                time.sleep(0.01)


def test_wrong_key_curve_client_is_rejected_by_zap(
    tmp_path: Path,
    isolated_zmq_context: zmq.Context,
) -> None:
    del isolated_zmq_context
    server_key = _write_key_file(tmp_path, "server.key", [_SEED_A], fmt="hex")
    wrong_key = _write_key_file(tmp_path, "wrong.key", [_SEED_B], fmt="hex")
    server_pub = derive_curve_keypair(_SEED_A).public_z85

    server_auth = CurveAuthConfig(enabled=True, key_file=str(server_key))
    # Even when the rogue client knows the server's exact public key, ZAP must
    # reject its unauthorized client public key.
    rogue_auth = CurveAuthConfig(
        enabled=True,
        key_file=str(wrong_key),
        server_public_key=server_pub,
    )
    with (
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", free_port(), "127.0.0.1", auth=server_auth
            )
        ) as server,
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", free_port(), "127.0.0.1", auth=rogue_auth
            )
        ) as rogue,
    ):
        server.initialize()
        rogue.initialize()
        _send_and_expect_rejected(rogue, server, b"unauthorized-client")


def test_wrong_server_key_is_rejected_by_client_mutual_auth(
    tmp_path: Path,
    isolated_zmq_context: zmq.Context,
) -> None:
    del isolated_zmq_context
    key_a = _write_key_file(tmp_path, "a.key", [_SEED_A], fmt="hex")
    key_b = _write_key_file(tmp_path, "b.key", [_SEED_B], fmt="hex")
    pub_a = derive_curve_keypair(_SEED_A).public_z85

    # Server runs key B (authorizing client A), while client A expects server key A.
    server_auth = CurveAuthConfig(
        enabled=True,
        key_file=str(key_b),
        authorized_public_keys=(pub_a,),
    )
    client_auth = CurveAuthConfig(
        enabled=True,
        key_file=str(key_a),
        server_public_key=pub_a,
    )
    with (
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", free_port(), "127.0.0.1", auth=server_auth
            )
        ) as server,
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", free_port(), "127.0.0.1", auth=client_auth
            )
        ) as client,
    ):
        server.initialize()
        client.initialize()
        _send_and_expect_rejected(client, server, b"impersonated-server")


@pytest.mark.parametrize("rotation_mode", ["multiline", "previous_key_files"])
def test_key_rotation_allow_list_and_revocation(
    tmp_path: Path,
    isolated_zmq_context: zmq.Context,
    rotation_mode: str,
) -> None:
    del isolated_zmq_context
    old_key_file = _write_key_file(tmp_path, "old.key", [_SEED_A], fmt="hex")
    new_key_file = _write_key_file(tmp_path, "new.key", [_SEED_B], fmt="base64")
    rogue_key_file = _write_key_file(tmp_path, "rogue.key", [_SEED_C], fmt="hex")
    new_pub_z85 = derive_curve_keypair(_SEED_B).public_z85

    if rotation_mode == "multiline":
        rotated_file = _write_key_file(
            tmp_path,
            "rotated.key",
            [_SEED_B, _SEED_A],
            fmt="hex",
            with_comments=True,
        )
        rotated_server_auth = CurveAuthConfig(enabled=True, key_file=str(rotated_file))
    else:
        rotated_server_auth = CurveAuthConfig(
            enabled=True,
            key_file=str(new_key_file),
            previous_key_files=(str(old_key_file),),
        )

    server_port = free_port()
    server_endpoint = f"tcp://127.0.0.1:{server_port}"

    new_client_auth = CurveAuthConfig(enabled=True, key_file=str(new_key_file))
    # Exercise per-endpoint peer_public_keys override for the old-key client.
    old_client_auth = CurveAuthConfig(
        enabled=True,
        key_file=str(old_key_file),
        peer_public_keys={server_endpoint: new_pub_z85.decode("ascii")},
    )
    rogue_client_auth = CurveAuthConfig(
        enabled=True,
        key_file=str(rogue_key_file),
        server_public_key=new_pub_z85,
    )

    with (
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", server_port, "127.0.0.1", auth=rotated_server_auth
            )
        ) as server,
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", free_port(), "127.0.0.1", auth=new_client_auth
            )
        ) as new_client,
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", free_port(), "127.0.0.1", auth=old_client_auth
            )
        ) as old_client,
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", free_port(), "127.0.0.1", auth=rogue_client_auth
            )
        ) as rogue_client,
    ):
        server.initialize()
        new_client.initialize()
        old_client.initialize()
        rogue_client.initialize()

        _send_and_expect(new_client, server, b"from-new-key")
        _send_and_expect(old_client, server, b"from-old-key")
        _send_and_expect_rejected(rogue_client, server, b"from-rogue-key")

    # Complete rotation: drop old key from server allow-list.
    final_server_auth = CurveAuthConfig(enabled=True, key_file=str(new_key_file))
    with (
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", server_port, "127.0.0.1", auth=final_server_auth
            )
        ) as server,
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", free_port(), "127.0.0.1", auth=new_client_auth
            )
        ) as new_client,
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", free_port(), "127.0.0.1", auth=old_client_auth
            )
        ) as old_client,
    ):
        server.initialize()
        new_client.initialize()
        old_client.initialize()

        _send_and_expect(new_client, server, b"after-rotation-new-ok")
        _send_and_expect_rejected(old_client, server, b"after-rotation-old-rejected")


def test_explicit_authorized_public_keys_all_formats(
    tmp_path: Path,
    isolated_zmq_context: zmq.Context,
) -> None:
    del isolated_zmq_context
    pair_b = derive_curve_keypair(_SEED_B)
    # Verify parse_public_key handles raw 32B, Z85 bytes/str, hex, and base64.
    for variant in (
        pair_b.public_raw,
        pair_b.public_z85,
        pair_b.public_z85.decode("ascii"),
        pair_b.public_raw.hex(),
        base64.b64encode(pair_b.public_raw).decode("ascii"),
    ):
        assert parse_public_key(variant) == pair_b.public_raw

    key_a = _write_key_file(tmp_path, "a.key", [_SEED_A], fmt="hex")
    key_b = _write_key_file(tmp_path, "b.key", [_SEED_B], fmt="hex")
    pub_a = derive_curve_keypair(_SEED_A).public_raw

    server_auth = CurveAuthConfig(
        enabled=True,
        key_file=str(key_a),
        authorized_public_keys=(pair_b.public_raw.hex(),),
    )
    client_auth = CurveAuthConfig(
        enabled=True,
        key_file=str(key_b),
        server_public_key=base64.b64encode(pub_a).decode("ascii"),
    )
    with (
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", free_port(), "127.0.0.1", auth=server_auth
            )
        ) as server,
        closing(
            ZmqPeerControlChannel(
                "127.0.0.1", free_port(), "127.0.0.1", auth=client_auth
            )
        ) as client,
    ):
        server.initialize()
        client.initialize()
        _send_and_expect(client, server, b"explicit-allowlist")


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (None, False),
        ("", False),
        ("  ", False),
        ("0", False),
        ("false", False),
        ("FALSE", False),
        ("off", False),
        ("No", False),
        ("none", False),
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("on", True),
        ("yes", True),
        ("curve", True),
        ("  CURVE  ", True),
    ],
)
def test_env_flag_parsing_valid_values(
    raw_value: str | None,
    expected: bool,
) -> None:
    env = {} if raw_value is None else {"KVCR_CONTROL_AUTH": raw_value}
    config = CurveAuthConfig.from_env(env)
    assert config.enabled is expected


@pytest.mark.parametrize("bad_value", ["maybe", "2", "tls", "plaintext", "disabled"])
def test_env_flag_parsing_fails_closed(
    bad_value: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="KVCR_CONTROL_AUTH"):
        CurveAuthConfig.from_env({"KVCR_CONTROL_AUTH": bad_value})

    monkeypatch.setenv("KVCR_CONTROL_AUTH", bad_value)
    with pytest.raises(ValueError, match="KVCR_CONTROL_AUTH"):
        ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1")


def test_env_parsing_previous_and_authorized_keys(tmp_path: Path) -> None:
    prev1 = str(tmp_path / "prev1.key")
    prev2 = str(tmp_path / "prev2.key")
    pub_a = derive_curve_keypair(_SEED_A).public_z85.decode("ascii")
    pub_b = derive_curve_keypair(_SEED_B).public_raw.hex()

    config = load_curve_auth_from_env(
        {
            "KVCR_CONTROL_AUTH": "1",
            "KVCR_CONTROL_KEY_FILE": f" {tmp_path / 'active.key'} ",
            "KVCR_CONTROL_PREVIOUS_KEY_FILE": f"{prev1}{os.pathsep} {prev2} ",
            "KVCR_CONTROL_AUTHORIZED_KEYS": f" {pub_a} , {pub_b} ",
        }
    )
    assert config.enabled is True
    assert config.key_file == str(tmp_path / "active.key")
    assert config.previous_key_files == (prev1, prev2)
    assert config.authorized_public_keys == (pub_a, pub_b)


def test_fail_closed_startup_validation_and_secret_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Enabled without key_file.
    with pytest.raises(ValueError, match="without a key file"):
        ZmqPeerControlChannel(
            "127.0.0.1",
            free_port(),
            "127.0.0.1",
            auth=CurveAuthConfig(enabled=True),
        )

    # 2. Missing key file.
    missing = tmp_path / "does-not-exist.key"
    with pytest.raises(FileNotFoundError):
        ZmqPeerControlChannel(
            "127.0.0.1",
            free_port(),
            "127.0.0.1",
            auth=CurveAuthConfig(enabled=True, key_file=str(missing)),
        )

    # 3. Malformed key files (never echo secret material in errors).
    secret_marker = "SUPERSECRETVALUE_NOT_A_VALID_HEX_OR_BASE64_KEY_1234567890"
    malformed_cases = {
        "empty": b"",
        "comments_only": b"# just a comment\n\n# another\n",
        "exact_32_byte_comment": b"# 32-byte comment line.........\n",
        "exact_32_spaces": b" " * 32,
        "bad_hex_64": b"g" * 64 + b"\n",
        "wrong_length_hex": b"ab" * 16 + b"\n",
        "wrong_length_b64": base64.b64encode(b"short") + b"\n",
        "invalid_utf8_33_bytes": b"\xff" * 33,
        "secret_line": (secret_marker + "\n").encode("utf-8"),
    }
    for name, content in malformed_cases.items():
        path = tmp_path / f"bad-{name}.key"
        path.write_bytes(content)
        with pytest.raises(ValueError) as exc_info:
            load_secret_keys_from_file(path)
        assert secret_marker not in str(exc_info.value)

    # 4. Bad public keys (malformed Z85, overflow Z85, bad length) fail closed.
    for bad_pub in (
        b"short",
        " " * 40,
        "#" * 40,
        "z" * 64,
        base64.b64encode(b"too-short").decode("ascii"),
    ):
        with pytest.raises(ValueError):
            parse_public_key(bad_pub)

    # 5. ResolvedCurveAuth repr never includes secret key bytes.
    good_file = _write_key_file(tmp_path, "good.key", [_SEED_A], fmt="hex")
    resolved = resolve_curve_auth(
        CurveAuthConfig(enabled=True, key_file=str(good_file))
    )
    assert resolved is not None
    secret_z85 = z85.encode(_SEED_A).decode("ascii")
    assert secret_z85 not in repr(resolved)

    # 6. Simulated libzmq without CURVE support fails closed.
    monkeypatch.setattr(zmq, "has", lambda capability: False)
    with pytest.raises(RuntimeError, match="CURVE support is unavailable"):
        ZmqPeerControlChannel(
            "127.0.0.1",
            free_port(),
            "127.0.0.1",
            auth=CurveAuthConfig(enabled=True, key_file=str(good_file)),
        )


def test_zap_protocol_rejects_non_curve_and_malformed_requests(
    tmp_path: Path,
    isolated_zmq_context: zmq.Context,
) -> None:
    key_file = _write_key_file(tmp_path, "zap.key", [_SEED_A], fmt="hex")
    auth = CurveAuthConfig(enabled=True, key_file=str(key_file))
    pair_a = derive_curve_keypair(_SEED_A)
    pair_b = derive_curve_keypair(_SEED_B)

    with closing(
        ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1", auth=auth)
    ) as server:
        server.initialize()
        assert server._zap_registration is not None
        domain = server._zap_registration.domain

        req = isolated_zmq_context.socket(zmq.REQ)
        req.linger = 0
        req.setsockopt(zmq.RCVTIMEO, 2000)
        with closing(req):
            req.connect(_ZAP_ENDPOINT)

            # Valid CURVE request -> 200 OK.
            req.send_multipart(
                [b"1.0", b"1", domain, b"127.0.0.1", b"", b"CURVE", pair_a.public_raw]
            )
            reply = req.recv_multipart()
            assert reply[:4] == [b"1.0", b"1", b"200", b"OK"]

            # NULL, wrong key, unknown domain, wrong version, truncated -> 400.
            rejected_requests = [
                [b"1.0", b"2", domain, b"127.0.0.1", b"", b"NULL"],
                [b"1.0", b"3", domain, b"127.0.0.1", b"", b"CURVE", pair_b.public_raw],
                [
                    b"1.0",
                    b"4",
                    b"unknown:dom",
                    b"127.0.0.1",
                    b"",
                    b"CURVE",
                    pair_a.public_raw,
                ],
                [b"2.0", b"5", domain, b"127.0.0.1", b"", b"CURVE", pair_a.public_raw],
                [b"1.0", b"6", domain, b"127.0.0.1", b"", b"CURVE", b"short-key"],
                [b"1.0", b"7"],
            ]
            for frames in rejected_requests:
                req.send_multipart(frames)
                reply = req.recv_multipart()
                assert reply[0] == b"1.0"
                assert reply[1] == frames[1]
                assert reply[2] == b"400"


def test_from_shared_listener_guard_takeover_with_curve_auth(
    tmp_path: Path,
    isolated_zmq_context: zmq.Context,
) -> None:
    key_file = _write_key_file(tmp_path, "shared.key", [_SEED_A], fmt="hex")
    wrong_key = _write_key_file(tmp_path, "wrong.key", [_SEED_B], fmt="hex")
    auth = CurveAuthConfig(enabled=True, key_file=str(key_file))
    rogue_auth = CurveAuthConfig(
        enabled=True,
        key_file=str(wrong_key),
        server_public_key=derive_curve_keypair(_SEED_A).public_z85,
    )

    with listening_socket() as owner:
        port = int(owner.getsockname()[1])
        endpoint = f"tcp://127.0.0.1:{port}"
        guarded = ZmqPeerControlChannel.from_shared_listener(
            socket.socket(fileno=os.dup(owner.fileno())),
            auth=auth,
        )
        with (
            closing(
                ZmqPeerControlChannel("127.0.0.1", port, "127.0.0.1", auth=auth)
            ) as primary,
            closing(guarded) as guard,
            closing(
                ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1", auth=auth)
            ) as peer,
            closing(
                ZmqPeerControlChannel(
                    "127.0.0.1", free_port(), "127.0.0.1", auth=rogue_auth
                )
            ) as rogue,
        ):
            primary.adopt_listener(os.dup(owner.fileno()))
            owner.close()

            primary.initialize()
            peer.initialize()
            rogue.initialize()

            assert peer.send(endpoint, b"to-primary")
            assert _recv_until(primary, 1) == [b"to-primary"]
            primary.close()

            # Guard takes over the same pre-bound listener with CURVE auth.
            guard.initialize()
            deadline = time.monotonic() + 2.0
            received: list[bytes] = []
            while not received and time.monotonic() < deadline:
                peer.send(endpoint, b"to-guard")
                time.sleep(0.01)
                received.extend(message for message, _ in guard.recv())
            assert b"to-guard" in received

            # Rogue CURVE and plaintext clients are still rejected by Guard.
            rogue.send(endpoint, b"rogue-to-guard")
            plain = isolated_zmq_context.socket(zmq.PUSH)
            plain.linger = 0
            with closing(plain):
                plain.connect(endpoint)
                plain.send(b"plain-to-guard")
                reject_deadline = time.monotonic() + 0.25
                while time.monotonic() < reject_deadline:
                    assert guard.recv() == []
                    time.sleep(0.01)


def test_service_cli_control_auth_parsing_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KVCR_CONTROL_AUTH", raising=False)
    monkeypatch.delenv("KVCR_CONTROL_KEY_FILE", raising=False)
    monkeypatch.delenv("KVCR_CONTROL_PREVIOUS_KEY_FILE", raising=False)
    monkeypatch.delenv("KVCR_CONTROL_AUTHORIZED_KEYS", raising=False)

    # Default: disabled.
    parsed = _parse_args(_service_args(tmp_path))
    assert parsed.control_auth == CurveAuthConfig(enabled=False)

    # Explicit CLI enable with repeatable previous key files.
    key_active = _write_key_file(tmp_path, "active.key", [_SEED_A], fmt="hex")
    key_prev1 = _write_key_file(tmp_path, "prev1.key", [_SEED_B], fmt="hex")
    key_prev2 = _write_key_file(tmp_path, "prev2.key", [_SEED_C], fmt="base64")
    parsed = _parse_args(
        _service_args(tmp_path)
        + [
            "--control-auth",
            "curve",
            "--control-key-file",
            str(key_active),
            "--control-previous-key-file",
            str(key_prev1),
            "--control-previous-key-file",
            str(key_prev2),
        ]
    )
    assert parsed.control_auth == CurveAuthConfig(
        enabled=True,
        key_file=str(key_active),
        previous_key_files=(str(key_prev1), str(key_prev2)),
    )

    # Env fallback works, and CLI --control-auth off overrides env.
    monkeypatch.setenv("KVCR_CONTROL_AUTH", "1")
    monkeypatch.setenv("KVCR_CONTROL_KEY_FILE", str(key_active))
    monkeypatch.setenv(
        "KVCR_CONTROL_PREVIOUS_KEY_FILE",
        f"{key_prev1}{os.pathsep}{key_prev2}",
    )
    parsed_env = _parse_args(_service_args(tmp_path))
    assert parsed_env.control_auth.enabled is True
    assert parsed_env.control_auth.key_file == str(key_active)
    assert parsed_env.control_auth.previous_key_files == (
        str(key_prev1),
        str(key_prev2),
    )

    parsed_override = _parse_args(_service_args(tmp_path) + ["--control-auth", "off"])
    assert parsed_override.control_auth.enabled is False

    # Fail-closed CLI validation cases.
    bad_file = tmp_path / "bad.key"
    bad_file.write_text("not-valid-key\n", encoding="utf-8")
    for extra_args in (
        ["--control-auth", "maybe"],
        ["--control-auth", "curve", "--control-key-file", ""],
        [
            "--control-auth",
            "curve",
            "--control-key-file",
            str(tmp_path / "missing.key"),
        ],
        ["--control-auth", "curve", "--control-key-file", str(bad_file)],
        [
            "--control-auth",
            "curve",
            "--control-key-file",
            str(key_active),
            "--control-previous-key-file",
            "",
        ],
    ):
        with pytest.raises(SystemExit) as exc_info:
            _parse_args(_service_args(tmp_path) + extra_args)
        assert exc_info.value.code == 2

    # Simulated missing libzmq CURVE support also fails CLI validation closed.
    with (
        patch.object(zmq, "has", return_value=False),
        pytest.raises(SystemExit) as exc_info,
    ):
        _parse_args(
            _service_args(tmp_path)
            + ["--control-auth", "curve", "--control-key-file", str(key_active)]
        )
    assert exc_info.value.code == 2

    # KVCRService.__init__ also fails closed eagerly before creating pools or sockets.
    pool_dir = tmp_path / "pools"
    pool_dir.mkdir()
    socket_path = tmp_path / "svc.sock"
    page_size = os.sysconf("SC_PAGE_SIZE")

    with pytest.raises(ValueError, match="without a key file"):
        _KVCRService(
            socket_path,
            pool_dir,
            guard_count=1,
            pool_sizes_bytes=(page_size,),
            compatibility_digest="digest",
            journal_bytes=2 * page_size,
            control_auth=CurveAuthConfig(enabled=True),
        )
    assert not socket_path.exists()
    assert list(pool_dir.iterdir()) == []

    monkeypatch.setenv("KVCR_CONTROL_AUTH", "maybe")
    with pytest.raises(ValueError, match="KVCR_CONTROL_AUTH"):
        _KVCRService(
            socket_path,
            pool_dir,
            guard_count=1,
            pool_sizes_bytes=(page_size,),
            compatibility_digest="digest",
            journal_bytes=2 * page_size,
        )
    assert not socket_path.exists()
    assert list(pool_dir.iterdir()) == []
    monkeypatch.delenv("KVCR_CONTROL_AUTH", raising=False)

    valid_auth = CurveAuthConfig(enabled=True, key_file=str(key_active))
    with (
        patch.object(zmq, "has", return_value=False),
        pytest.raises(RuntimeError, match="CURVE support is unavailable"),
    ):
        _KVCRService(
            socket_path,
            pool_dir,
            guard_count=1,
            pool_sizes_bytes=(page_size,),
            compatibility_digest="digest",
            journal_bytes=2 * page_size,
            control_auth=valid_auth,
        )
    assert not socket_path.exists()
    assert list(pool_dir.iterdir()) == []

    # KVCRService passes control_auth down to Guards cleanly.
    service = _KVCRService(
        socket_path,
        pool_dir,
        guard_count=1,
        pool_sizes_bytes=(page_size,),
        compatibility_digest="digest",
        journal_bytes=2 * page_size,
        control_auth=valid_auth,
    )
    try:
        guard = service._registry._guards[0]
        assert guard._control_auth == valid_auth
        with pytest.raises(ValueError, match="without a key file"):
            service._registry.configure_control_auth(CurveAuthConfig(enabled=True))
        assert guard._control_auth == valid_auth
    finally:
        service.close()

    # KVCRConfig accepts control_auth.
    cfg = KVCRConfig("agent", [("pool", 64)], control_auth=valid_auth)
    assert cfg.control_auth == valid_auth


def test_clean_zap_thread_teardown_and_rebind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key_file = _write_key_file(tmp_path, "teardown.key", [_SEED_A], fmt="hex")
    auth = CurveAuthConfig(enabled=True, key_file=str(key_file))
    ctx = zmq.Context()
    monkeypatch.setattr(zmq.Context, "instance", classmethod(lambda cls: ctx))

    def zap_threads() -> list[threading.Thread]:
        return [t for t in threading.enumerate() if t.name == "kvcr-zmq-zap"]

    assert zap_threads() == []

    ch1 = ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1", auth=auth)
    ch2 = ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1", auth=auth)
    try:
        ch1.initialize()
        ch2.initialize()
        # Both channels share a single per-context ZAP authenticator thread.
        assert len(zap_threads()) == 1
        _send_and_expect(ch1, ch2, b"before-close")

        ch1.close()
        assert len(zap_threads()) == 1
        ch2.close()
        assert zap_threads() == []

        # Re-initializing a fresh channel on the same zmq.Context must rebind
        # inproc://zeromq.zap.01 cleanly without EADDRINUSE.
        with closing(
            ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1", auth=auth)
        ) as ch3:
            ch3.initialize()
            assert len(zap_threads()) == 1
        assert zap_threads() == []

        # A bind failure during initialize() must not leak a ZAP thread.
        ch_fail = ZmqPeerControlChannel(
            "127.0.0.1", free_port(), "127.0.0.1", auth=auth
        )
        with (
            patch.object(zmq.Socket, "bind", side_effect=zmq.ZMQError(13, "boom")),
            pytest.raises(zmq.ZMQError),
        ):
            ch_fail.initialize()
        ch_fail.close()
        assert zap_threads() == []
    finally:
        ch1.close()
        ch2.close()
        started = time.monotonic()
        ctx.term()
        assert time.monotonic() - started < 2.0


def test_kvcr_core_enforces_control_auth_fail_closed(tmp_path: Path) -> None:
    key_a = _write_key_file(tmp_path, "core-a.key", [_SEED_A], fmt="hex")
    key_b = _write_key_file(tmp_path, "core-b.key", [_SEED_B], fmt="hex")
    auth_a = CurveAuthConfig(enabled=True, key_file=str(key_a))
    auth_b = CurveAuthConfig(enabled=True, key_file=str(key_b))
    auth_a_extra = CurveAuthConfig(
        enabled=True,
        key_file=str(key_a),
        previous_key_files=(str(key_b),),
    )
    plain_auth = CurveAuthConfig(enabled=False)

    # 1. Plaintext channel rejected when KVCRConfig.control_auth is enabled.
    plain_channel = ZmqPeerControlChannel(
        "127.0.0.1", free_port(), "127.0.0.1", auth=plain_auth
    )
    with pytest.raises(ValueError, match="matching ZeroMQ CURVE authentication"):
        _KVCRCore(
            KVCRConfig("agent-plain", [("pool", 64)], control_auth=auth_a),
            KVCRBindings(framework_control=plain_channel),
            KVCRBackendConfigs(),
        )

    # 2. Mismatched active key channel rejected.
    channel_b = ZmqPeerControlChannel(
        "127.0.0.1", free_port(), "127.0.0.1", auth=auth_b
    )
    with pytest.raises(ValueError, match="matching ZeroMQ CURVE authentication"):
        _KVCRCore(
            KVCRConfig("agent-mismatch", [("pool", 64)], control_auth=auth_a),
            KVCRBindings(framework_control=channel_b),
            KVCRBackendConfigs(),
        )

    # 3. Mismatched client allow-list rejected.
    channel_a = ZmqPeerControlChannel(
        "127.0.0.1", free_port(), "127.0.0.1", auth=auth_a
    )
    with pytest.raises(ValueError, match="matching ZeroMQ CURVE authentication"):
        _KVCRCore(
            KVCRConfig("agent-allowlist", [("pool", 64)], control_auth=auth_a_extra),
            KVCRBindings(framework_control=channel_a),
            KVCRBackendConfigs(),
        )

    # 3b. Non-ZMQ framework_control without _resolved_auth is also rejected.
    class _UnauthenticatedControl:
        endpoint: str | None = "tcp://127.0.0.1:9999"

        def send(self, endpoint: str, message: bytes) -> bool:
            del endpoint, message
            return False

        def recv(self) -> list[tuple[bytes, float]]:
            return []

        def wait_for_input(self, wake_fd: int, timeout: float) -> bool:
            del wake_fd, timeout
            return False

    with pytest.raises(ValueError, match="matching ZeroMQ CURVE authentication"):
        _KVCRCore(
            KVCRConfig("agent-custom-ctrl", [("pool", 64)], control_auth=auth_a),
            KVCRBindings(framework_control=_UnauthenticatedControl()),
            KVCRBackendConfigs(),
        )

    # 4. Misconfigured / missing key file fails closed even without framework_control.
    local_dram = KVCRBackendConfigs(
        local_dram=LocalDramOptions(pools=[("pool", 0x1000, 64)])
    )
    with pytest.raises(FileNotFoundError):
        _KVCRCore(
            KVCRConfig(
                "agent-missing-key",
                [("pool", 64)],
                control_auth=CurveAuthConfig(
                    enabled=True, key_file=str(tmp_path / "missing.key")
                ),
            ),
            KVCRBindings(),
            local_dram,
        )
    with pytest.raises(ValueError, match="without a key file"):
        _KVCRCore(
            KVCRConfig(
                "agent-no-key",
                [("pool", 64)],
                control_auth=CurveAuthConfig(enabled=True),
            ),
            KVCRBindings(),
            local_dram,
        )

    # 5. Valid control_auth without framework_control stores resolved auth.
    local_only_core = _KVCRCore(
        KVCRConfig("agent-local", [("pool", 64)], control_auth=auth_a),
        KVCRBindings(),
        local_dram,
    )
    assert local_only_core._resolved_control_auth == resolve_curve_auth(auth_a)

    # 6. Matching CURVE channel succeeds.
    matched_core = _KVCRCore(
        KVCRConfig("agent-matched", [("pool", 64)], control_auth=auth_a),
        KVCRBindings(framework_control=channel_a),
        KVCRBackendConfigs(),
    )
    assert matched_core._resolved_control_auth == channel_a._resolved_auth


def test_zap_router_survives_malformed_frames_and_send_errors(
    tmp_path: Path,
    isolated_zmq_context: zmq.Context,
) -> None:
    key_file = _write_key_file(tmp_path, "router-zap.key", [_SEED_A], fmt="hex")
    auth = CurveAuthConfig(enabled=True, key_file=str(key_file))
    pair_a = derive_curve_keypair(_SEED_A)

    assert _ZapAuthenticator._split_router_frames([b"no-delim"]) is None
    assert _ZapAuthenticator._split_router_frames([b"", b"1.0"]) is None

    created_zap_sockets: list[zmq.Socket] = []
    injected_errors: list[Exception] = [
        zmq.Again(),
        zmq.ZMQError(zmq.EAGAIN, "transient"),
    ]
    real_socket = isolated_zmq_context.socket
    real_send_multipart = zmq.Socket.send_multipart

    def spy_socket(socket_type: int, *args: object, **kwargs: object) -> zmq.Socket:
        sock = real_socket(socket_type, *args, **kwargs)
        if socket_type == zmq.ROUTER:
            created_zap_sockets.append(sock)
        return sock

    def flaky_send_multipart(
        self_sock: zmq.Socket,
        msg_parts: list[bytes],
        flags: int = 0,
    ) -> None:
        if self_sock in created_zap_sockets and injected_errors:
            raise injected_errors.pop(0)
        real_send_multipart(self_sock, msg_parts, flags=flags)

    with (
        patch.object(isolated_zmq_context, "socket", side_effect=spy_socket),
        patch.object(zmq.Socket, "send_multipart", flaky_send_multipart),
        closing(
            ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1", auth=auth)
        ) as server,
        closing(
            ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1", auth=auth)
        ) as peer,
    ):
        server.initialize()
        peer.initialize()
        assert server._zap_registration is not None
        domain = server._zap_registration.domain

        assert len(created_zap_sockets) == 1
        assert created_zap_sockets[0].type == zmq.ROUTER
        assert created_zap_sockets[0].sndtimeo == 1000
        assert created_zap_sockets[0].linger == 0

        # Send malformed frame without an empty delimiter via DEALER; must be dropped
        # without poisoning the ROUTER socket.
        dealer = isolated_zmq_context.socket(zmq.DEALER)
        dealer.linger = 0
        with closing(dealer):
            dealer.connect(_ZAP_ENDPOINT)
            dealer.send_multipart([b"malformed-no-delimiter"])
            # Trigger the two injected send_multipart failures (Again + ZMQError).
            for req_id in (b"drop-1", b"drop-2"):
                dealer.send_multipart(
                    [
                        b"",
                        b"1.0",
                        req_id,
                        domain,
                        b"127.0.0.1",
                        b"",
                        b"CURVE",
                        pair_a.public_raw,
                    ]
                )
            deadline = time.monotonic() + 2.0
            while injected_errors and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not injected_errors

        # After malformed frames AND send errors, ZAP must still serve valid REQ
        # queries (no EFSM deadlock) and real CURVE peers must still exchange data.
        req = isolated_zmq_context.socket(zmq.REQ)
        req.linger = 0
        req.setsockopt(zmq.RCVTIMEO, 2000)
        with closing(req):
            req.connect(_ZAP_ENDPOINT)
            req.send_multipart(
                [
                    b"1.0",
                    b"ok-after-errors",
                    domain,
                    b"127.0.0.1",
                    b"",
                    b"CURVE",
                    pair_a.public_raw,
                ]
            )
            reply = req.recv_multipart()
            assert reply[:4] == [b"1.0", b"ok-after-errors", b"200", b"OK"]

        _send_and_expect(peer, server, b"alive-after-zap-faults")


def test_zap_context_gc_and_no_pipe_fd_leak_on_term() -> None:
    pair_a = derive_curve_keypair(_SEED_A)
    allowed = frozenset({pair_a.public_raw})

    def open_fd_count() -> int:
        return len(os.listdir("/proc/self/fd"))

    def zap_threads() -> list[threading.Thread]:
        return [t for t in threading.enumerate() if t.name == "kvcr-zmq-zap"]

    # 1. Context terminated WITHOUT calling reg.close(): thread exits, dead entry
    #    is removed from _ZAP_AUTHENTICATORS, ctx is GC'd, and pipe FDs do not leak.
    gc.collect()
    baseline_fds = open_fd_count()

    ctx = zmq.Context()
    ctx_ref = weakref.ref(ctx)
    reg = register_zap_domain(ctx, "kvcr", allowed)
    assert ctx in _ZAP_AUTHENTICATORS
    assert len(zap_threads()) == 1

    ctx.term()
    deadline = time.monotonic() + 2.0
    while zap_threads() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert zap_threads() == []
    assert ctx not in _ZAP_AUTHENTICATORS

    del ctx
    gc.collect()
    # Even while reg is still alive, neither _ZAP_AUTHENTICATORS nor _ZapAuthenticator
    # nor ZapDomainRegistration retains a strong reference to ctx.
    assert ctx_ref() is None
    assert open_fd_count() <= baseline_fds

    # Closing the registration after context termination is an idempotent no-op.
    reg.close()
    reg.close()

    # 2. Normal reg.close() path also releases ctx cleanly for GC without leaking FDs.
    ctx2 = zmq.Context()
    ctx2_ref = weakref.ref(ctx2)
    reg2 = register_zap_domain(ctx2, "kvcr", allowed)
    reg2.close()
    assert zap_threads() == []
    assert ctx2 not in _ZAP_AUTHENTICATORS

    ctx2.term()
    del ctx2
    gc.collect()
    assert ctx2_ref() is None
    assert open_fd_count() <= baseline_fds


@pytest.mark.parametrize(
    "content",
    [
        b"# TODO: replace with curve key!!",
        b"  # 32-byte indented comment!!!!",
    ],
)
def test_single_line_32_byte_comment_file_fails_closed(
    tmp_path: Path,
    content: bytes,
) -> None:
    assert len(content) == 32
    assert b"\n" not in content and b"\r" not in content
    comment_file = tmp_path / "comment32.key"
    comment_file.write_bytes(content)

    with pytest.raises(ValueError, match="contains no key material"):
        load_secret_keys_from_file(comment_file)
    with pytest.raises(ValueError, match="contains no key material"):
        resolve_curve_auth(CurveAuthConfig(enabled=True, key_file=str(comment_file)))


def test_double_initialize_raises_without_leaking_zap_domain(
    tmp_path: Path,
    isolated_zmq_context: zmq.Context,
) -> None:
    del isolated_zmq_context
    key_file = _write_key_file(tmp_path, "double-init.key", [_SEED_A], fmt="hex")
    auth = CurveAuthConfig(enabled=True, key_file=str(key_file))

    def zap_threads() -> list[threading.Thread]:
        return [t for t in threading.enumerate() if t.name == "kvcr-zmq-zap"]

    with closing(
        ZmqPeerControlChannel("127.0.0.1", free_port(), "127.0.0.1", auth=auth)
    ) as channel:
        channel.initialize()
        registration = channel._zap_registration
        assert registration is not None
        authenticator = registration._authenticator
        assert len(authenticator._domains) == 1

        with pytest.raises(RuntimeError, match="already initialized"):
            channel.initialize()

        # Original ZAP registration and domain count remain intact.
        assert channel._zap_registration is registration
        assert len(authenticator._domains) == 1
        assert len(zap_threads()) == 1

    assert zap_threads() == []

    # Plaintext channel also guards against double initialize().
    with closing(
        ZmqPeerControlChannel(
            "127.0.0.1",
            free_port(),
            "127.0.0.1",
            auth=CurveAuthConfig(enabled=False),
        )
    ) as plain:
        plain.initialize()
        with pytest.raises(RuntimeError, match="already initialized"):
            plain.initialize()
