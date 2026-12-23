# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Every TLS setting langtrail uses, in one place, plus the loopback check.

Only the collector (``langtrail collect``) and a ledger that was given an
endpoint import this module. langtrail implements no cryptography of its own
and chooses no algorithms: the protocol, the ciphers and certificate checking
all come from the OpenSSL library Python is linked against, so that library's
configuration is what applies.
"""

from __future__ import annotations

import ipaddress
import ssl
from typing import Optional

MINIMUM_VERSION = ssl.TLSVersion.TLSv1_2


def is_loopback(host: str) -> bool:
    """Whether ``host`` names this machine only (so traffic to it never crosses a network)."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _no_password() -> str:
    # Without this, OpenSSL would stop and ask for the passphrase on the terminal.
    raise ValueError(
        "the private key file is encrypted and langtrail never prompts for a passphrase; "
        "use a key file without one, readable only by the account that runs langtrail"
    )


def client_context(
    ca_file: Optional[str] = None, client_cert: Optional[str] = None, client_key: Optional[str] = None
) -> ssl.SSLContext:
    """For a ledger sending to a collector: verify the collector, and present a certificate if given one."""
    context = ssl.create_default_context(cafile=ca_file)  # verifies the chain and the host name
    context.minimum_version = MINIMUM_VERSION
    if client_cert:
        context.load_cert_chain(client_cert, client_key, password=_no_password)
    return context


def server_context(
    cert: str, key: Optional[str] = None, client_ca: Optional[str] = None, client_crl: Optional[str] = None
) -> ssl.SSLContext:
    """For the collector. With ``client_ca`` every connection must present a certificate that CA issued."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = MINIMUM_VERSION
    context.load_cert_chain(cert, key, password=_no_password)
    if client_ca:
        context.load_verify_locations(cafile=client_ca)
        context.verify_mode = ssl.CERT_REQUIRED
    if client_crl:
        context.load_verify_locations(cafile=client_crl)
        context.verify_flags |= ssl.VERIFY_CRL_CHECK_LEAF
    return context


def peer_common_names(sock: object) -> list[str]:
    """The commonName values of the verified certificate the peer presented (empty without one)."""
    getpeercert = getattr(sock, "getpeercert", None)
    if getpeercert is None:
        return []
    cert = getpeercert() or {}
    return [value for rdn in cert.get("subject", ()) for key, value in rdn if key == "commonName"]
