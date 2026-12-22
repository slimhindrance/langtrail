# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Helpers for the collector tests: a collector on a loopback port, and throwaway certificates."""

import contextlib
import http.client
import json
import shutil
import socket
import ssl
import subprocess
import threading
import time
from pathlib import Path

from langtrail.collector import make_collector
from langtrail.store import Store


def wait_for(predicate, timeout=10.0, interval=0.02):
    """Poll until ``predicate()`` is truthy; return its value (or the last falsy one at the timeout)."""
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value or time.monotonic() >= deadline:
            return value
        time.sleep(interval)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def running_collector(db_path, **options):
    """A collector serving ``db_path`` on a loopback port. Yields ``(server, store, port)``."""
    store = Store(db_path)
    options.setdefault("port", 0)
    server = make_collector(store, **options)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield server, store, server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def run_names(store, project=None):
    """Names of the runs in a database, optionally for one project."""
    if project is None:
        return sorted(r["name"] for r in store.query("SELECT name FROM runs"))
    return sorted(
        r["name"]
        for r in store.query(
            "SELECT r.name FROM runs r JOIN projects p ON p.id = r.project_id WHERE p.name = ?", (project,)
        )
    )


_OPENSSL_CONFIG = """
[req]
distinguished_name = dn
prompt = no
[dn]
CN = placeholder
[v3_ca]
basicConstraints = critical,CA:TRUE
keyUsage = critical,keyCertSign,cRLSign
subjectKeyIdentifier = hash
[v3_server]
basicConstraints = CA:FALSE
subjectAltName = DNS:localhost,IP:127.0.0.1
extendedKeyUsage = serverAuth
[v3_elsewhere]
basicConstraints = CA:FALSE
subjectAltName = DNS:collector.elsewhere.example
extendedKeyUsage = serverAuth
[v3_client]
basicConstraints = CA:FALSE
extendedKeyUsage = clientAuth
[ca]
default_ca = CA_default
[CA_default]
database = {dir}/index.txt
crlnumber = {dir}/crlnumber
default_md = sha256
default_crl_days = 2
"""


class Certificates:
    """A small PKI made with the ``openssl`` command: two CAs, a server, clients, a revocation list.

    Files (all PEM, keys without a passphrase unless noted):

    - ``ca.pem``: the CA that issued everything below
    - ``server.pem`` / ``server.key``: for localhost and 127.0.0.1
    - ``elsewhere.pem`` / ``elsewhere.key``: a server certificate for a different host name
    - ``svc-a.pem`` / ``svc-a.key``, and the same for ``svc-b``, ``reader``, ``admin`` and ``nobody``: client certificates
    - ``revoked.pem`` / ``revoked.key``: a client certificate listed in ``crl.pem``
    - ``svc-a.enc.key``: the svc-a key again, with a passphrase
    - ``other-ca.pem`` and ``stranger.pem`` / ``stranger.key``: a second CA and a client it issued
    """

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.config = directory / "openssl.cnf"
        self.config.write_text(_OPENSSL_CONFIG.format(dir=directory.as_posix()))
        (directory / "index.txt").write_text("")
        (directory / "crlnumber").write_text("01\n")
        self._ca("ca", "langtrail test CA")
        self._ca("other-ca", "some other CA")
        self._leaf("server", "localhost", "v3_server", "ca")
        self._leaf("elsewhere", "collector.elsewhere.example", "v3_elsewhere", "ca")
        for name in ("svc-a", "svc-b", "revoked", "reader", "admin", "nobody"):
            self._leaf(name, name, "v3_client", "ca")
        self._leaf("stranger", "svc-a", "v3_client", "other-ca")  # same name, different issuer
        self._ssl("ca", "-config", self.config, "-keyfile", self.path("ca.key"), "-cert", self.path("ca.pem"),
                  "-revoke", self.path("revoked.pem"))
        self._ssl("ca", "-config", self.config, "-keyfile", self.path("ca.key"), "-cert", self.path("ca.pem"),
                  "-gencrl", "-out", self.path("crl.pem"))
        self._ssl("pkey", "-in", self.path("svc-a.key"), "-aes256", "-passout", "pass:not-a-secret",
                  "-out", self.path("svc-a.enc.key"))

    def path(self, name: str) -> str:
        return str(self.dir / name)

    def _ssl(self, *args) -> None:
        subprocess.run(["openssl", *map(str, args)], check=True, capture_output=True, cwd=self.dir)

    def _key(self, name: str) -> None:
        self._ssl("genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                  "-out", self.path(f"{name}.key"))

    def _ca(self, name: str, common_name: str) -> None:
        self._key(name)
        self._ssl("req", "-x509", "-new", "-key", self.path(f"{name}.key"), "-out", self.path(f"{name}.pem"),
                  "-days", "2", "-subj", f"/CN={common_name}", "-config", self.config, "-extensions", "v3_ca")

    def _leaf(self, name: str, common_name: str, extensions: str, issuer: str) -> None:
        self._key(name)
        self._ssl("req", "-new", "-key", self.path(f"{name}.key"), "-out", self.path(f"{name}.csr"),
                  "-subj", f"/CN={common_name}", "-config", self.config)
        self._ssl("x509", "-req", "-in", self.path(f"{name}.csr"), "-CA", self.path(f"{issuer}.pem"),
                  "-CAkey", self.path(f"{issuer}.key"), "-CAcreateserial", "-out", self.path(f"{name}.pem"),
                  "-days", "2", "-extfile", self.config, "-extensions", extensions)

    def server(self, **extra) -> dict:
        """``make_collector`` options for a collector that requires client certificates from ``ca.pem``."""
        options = {"tls_cert": self.path("server.pem"), "tls_key": self.path("server.key"), "client_ca": self.path("ca.pem")}
        options.update(extra)
        return options

    def client(self, name: str = "svc-a", ca: str = "ca") -> dict:
        """``Ledger`` options for a client holding the named certificate and trusting ``ca``."""
        return {
            "ca_file": self.path(f"{ca}.pem"),
            "client_cert": self.path(f"{name}.pem"),
            "client_key": self.path(f"{name}.key"),
        }


def https_request(port, pki, client=None, path="/", body=None, headers=None):
    """One HTTPS request to a collector on localhost, presenting the named client certificate (or none).

    ``body`` (a dict or bytes) makes it a JSON POST. Returns ``(status, text)``.
    """
    context = ssl.create_default_context(cafile=pki.path("ca.pem"))
    if client:
        context.load_cert_chain(pki.path(f"{client}.pem"), pki.path(f"{client}.key"))
    conn = http.client.HTTPSConnection("localhost", port, timeout=5, context=context)
    try:
        if body is None:
            conn.request("GET", path, headers=headers or {})
        else:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            conn.request("POST", path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
        response = conn.getresponse()
        return response.status, response.read().decode()
    finally:
        conn.close()


def make_certificates(directory: Path):
    """Build the test PKI, or return ``None`` when the ``openssl`` command is missing or cannot do it."""
    if shutil.which("openssl") is None:
        return None
    try:
        return Certificates(directory)
    except (subprocess.CalledProcessError, OSError):
        return None
