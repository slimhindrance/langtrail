# The collector

By default every process records to a SQLite file on its own machine and
nothing leaves that machine. The collector is the opt-in way to see several
hosts' records in one place: one process that accepts copies of records from
ledgers you point at it and shows them in the same pages `langtrail serve`
does.

It is opt-in on both sides. A ledger sends only if you give it an endpoint, and
the modules that can open a connection (`langtrail.remote`, `langtrail.collector`)
are not imported until you do. `langtrail serve` is unchanged.

- [Try it on one machine](#try-it-on-one-machine)
- [Run it on a network](#run-it-on-a-network)
- [Who may do what: the access policy](#who-may-do-what-the-access-policy)
- [The audit log](#the-audit-log)
- [Settings](#settings)
- [How records get there](#how-records-get-there)
- [What is checked](#what-is-checked)
- [Limits of this version](#limits-of-this-version)

## Try it on one machine

```bash
langtrail --db collector.db collect                          # http://127.0.0.1:8765
LANGTRAIL_ENDPOINT=http://127.0.0.1:8765 python your_app.py  # in another terminal
```

Or run `python examples/07_collector.py`, which starts a collector and sends it
traces from two simulated services. Plain HTTP works only on a loopback
address, for exactly this purpose.

## Run it on a network

On any address other than loopback the collector refuses to start without TLS,
and without a CA for client certificates:

```bash
langtrail --db /var/lib/langtrail/collector.db collect \
    --host 0.0.0.0 --port 8765 \
    --tls-cert collector.pem --tls-key collector.key \
    --client-ca clients-ca.pem
```

When it starts it prints who can connect:

```
langtrail collector on https://0.0.0.0:8765/  (database: /var/lib/langtrail/collector.db)
  who can read and add records: clients with a certificate from clients-ca.pem
  ledgers send to it with LANGTRAIL_ENDPOINT=https://<this host>:8765
```

Each application then sets:

```bash
export LANGTRAIL_ENDPOINT=https://collector.example.internal:8765
export LANGTRAIL_CA_FILE=/etc/langtrail/collector-ca.pem     # who issued the collector's certificate
export LANGTRAIL_CLIENT_CERT=/etc/langtrail/this-app.pem
export LANGTRAIL_CLIENT_KEY=/etc/langtrail/this-app.key
```

and a person reading the record opens `https://collector.example.internal:8765/`
in a browser that holds a client certificate from the same CA.

What you need from your PKI:

| File | What it must be |
|---|---|
| `--tls-cert`, `--tls-key` | The collector's certificate and key. The certificate's subject alternative name must match the host name or address clients put in `LANGTRAIL_ENDPOINT`. |
| `--client-ca` | The CA (or bundle) whose certificates are allowed to connect. |
| `LANGTRAIL_CLIENT_CERT`, `LANGTRAIL_CLIENT_KEY` | A certificate from that CA, for client authentication. |
| `LANGTRAIL_CA_FILE` | The CA that issued the collector's certificate. Without it the system trust store is used. |

Private key files must not have a passphrase. langtrail never prompts for one
(a service has nobody to answer), and says so instead of hanging. Protect the
file with permissions.

To check a client's setup without sending anything:

```bash
langtrail push --check
# reached the langtrail 0.3.0 collector at collector.example.internal:8765, which sees this client as 'this-app'
```

### As a service

```ini
# /etc/systemd/system/langtrail-collector.service
[Unit]
Description=langtrail collector
After=network-online.target

[Service]
User=langtrail
ExecStart=/opt/langtrail/bin/langtrail --db /var/lib/langtrail/collector.db collect \
    --host 0.0.0.0 --port 8765 \
    --tls-cert /etc/langtrail/collector.pem --tls-key /etc/langtrail/collector.key \
    --client-ca /etc/langtrail/clients-ca.pem
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

The access log goes to standard error, one line per request: time, client
address, certificate name, request line and status. The request line is logged
without its query string, so the log shows which page was asked for and never
what was searched for. A page's address includes a project name and, for a
component page, the component's name (a run name). Beyond that the log holds
no record content: no prompts, no outputs, no search terms.

## Who may do what: the access policy

Without `--access`, everyone the collector admits can read and add everything.
With it, each certificate gets only what a policy file grants, and every
request is entered in an [audit log](#the-audit-log):

```bash
langtrail --db /var/lib/langtrail/collector.db collect --host 0.0.0.0 \
    --tls-cert collector.pem --tls-key collector.key --client-ca clients-ca.pem \
    --access /etc/langtrail/access.toml
```

```toml
# /etc/langtrail/access.toml
# Names are the common names of client certificates.

[clients."checkout-service"]
write = ["checkout"]

[clients."search-service"]
write = ["search-*"]              # * matches any run of characters; nothing else is special

[clients."DOE.JANE.Q.1234567890"]
read = ["checkout", "search-*"]

[clients."collector-admin"]
admin = true                      # read and write everything; see datasets and the audit log
```

The rules:

- **Nothing is granted by default.** A certificate with no entry gets `403`
  for every request. An entry with only `write` cannot open a single page, and
  one with only `read` cannot send a record.
- **`read`** covers a project's page, its call map and component pages, its
  traces and their exports. The project list and its usage table show only
  those projects. Anything else
  gets exactly the answer a page that does not exist gets, so the pages cannot
  be used to find out what is there.
- **`write`** is checked for every record against what is already stored, not
  only against the project the record names. A sender cannot overwrite a run
  by reusing its id, add a run to a trace that has runs in a project it may
  not write to, move one of its own runs into such a trace, attach feedback to
  someone else's run, or replace someone else's feedback.
- **A refused record is rejected by itself.** The rest of the request is
  stored and the sender's log says why. Refused records are not sent again; if
  the policy was the mistake, fix it and run `langtrail push --all` on the
  sending machine, which re-sends that database.
- **A trace is shown whole or not at all.** A reader of a trace with runs in
  several projects needs `read` on all of them.
- **`admin`** may do everything, and is the only one who sees `/datasets` and
  `/audit`.
- **Mistakes are errors.** An unknown key, a list that is not a list, or TOML
  that does not parse stops the collector from starting, so a typo cannot
  silently grant or remove access.
- **The file is re-read when it changes**, about once a second. A changed file
  that does not parse is not applied: the previous policy stays in force, and
  the failure is logged and entered in the audit log.
- **Protect the file.** Whoever can edit it can grant themselves anything. The
  collector warns at start if other accounts on the machine can write to it.

`--access` needs `--client-ca`, because permissions are granted to certificate
names the collector has verified. It replaces `--allow-cn`.

A client can ask what it has been given:

```bash
langtrail push --check
# reached the langtrail 0.3.0 collector at collector.example.internal:8765, which sees this client as 'checkout-service'
# its access policy lets this client write to: checkout
#                                and read from: nothing
```

## The audit log

A collector started with `--access` keeps an audit log in its database. One
entry is written for:

| Action | What happened |
|---|---|
| `write.batch` | A request with records. The detail holds counts per project of what was stored, and how many records were denied or invalid. Outcome `allowed`, `partial`, `denied` or `refused`. |
| `read.projects`, `read.project`, `read.map`, `read.component`, `read.trace`, `export.trace`, `read.assessment`, `read.datasets`, `read.dataset`, `read.audit` | A page was asked for. Outcome `allowed`, `denied` or `not_found`. For a call map or a component page the target is the project. |
| `check.health` | `langtrail push --check`. |
| `request` | A certificate with no entry in the policy asked for something. Outcome `denied`. |
| `tls.refused` | A TLS handshake failed: no certificate, an untrusted one, a revoked one. At most one entry per address every 10 seconds, with a count of the attempts in between, so a caller who has not proved who they are cannot fill the log. |
| `policy.loaded`, `policy.reload_failed` | The policy file changed. The detail holds the file's SHA-256. |
| `collector.started`, `collector.stopped` | Start (version, address, policy file and its SHA-256) and a clean stop (Ctrl+C or SIGTERM). |

Each entry has a number, the time (UTC), the certificate name, the address,
the action, its target (a project name or trace id), the outcome and a small
detail. It never contains record content: no prompts, no outputs, no run
names, no search terms.

Two things are guaranteed:

- **Records and their entry are stored together.** A request's records and its
  audit entry are committed in one transaction. If the entry cannot be
  written, nothing is stored, the sender is told to try again, and it does.
- **No entry, no page.** A page is not sent until its entry is written.

Reading it:

```bash
langtrail --db collector.db audit show                                # the last 50 entries
langtrail --db collector.db audit show --actor svc-a --outcome denied
langtrail --db collector.db audit show --action read.trace --json     # one JSON object per line
```

Administrators also have it as a page at `/audit`.

### Checking that it has not been altered

Each entry stores the SHA-256 of the entry before it together with its own
fields:

```
hash = SHA-256( prev_hash + "\n" + JSON([seq, at, actor, address, action, target, outcome, detail]) )
```

The JSON is written compactly with ASCII escapes (Python's
`json.dumps(..., separators=(",", ":"))`), `detail` is the stored text or
`null`, and the first entry's `prev_hash` is 64 zeros. Changing, removing or
reordering an entry therefore breaks every hash after it:

```bash
langtrail --db collector.db audit verify
# 1482 entries, chain intact
# head: 1482:3014893ca16829c5af2f205bf527c1c53f9b1eaab0a623212ac4864db14822a4
```

`verify` exits with status 1 and names the first bad entry if the chain is
broken.

**What this does and does not prove.** The chain makes changes evident; it
does not make them impossible. Someone who can write to the database file
could alter an entry and recompute every hash after it, or cut entries off the
end, and `verify` by itself would still pass. To catch that, note the head
(the `SEQ:HASH` that `verify` prints, and that the collector prints when it
starts) somewhere the collector's account cannot write, and check it later:

```bash
langtrail --db collector.db audit verify --expect 1482:3014893ca16829c5af2f205bf527c1c53f9b1eaab0a623212ac4864db14822a4
```

That fails if entry 1482 is gone or no longer has that hash, which is what a
rewrite or a cut would cause. Everything up to the noted head is then known to
be as it was when you noted it.

Not in the audit log: commands run directly against the database file on the
collector's machine (`langtrail prune`, `sqlite3`). Access to that file is the
trust boundary. Requests for paths that do not exist appear only in the access
log on standard error.

## Settings

### `langtrail collect`

| Option | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | Address to listen on. |
| `--port` | `8765` | |
| `--tls-cert`, `--tls-key` | none | The collector's certificate and key (PEM). Required off loopback. |
| `--client-ca` | none | Require a client certificate issued by this CA. Required off loopback unless `--allow-anonymous`. |
| `--client-crl` | none | A revocation list (PEM) from that CA. Certificates on it are refused during the handshake. Restart the collector to load a newer list. |
| `--allow-cn NAME` | any | Admit only certificates with this common name. Repeatable. |
| `--allow-anonymous` | off | Accept clients without a certificate off loopback. Anyone who can reach the port can then read and add records. |
| `--max-body-mb` | `32` | Largest request accepted. |
| `--access FILE` | none | A policy file saying which certificate may read and write which projects. Also turns on the audit log. Needs `--client-ca`; replaces `--allow-cn`. |
| `--db` (before `collect`) | `~/.langtrail/traces.db` | The collector's database file. |

### A ledger that sends

| Variable | `Ledger(...)` argument | Default | Meaning |
|---|---|---|---|
| `LANGTRAIL_ENDPOINT` | `endpoint` | unset: local only | The collector's address. `https://`, or `http://` for loopback only. |
| `LANGTRAIL_CA_FILE` | `ca_file` | system trust store | CA used to verify the collector. |
| `LANGTRAIL_CLIENT_CERT` | `client_cert` | none | This client's certificate. |
| `LANGTRAIL_CLIENT_KEY` | `client_key` | in the certificate file | Its private key. |
| `LANGTRAIL_TIMEOUT` | | `10` | Seconds to wait for the collector on each request. |
| `LANGTRAIL_FLUSH_TIMEOUT` | | `5` | Seconds to keep sending at exit before leaving the rest for later. |

These are read once, when the `Ledger` is created. `Ledger(endpoint="")` keeps
a ledger local even when `LANGTRAIL_ENDPOINT` is set. A setting that cannot
work (an `http://` endpoint on another host, a missing certificate file, a key
with a passphrase) raises `ValueError` when the ledger is created, not later.

### `langtrail push`

```bash
langtrail push            # send what is waiting in the default database
langtrail push --all      # queue every run and feedback record in the database, then send
langtrail push --check    # test the connection; report what is waiting
```

`--endpoint`, `--ca-file`, `--client-cert` and `--client-key` override the
variables. `push --all` is how a file recorded without an endpoint gets to a
collector; sending the same records twice changes nothing.

## How records get there

1. The ledger writes each record to the local database exactly as it does
   without a collector, and in the same transaction adds a copy to an `outbox`
   table. The two cannot disagree: a record is queued if and only if it was
   stored. (The `outbox` table is created the first time a ledger is given an
   endpoint. A local-only database never has one.)
2. A background thread sends the outbox in order, up to 200 records per
   request, and deletes what the collector accepted.
3. If the collector cannot be reached, the records wait. The thread retries
   after 1, 2, 4 ... up to 60 seconds, logs one warning when the trouble starts
   and one line when it ends. The application is not slowed down and does not
   see an error.
4. At exit langtrail keeps sending for up to `LANGTRAIL_FLUSH_TIMEOUT` seconds,
   and stops at once if the collector is unreachable. Whatever is left is sent
   the next time that database is opened with an endpoint, or by `langtrail push`.
   `ledger.flush_remote()` does the same on demand and returns how many
   records are still waiting.

Details that matter when something goes wrong:

- **Order is kept.** Only one sender at a time works on a database's outbox,
  across threads and processes (a lease in the database, which lapses if its
  holder dies). So a run's update never overtakes its creation, and several
  worker processes can share one database file.
- **Twice is harmless.** The collector stores each record under its id, so a
  batch that was delivered but not acknowledged can be sent again.
- **A record the collector refuses is given up on, not retried forever.** If a
  request is refused as malformed or too large, the records in it are sent one
  by one; the one that is refused is logged and dropped from the outbox (it
  stays in the local database), and the rest go through.
- **`fork()`.** A forked child becomes its own sender with its own connection.
- **One host only.** The sender connects to the host in the endpoint and
  nowhere else. It does not follow redirects and does not use `HTTP_PROXY` or
  `HTTPS_PROXY`.
- **Hidden data stays hidden.** `LANGTRAIL_HIDE_INPUTS`, `LANGTRAIL_HIDE_OUTPUTS`,
  `LANGTRAIL_HIDE_METADATA` and sampling are applied before a record is stored,
  so what they remove is not sent either.

On the collector, each stored run gets a `source` block (shown under the run in
the viewer): the time it arrived, the sender's address, the host name the
sender reported, and the certificate name verified during the handshake. The
collector writes this itself; a sender cannot supply its own.

Projects travel by name. Each database keeps its own project ids, so two hosts
recording to project `checkout` end up in one `checkout` project on the
collector.

## What is checked

- **Transport.** TLS 1.2 or newer. The ciphers, the certificate checks and the
  protocol come from the OpenSSL library your Python is linked against;
  langtrail contains no cryptographic code of its own and does not choose
  algorithms. It has not been tested on a system running OpenSSL in FIPS mode.
- **The collector's identity.** A sending ledger verifies the collector's
  certificate chain and host name. There is no option to turn that off.
- **The client's identity.** With `--client-ca` the handshake fails unless the
  client presents a certificate that CA issued (and that `--client-crl` does
  not revoke). `--allow-cn` then narrows by name. This applies to reads and
  writes alike.
- **Every request.** Only `POST /api/v1/batch` with `Content-Type:
  application/json` and a `Content-Length` within the limit is accepted for
  writing. Requests carrying an `Origin` header are refused, so a web page open
  in a browser that holds a client certificate cannot write through it.
- **Every record.** Ids must be UUIDs, timestamps must parse (they are stored
  in one normalised form), token counts must be integers, columns that hold
  JSON must hold valid JSON of the right shape, and unknown columns are
  refused. A bad record is rejected by itself; the rest of the request is
  stored. See `src/langtrail/wire.py` for the format and the checks.
- **A slow or silent client** holds up no one else: each connection's TLS
  handshake runs in its own thread with a 10 second limit, and an idle or
  stalled connection is closed after 60 seconds.
- **The viewer pages** are the same as `langtrail serve`: everything stored is
  escaped, nothing loads from another site, and a strict content security
  policy is sent.

## Limits of this version

- **Permissions are per certificate name and per project.** There are no
  groups and nothing finer than a project. Without `--access` there are no
  permissions at all: everyone the collector admits can read and add
  everything, and no audit log is kept.
- **The audit log shows tampering; it cannot prevent it.** See
  [Checking that it has not been altered](#checking-that-it-has-not-been-altered)
  for what has to be noted elsewhere for the check to mean something.
- **The audit log is never trimmed.** It grows by one row per request and
  there is no retention command yet.
- **Traces, attachments and feedback are sent. Datasets, examples and
  assessment summaries are not.** Assessment runs and their scores appear on
  the collector as ordinary traces.
- **Deletions are not propagated.** `langtrail prune` and `delete_project` act
  on one database. Prune the collector's own file on the collector:
  `langtrail --db collector.db prune --older-than 30`.
- **One process, one SQLite file.** No replication and no failover. Senders
  queue while the collector is down, which covers restarts and short outages.
- **Stored as plain text.** Like the local file, the collector's database is
  not encrypted; put it on an encrypted volume and restrict the service
  account.
- **A new revocation list needs a restart.**
- **The outbox has no size cap.** While a collector is unreachable, a busy
  application's local file grows by a copy of each record until delivery
  resumes. `langtrail push --check` shows how many are waiting.
