# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0
"""Try the collector on one machine: two "services", each with its own record, share one viewer.

Each service records to its own file exactly as it would without a collector,
and also sends its records to a collector started here on 127.0.0.1. Nothing
leaves this machine. On a real network the collector requires TLS and client
certificates; see docs/collector.md.

    python examples/07_collector.py      # open the address it prints; Ctrl+C to stop
"""

import threading
import time
from pathlib import Path

from langtrail import Ledger, ledger_context, record
from langtrail.collector import make_collector

HERE = Path(__file__).parent
COLLECTOR_DB = HERE / "collector.db"
SERVICES = {
    "search-api": ["What is a ledger?", "What is a trace?"],
    "billing-worker": ["Explain a token."],
}


@record("llm", name="ollama.chat", metadata={"provider": "ollama", "model": "llama3.1:8b"})
def draft(question: str) -> dict:
    """Stands in for a local model call (wrap_ollama records these automatically)."""
    time.sleep(0.05)
    return {"content": f"About: {question}", "usage": {"input_tokens": 12, "output_tokens": 6, "total_tokens": 18}}


@record
def answer(question: str) -> str:
    return draft(question)["content"]


def main(serve: bool = True) -> None:
    collector = make_collector(COLLECTOR_DB, port=0)  # 127.0.0.1, on any free port
    threading.Thread(target=collector.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{collector.server_address[1]}"
    try:
        for service, questions in SERVICES.items():
            # In an application you would set LANGTRAIL_ENDPOINT instead of passing endpoint=.
            ledger = Ledger(db_path=HERE / f"{service}.db", endpoint=url)
            with ledger_context(project=service, ledger=ledger):
                for question in questions:
                    answer(question)
            waiting = ledger.flush_remote()
            ledger.cleanup()
            print(f"{service}: recorded in {service}.db and sent to the collector ({waiting} records still waiting)")
        print(f"\nBoth services' traces are in one place: {url}/   (Ctrl+C to stop)")
        if serve:
            threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        collector.shutdown()
        collector.server_close()


if __name__ == "__main__":
    main()
