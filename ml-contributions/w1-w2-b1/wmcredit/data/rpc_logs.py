"""Keyless event-log source over Ethereum JSON-RPC, for D1.

`fetch_logs` pulls eth_getLogs in fixed block chunks and returns the logs in
the node's own layout (blockNumber, blockTimestamp, logIndex, transactionHash,
address, topics, data), which `abi.normalise_log` reads. With `out` it appends
each chunk to a JSONL file and keeps a progress marker next to it, so an
interrupted pull resumes where it stopped.

Tested against the public Flashbots node (https://rpc.flashbots.net) on
2026-11-19. Its limits, which set the defaults here:
  - at most 2,000 blocks per eth_getLogs call;
  - no history before block 15,500,000 (2022-09-08); some backends behind the
    endpoint answer "pruned history unavailable" even above that, so calls are
    retried;
  - it returns `blockTimestamp` with each log, so no extra block lookups.
Older history needs an archive source: BigQuery (d1-data-pipeline) or a keyed
provider. Blockscout's keyless logs API returned no logs for topic-filtered
queries that have them, so it is not used here.

The module uses only the standard library. Requests carry a generic
User-Agent and nothing that identifies the user.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Callable, Iterable, List, Optional, Sequence, Union

DEFAULT_RPC = "https://rpc.flashbots.net"
DEFAULT_CHUNK = 2000
EARLIEST_BLOCK = 15_500_000

Topic = Union[None, str, Sequence[str]]


class RpcError(RuntimeError):
    pass


MIN_INTERVAL = 0.3          # seconds between calls; the public node rate-limits bursts
_last_call = [0.0]


def rpc_call(method: str, params: list, url: str = DEFAULT_RPC, tries: int = 10, timeout: float = 60.0,
             sleep: Callable[[float], None] = time.sleep, opener=urllib.request.urlopen):
    """One JSON-RPC call with pacing, retries and backoff. Raises RpcError
    after `tries` failures. A JSON-RPC error is retried too, because public
    endpoints route calls to backends with different history. HTTP 429 waits
    a minute per failed try; other failures wait 2 s per try. Run one
    fetching process at a time: two in parallel trip the rate limit."""
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    last = None
    for i in range(tries):
        if opener is urllib.request.urlopen:
            wait = MIN_INTERVAL - (time.monotonic() - _last_call[0])
            if wait > 0:
                time.sleep(wait)
            _last_call[0] = time.monotonic()
        limited = False
        try:
            req = urllib.request.Request(url, body, {"Content-Type": "application/json", "User-Agent": "research-client"})
            with opener(req, timeout=timeout) as r:
                out = json.loads(r.read())
            if "result" in out:
                return out["result"]
            last = out.get("error")
        except Exception as e:  # network, HTTP or decoding error
            last = str(e)[:120]
            limited = "429" in last
        sleep(60.0 * (i + 1) if limited else 2.0 * (i + 1))
    raise RpcError(f"{method} failed after {tries} tries: {last}")


def topic_address(addr: str) -> str:
    """An address as a 32-byte topic."""
    return "0x" + addr.lower().replace("0x", "").rjust(64, "0")


def chunks(lo: int, hi: int, size: int = DEFAULT_CHUNK) -> Iterable[tuple]:
    a = lo
    while a <= hi:
        b = min(a + size - 1, hi)
        yield a, b
        a = b + 1


def fetch_logs(address: Union[str, Sequence[str]], topics: Sequence[Topic], from_block: int, to_block: int,
               url: str = DEFAULT_RPC, chunk: int = DEFAULT_CHUNK, out: Optional[str] = None,
               call: Callable = rpc_call, progress_every: int = 0) -> List[dict]:
    """All logs of `address` matching `topics` (eth_getLogs semantics: a list
    per position, None for any) in [from_block, to_block].

    With `out`, logs are appended to that JSONL file chunk by chunk and
    `out + '.progress'` holds the next block, so a second call resumes; the
    return value then holds only the logs fetched by this call. Removed
    (reorged) logs are dropped."""
    if from_block < EARLIEST_BLOCK and url == DEFAULT_RPC:
        raise ValueError(f"the default node keeps no history before block {EARLIEST_BLOCK}")
    start = from_block
    prog = out + ".progress" if out else None
    if prog and os.path.exists(prog):
        with open(prog) as fh:
            start = max(start, int(json.load(fh)["next"]))
    got: List[dict] = []
    for n, (a, b) in enumerate(chunks(start, to_block, chunk), start=1):
        res = call("eth_getLogs", [{"address": address, "fromBlock": hex(a), "toBlock": hex(b), "topics": list(topics)}], url=url)
        res = [g for g in res if not g.get("removed")]
        got += res
        if out:
            with open(out, "a") as fh:
                for g in res:
                    fh.write(json.dumps(g) + "\n")
            with open(prog, "w") as fh:
                json.dump({"next": b + 1}, fh)
        if progress_every and n % progress_every == 0:
            print(f"rpc_logs: block {b} of {to_block}, {len(got)} logs", flush=True)
    return got


def latest_block(url: str = DEFAULT_RPC, call: Callable = rpc_call) -> int:
    return int(call("eth_blockNumber", [], url=url), 16)


def receipt_logs(tx_hash: str, url: str = DEFAULT_RPC, call: Callable = rpc_call) -> List[dict]:
    """Every log of one transaction, from its receipt. Receipt logs carry no
    block timestamp; callers that need one take it from a sibling log."""
    r = call("eth_getTransactionReceipt", [tx_hash], url=url)
    return list(r.get("logs", [])) if r else []
