"""Build the anonymized supplementary zip of the paper.

    python paper/supplement/build_supplement.py              # draft: result files keep their "not checked by an author" notes
    python paper/supplement/build_supplement.py --checked    # for submission, after the authors have checked every number

Only files tracked by git go in, at the paths they have in the repository, so the code runs unchanged. What changes on the way:
author names and links to internal notes are removed, wallet addresses in the per-liquidation and per-borrower files become
numbers, the liquidation lists lose their transaction hashes and log indices, and with --checked the notes that say a file awaits an author's check are dropped. The build stops if an identifying
string is left in any file, also inside gzip files, checkpoints and arrays. Outputs, not tracked: supplement/ and supplement.zip.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
W = "ml-contributions/w1-w2-b1/"
R = W + "experiments/results/"
G = "ml-contributions/rq1-governance-events/"

INCLUDE = [
    "math-derivations/*.py", "math-derivations/cascade-amplification.md", "math-derivations/intervention-evaluation.md",
    "math-derivations/model-layer-guarantees.md",
    "ml-contributions/d1-data-pipeline/scripts/*",
    G + "scripts/*", G + "out/*", G + "raw/*", G + "ext/*",
    W + "requirements.txt", W + "wmcredit/*", W + "tests/*", W + "experiments/*.py", W + "experiments/*.json", W + "experiments/*.sh",
    W + "docs/data_schema.md", W + "docs/experiment_methods.md", W + "docs/W1_protocol_layer.md", W + "docs/M1_borrower_diagnosis.md",
    W + "experiments/diagnose_borrowers_2021/*",
    *(R + d + "/*" for d in ("w1_real", "g1_positions", "d1_aws", "d1_gas", "d1_prices", "dex_panel", "real_cascades", "real_maps",
                             "composition", "position_snapshots", "action_panel", "w2_real", "real_e*", "real_m1_forecast", "rq1_rule_learner*",
                             "real_ablations", "archive_*")),
]
EXCLUDE = ["*.log", "*.gitkeep", G + "raw/defillama/*", G + "scripts/outcomes_llama.py", G + "out/outcome_check*",   # an early pilot, not in the paper
           "ml-contributions/d1-data-pipeline/scripts/bq_logs.py"]  # the BigQuery route, never run

# text that names an author or an internal file: (path, regex, replacement); each must match
EDITS = [
    ("math-derivations/model-layer-guarantees.md", r"Shriraghav drafted this file.*?lists what changed\. ", ""),
    ("math-derivations/model-layer-guarantees.md", r"\n## Review log\n.*\Z", "\n"),
]
NOTES = [   # --checked only; the notes wrap over lines in docstrings and over adjacent strings in code
    (r"(Real (?:chain )?data), not yet checked by an author: not a paper result", r"\1"),
    (r"(Real (?:chain )?data(?:; descriptive)?|Descriptive; real data)[;,] not a paper result(?:\s+|\s*\"\n\s*\")until\s+an\s+author\s+(?:has\s+checked|checks)\s+it", r"\1"),
    (r"(Every number is on real data), but none\s+is a paper result until an author has checked it", r"\1"),
    (r"[;,.]?\s*not a paper result until an author has checked it", ""),
]
USERS = {R + "w1_real/aave_v2_liquidations.csv.gz": ("user", "liquidator"),
         R + "w1_real/compound_v2_liquidations.csv.gz": ("borrower", "liquidator")}
DEFENCE = "defence.json"
SCRUB = [R + "w1_real/aave_v2_summary.json", W + "tests/data/aws_topic_samples.jsonl"]   # single liquidations and raw sample logs
GOVERNANCE = G + "out/risk_parameter_changes.csv"                 # a governance transaction can also hold a liquidation; its hash stays
ADDRESS = re.compile(rb"(?:0x|0{24})([0-9a-fA-F]{40})(?![0-9a-fA-F]{1,23}(?![0-9a-fA-F]))")
LEAKS = re.compile(rb"vignesh|shriraghav|nagarajan|\bashok\b|nrvig|tamu\.edu|berkeley\.edu|texas a&m|[A-Za-z]:[\\/]+Users|home-user|"
                   rb"world[-_ ]models?-layer|vn/World|FinFM|\breflex\b|2608\.16155|2612\.15545|@gmail|claude", re.I)
TEXT = (".py", ".md", ".json", ".jsonl", ".csv", ".txt", ".sh", ".sol")
STAMP = (2027, 1, 1, 0, 0, 0)


def tracked():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode().split("\0")
    keep = [f for f in out if f and any(fnmatch.fnmatch(f, p) for p in INCLUDE) and not any(fnmatch.fnmatch(f, p) for p in EXCLUDE)]
    return sorted(keep)


def number(ids: dict, a: str) -> str:
    return ids.setdefault(a.lower(), f"wallet_{len(ids) + 1:06d}") if a else a


def liquidations(raw: bytes, cols, ids: dict, hashes: set) -> bytes:
    rows = list(csv.reader(io.StringIO(gzip.decompress(raw).decode("utf-8"))))
    at = [rows[0].index(c) for c in cols]
    for r in rows[1:]:
        for i in at:
            r[i] = number(ids, r[i])
    drop = {rows[0].index(c) for c in ("tx", "log_index")}               # either one leads back to the wallet
    hashes.update(r[rows[0].index("tx")].lower() for r in rows[1:])
    rows = [[v for i, v in enumerate(r) if i not in drop] for r in rows]
    s = io.StringIO(); csv.writer(s, lineterminator="\n").writerows(rows)
    return gzip.compress(s.getvalue().encode("utf-8"), mtime=0)


def defence(raw: bytes, ids: dict) -> bytes:
    d = json.loads(raw)
    for p in d.values():
        for r in p.get("rows", []) if isinstance(p, dict) else []:
            r["address"] = number(ids, r["address"])
    return json.dumps(d, indent=1).encode("utf-8")


def scrub(b: bytes, ids: dict, hashes: set) -> bytes:
    """Wallets become numbered addresses and liquidation hashes zeros, at the same length, so the decoders still read the logs."""
    b = re.sub(rb"0x[0-9a-f]{64}", lambda m: b"0x" + b"0" * 64 if m.group(0).decode() in hashes else m.group(0), b)
    return re.sub(rb"(?<=0x)[0-9a-f]{40}|(?<=0{24})[0-9a-f]{40}", lambda m: b"%040x" % int(ids["0x" + m.group(0).decode()][7:])
                  if "0x" + m.group(0).decode() in ids else m.group(0), b)


def unlink(text: str, path: str, names: set) -> str:
    """Links to files that are not in the supplement become plain text."""
    def one(m):
        t = m.group(2).split("#")[0]
        full = os.path.normpath(os.path.join(os.path.dirname(path), t)).replace("\\", "/")
        return m.group(0) if not t or t.startswith("http") or full in names or any(n.startswith(full.rstrip("/") + "/") for n in names) else m.group(1)
    return re.sub(r"\[([^\]\[]+)\]\(([^)\s]+)\)", one, text)


def inner(name: str, b: bytes):
    """The bytes of a file and of everything packed in it."""
    yield name, b
    if name.endswith(".gz"):
        yield name + "!", gzip.decompress(b)
    if b[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            for n in z.namelist():
                yield f"{name}!{n}", n.encode() + b"\n" + z.read(n)


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--checked", action="store_true", help="drop the notes that a file awaits an author's check")
    ap.add_argument("--dry", action="store_true", help="run every check and write nothing")
    a = ap.parse_args()
    files, ids, hashes, out = tracked(), {}, set(), {}
    names = set(files)
    for f in files:
        b = open(os.path.join(ROOT, f), "rb").read()
        if f in USERS:
            b = liquidations(b, USERS[f], ids, hashes)
        elif os.path.basename(f) == DEFENCE:
            b = defence(b, ids)
        elif f.endswith(TEXT):
            t = b.decode("utf-8").replace("\r\n", "\n")
            for p, rx, new in EDITS:
                if p == f:
                    t, n = re.subn(rx, new, t, flags=re.S)
                    if n != 1:
                        raise SystemExit(f"{f}: edit matched {n} times: {rx}")
            if f.endswith(".md"):
                t = unlink(t, f, names)
            if a.checked:
                for rx, new in NOTES:
                    t = re.sub(rx, new, t)
            b = t.encode("utf-8")
        out[f] = b
    readme = open(os.path.join(HERE, "README.supplement.md"), encoding="utf-8").read().replace("\r\n", "\n")
    missing = [p for p in re.findall(r"`((?:math-derivations|ml-contributions|experiments|wmcredit|docs|tests)/[^`\s]+)`", readme)
               if not any(fnmatch.fnmatch(n, q) or n.startswith(q.rstrip("/") + "/") for n in names for q in (p, W + p))]
    if missing:
        raise SystemExit(f"README.supplement.md names files that are not in the supplement: {missing}")
    out["README.md"] = readme.encode("utf-8")
    bad = [(n, sorted({m.group(0).decode("latin-1") for m in LEAKS.finditer(x)})) for f, b in out.items() for n, x in inner(f, b) if LEAKS.search(x) or LEAKS.search(n.encode())]
    gov = {r["tx"].lower() for r in csv.DictReader(io.StringIO(out[GOVERNANCE].decode("utf-8")))}
    hashes -= gov
    for f in SCRUB:
        out[f] = scrub(out[f], ids, hashes)
    private = {x.encode() for x in ids if x.startswith("0x")} | {x.encode() for x in hashes}
    for f, b in out.items():
        for n, x in inner(f, b):
            hit = ({m.lower() for m in re.findall(rb"0x[0-9a-fA-F]{64}", x)} | {b"0x" + m.lower() for m in ADDRESS.findall(x)}) & private
            if hit:
                bad.append((n, [f"{len(hit)} wallet addresses or liquidation hashes, e.g. {sorted(hit)[0].decode()}"]))
    if bad:
        for n, m in bad:
            print("LEAK", n, m)
        return 1
    left = {f: n for f, b in out.items() if (n := len(re.findall(rb"until\s+an\s+author|checked by an author", b)))}
    if a.checked and left:
        raise SystemExit(f"notes left in {left}")
    for f, b in out.items():
        if f.endswith(".py"):
            compile(b, f, "exec")
    out["SHA256SUMS"] = "".join(f"{hashlib.sha256(b).hexdigest()}  {f}\n" for f, b in sorted(out.items())).encode()
    if a.dry:
        print(f"dry run passed: {len(out)} files, notes left {sum(left.values())}"); return 0
    d = os.path.join(HERE, "supplement")
    if os.path.isdir(d):
        shutil.rmtree(d)
    for f, b in out.items():
        os.makedirs(os.path.dirname(os.path.join(d, f)), exist_ok=True); open(os.path.join(d, f), "wb").write(b)
    z = os.path.join(HERE, "supplement.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for f, b in sorted(out.items()):
            i = zipfile.ZipInfo("supplement/" + f, STAMP); i.compress_type = zipfile.ZIP_DEFLATED; i.external_attr = 0o644 << 16; zf.writestr(i, b)
    print(f"{len(out)} files, {sum(map(len, out.values())) / 1e6:.1f} MB, zip {os.path.getsize(z) / 1e6:.1f} MB, {len(ids)} wallets numbered, no identifying string found")
    print(f"notes that a file awaits an author's check: {sum(left.values())}" + ("" if a.checked else " (draft; rebuild with --checked before submission)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
