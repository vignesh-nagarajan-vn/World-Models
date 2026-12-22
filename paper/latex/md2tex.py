"""Build the LaTeX body of the paper from the Markdown sections. Run from anywhere:

    python paper/latex/md2tex.py            # sections/*.tex, references.bib, figures/, build_report.txt
    cd paper/latex && latexmk -pdf main.tex

The Markdown files stay the source: edit them, never sections/*.tex. What it does beyond plain conversion:
  citations     "(Lucas, 1976)" and "Todd and Wolpin (2006)" become \\citep and \\citet, matched on the authors and year of
                the .bib entries; one that matches nothing stops the build
  references    "Section 4.1", "Appendix F.7", "Table 3" and "Figure 1" become \\ref links
  placeholders  "[TBD: candidate 13, real_e3/e3.md; author check]" prints the value in red (\\cand) without its source file, and
                "[CHECKED: ...]", the same once an author has checked it, in black;
                an open author decision prints nothing. Both are listed in build_report.txt, so nothing disappears unseen
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
ROOT = os.path.dirname(PAPER)
BIB = os.path.join(ROOT, "literature-review", "vignesh-literature", "references.bib")
RESULTS = os.path.join(ROOT, "ml-contributions", "w1-w2-b1", "experiments", "results")
MAIN = ["0-abstract", "1-introduction", "2-related-work", "3-model", "4-theory", "5-experiments", "6-conclusion"]
# a .tex source is a hand-drawn TikZ figure in latex/figures; a .pdf is copied from the experiment results on every build
FIGURES = {"1": ("overview.tex", "figure*"), "2": ("theory.tex", "figure"), "3": ("real_maps/fig_lambda_timeline.pdf", "figure*"),
           "F.1": ("real_e3/fig1_m1_bounds.pdf", "figure")}
LONG = {"E.1"}                                               # appendix tables taller than a page: they break across pages
WIDE = {"1"}                                                  # main-text tables that span both columns
UNICODE = {"η": r"\eta", "λ": r"\lambda", "μ": r"\mu", "ν": r"\nu", "δ": r"\delta", "φ": r"\varphi", "ψ": r"\psi", "τ": r"\tau", "π": r"\pi",
           "θ": r"\theta", "κ": r"\kappa", "Δ": r"\Delta", "ε": r"\varepsilon", "ρ": r"\rho", "σ": r"\sigma", "ω": r"\omega", "Λ": r"\Lambda",
           "χ²": r"\chi^2", "χ": r"\chi", "β": r"\beta", "α": r"\alpha", "γ": r"\gamma", "ξ": r"\xi", "−": "-", "×": r"\times", "±": r"\pm", "≥": r"\ge", "≤": r"\le",
           "→": r"\to", "√": r"\surd", "′": "'", "²": "^2"}
report = []


def balanced(s: str, i: int) -> int:
    """Index just past the ] that closes the [ at i."""
    d = 0
    for j in range(i, len(s)):
        d += (s[j] == "[") - (s[j] == "]")
        if d == 0:
            return j + 1
    raise SystemExit("unclosed [ near: " + s[i: i + 120])


# ---- placeholders -------------------------------------------------------------------------------------------
_F = r"(?:the archived )?`?(?:[\w*./\-]*\w[\w*./\-]*\.(?:md|json|csv(?:\.gz)?|pdf|parquet)\*?|W1_real_replay|w2_real\b|d1_prices\b(?!/))`?(?: to `?4\.md`?|, `?seconds`?)?(?: \((?:gates|tables?|daily table)\))?"
_LEAD = r"(?:from |in |G1 confirmatory |a separate run of the same seed, )?"
_SRC = rf"{_LEAD}{_F}(?:(?:, and|,| and| against| to|;) {_LEAD}{_F})*"


def clean(s: str) -> str:
    t = s.strip()
    m = re.fullmatch(r"author check, ((?:Table|Section|Appendix) .*)", t)   # a pointer to where the checked numbers are
    if m:
        return f"({m.group(1)})"
    t = re.sub(r"; note: .*?(?=; author check|$)", "", t)           # a note to the authors, not paper text
    t = re.sub(r"[;,.]?\s*author check(?: against[^.;]*(?:\.\w+[^.;]*)*)?[.]?\s*$", "", t)
    t = re.sub(r"^author check(?:, `[^`]*`|\.)?\s*", "", t)
    t = re.sub(r"\bauthor check\.\s*", "", t)
    t = re.sub(r"\bCandidate(?:s|\ values?)(?: from)?\b[^.]*?(?:`[^`]*`[^.`]*)*(?:\.\s*|$)", "", t)
    t = re.sub(rf"\s*\({_SRC}(?:, [^()]*)?\)", "", t)
    t = re.sub(rf"(?:^|[,;:]\s*|\.\s+){_SRC}(?=\s*(?:[;:.,]|$))", "", t)
    t = re.sub(r"^(?:candidate|candidates)\b[:,]?\s*", "", t.strip(" ,;:."))
    t = re.sub(rf"^{_SRC}\s*[:.,]?\s*", "", t)
    return re.sub(r"^[.,;:]\s+", "", t.strip(" ,;:"))


def placeholders(s: str, where: str) -> str:
    out, i = "", 0
    while True:
        j = min((x for x in (s.find("[TBD", i), s.find("[CHECKED:", i)) if x >= 0), default=-1)
        if j < 0:
            return out + s[i:]
        k = balanced(s, j)
        done = s.startswith("[CHECKED:", j)                          # an author has checked the value: printed in black
        raw = re.sub(r"^\[(?:TBD|CHECKED):?\s*", "", s[j:k - 1])
        if raw.startswith("pending"):
            val = ""; report.append(f"PENDING {where}: {raw[:300]}")
        elif "authors decide" in raw and "candidate" not in raw:
            val = ""; report.append(f"DECIDE  {where}: {raw[:300]}")
            head = raw.split("authors decide")[0].strip()
            if len(head) > 40:
                val = "@@C" + clean(head) + "@@E"
        else:
            val = clean(raw)
            report.append(f"{'CHECKED' if done else 'VALUE  '} {where}: {raw[:200]!r} -> {val[:200]!r}")
            if val and len(val) > 60 and val[-1] not in ".:" and re.match(r"\s+[A-Z*\[]|\s*$|\n(?:\n|- |\d)", s[k: k + 3]) and re.search(r"(?:^|[.*:]\s*)$", s[i:j]):
                val += "."                                          # the placeholder was a whole sentence
            if val and val[0].islower() and re.search(r"(?:^|\. |RQ\d: |\n\n)$", s[i:j]) and " " in val:
                val = val[0].upper() + val[1:]
            val = "@@C" + val + "@@E" if val else ""
        pre = s[i:j]
        out += pre
        nxt = s[k: k + 1]
        if val and nxt in ".;,)" and val[-4:-3] == "." and nxt:
            val = val[:-4] + "@@E"
        if not val:
            out = out.rstrip(" ") + (" " if nxt not in ("", ".", ",", ";", ")", "\n") else "")
        if j >= 0 and s.startswith("[CHECKED:", j):
            val = val.replace("@@C", "").replace("@@E", "")
        out += val
        i = k


# ---- citations ----------------------------------------------------------------------------------------------
def tex_plain(s: str) -> str:
    acc = {'\\"o': "ö", '\\"u': "ü", '\\"a': "ä", "\\'i": "í", "\\'o": "ó", "\\'e": "é"}
    for a, b in acc.items():
        s = s.replace("{" + a + "}", b).replace(a[:2] + "{" + a[2] + "}", b)
    return s.replace("{", "").replace("}", "")


def load_bib() -> dict:
    keys, found = {}, {}
    for path in (BIB, os.path.join(HERE, "paper_only.bib")):
        t = open(path, encoding="utf-8").read()
        for m in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", t, re.S):
            a = tex_plain(re.search(r"author\s*=\s*\{(.*?)\},\s*\n", m.group(2), re.S).group(1))
            y = re.search(r"year\s*=\s*\{(\d+)", m.group(2)).group(1)
            L = [x.split(",")[0].strip() for x in a.split(" and ")]
            names = {f"{L[0]} et al."} if len(L) > 2 else {" and ".join(L)}
            if len(L) == 3:
                names.add(f"{L[0]}, {L[1]}, and {L[2]}")
            for n in names:
                found.setdefault((n, y), []).append((tex_plain(re.search(r"title\s*=\s*\{(.*?)\},\s*\n", m.group(2), re.S).group(1)), m.group(1)))
    for (n, y), v in found.items():                                 # same authors and year: 2026a, 2026b by title, as the .bst letters them
        for i, (_, key) in enumerate(sorted(v)):
            keys[n, y if len(v) == 1 else y + "abcdef"[i]] = key
    return keys


def cite(s: str, keys: dict, where: str) -> str:
    names = sorted({n for n, _ in keys}, key=len, reverse=True)
    N = "(?:" + "|".join(re.escape(n) for n in names) + ")"

    def paren(m):
        parts = [p.strip() for p in m.group(1).split(";")]
        ks, tail = [], ""
        for p in parts:
            q = re.fullmatch(rf"({N}),? (\d{{4}}[a-f]?)(.*)", p)
            if not q or (q.group(1), q.group(2)) not in keys:
                return m.group(0)
            ks.append(keys[q.group(1), q.group(2)]); tail = q.group(3) or tail
        return rf"@@P{','.join(ks)}¦{tail.strip(' ,')}@@"
    s = re.sub(r"\(([^()]*\d{4}[^()]*)\)", paren, s)
    s = re.sub(rf"({N}|Granovetter's) \((\d{{4}}[a-f]?)\)", lambda m: ("Granovetter's " if m.group(1).endswith("'s") else "") +
               ("@@Y" if m.group(1).endswith("'s") else "@@T") + keys[m.group(1).removesuffix("'s"), m.group(2)] + "¦@@", s)
    left = re.search(r"\((?:[^()]*[A-Z][\w\-]+(?: et al\.| and [A-Z]\w+)?), (?:19|20)\d\d[a-f]?\)", s)
    if left and "ICML" not in left.group(0):
        raise SystemExit(f"{where}: citation not in the .bib files: {left.group(0)}")
    return s


# ---- inline text --------------------------------------------------------------------------------------------
def inline(s: str) -> str:
    keep = []

    def hold(x):
        keep.append(x); return f"\x00{len(keep) - 1}\x01"
    s = re.sub(r"\$\$(.+?)\$\$", lambda m: hold("$" + m.group(1) + "$"), s, flags=re.S)
    s = re.sub(r"\\\$", lambda m: hold(r"\$"), s)
    s = re.sub(r"`([^`]+)`", lambda m: hold(code(m.group(1))), s)
    # a $ before a digit is money unless a closing $ makes it math
    s = re.sub(r"\$(?=\d[\d.,]*(?:M|B|k| million|,|\.| |\)|$|\]|@))(?![^$\n]{0,60}\\[a-z])", lambda m: hold(r"\$"), s)
    s = re.sub(r"\$([^$]+?)\$", lambda m: hold("$" + mathfix(m.group(1)) + "$"), s, flags=re.S)
    s = re.sub(r"@@P([^¦]*)¦(.*?)@@", lambda m: hold(rf"\citep{'[' + m.group(2) + ']' if m.group(2) else ''}{{{m.group(1)}}}"), s)
    s = re.sub(r"@@T([^¦]*)¦@@", lambda m: hold(rf"\citet{{{m.group(1)}}}"), s)
    s = re.sub(r"@@Y([^¦]*)¦@@", lambda m: hold(rf"\citeyearpar{{{m.group(1)}}}"), s)
    s = re.sub(r"\[([^\]]+)\]\((?:[^)]+)\)", r"\1", s)
    s = re.sub(r"\b(Sections?|Appendix|Table|Figure) (\d(?:\.\d)?|[A-F](?:\.\d+)?)\b", lambda m: ref(m, hold), s)
    s = s.replace("\\", r"\textbackslash{}")
    s = re.sub(r"([&%#_])", r"\\\1", s).replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
    s = re.sub(r"(?<![\w*])\*\*(.+?)\*\*", r"\\textbf{\1}", s, flags=re.S)
    s = re.sub(r"(?<![\w*])\*([^*\n]+?)\*(?![\w*])", r"\\emph{\1}", s)
    s = re.sub(r"(?<=\d)–(?=\d)", "--", s).replace("∎", r"\hfill$\square$").replace("’", "'")
    s = re.sub(r'"([^"]*)"', r"``\1''", s)
    for u, t in UNICODE.items():
        s = s.replace(u, f"${t}$")
    s = s.replace("@@C", r"\cand{").replace("@@E", "}")
    s = re.sub(r"\x00(\d+)\x01", lambda m: keep[int(m.group(1))], s)
    s = re.sub(r"\x00(\d+)\x01", lambda m: keep[int(m.group(1))], s)
    bad = [c for c in s if ord(c) > 127 and c not in "öüäíóé"]
    if bad:
        raise SystemExit(f"unmapped characters {sorted(set(bad))} in: {s[:160]}")
    return s


def mathfix(t: str) -> str:
    t = t.replace(r"\mathbb{1}", r"\mathbf{1}")                      # AMS blackboard bold has no digits
    return "".join(UNICODE.get(c, c) if c != "'" else c for c in t)


def code(t: str) -> str:
    t = re.sub(r"([&%#_$])", r"\\\1", t.replace("\\", r"\textbackslash{}").replace("{", r"\{").replace("}", r"\}"))
    return r"\texttt{" + re.sub(r"(\\_|/|[\[(]|\.(?=\w))", r"\1\\allowbreak{}", t) + "}"


def ref(m, hold) -> str:
    w, n = m.group(1), m.group(2)
    lab = {"T": "tab:", "F": "fig:"}.get(w[0]) or ("app:" if n[0].isalpha() else "sec:")
    labels.add(lab + n)
    return hold(rf"{w}~\ref{{{lab}{n}}}")


labels, defined = set(), set()


# ---- blocks -------------------------------------------------------------------------------------------------
def table(rows, caption, num, main):
    cells = [[c.strip() for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))] for r in rows if not re.fullmatch(r"[|\s:\-]+", r.strip())]
    n = max(len(c) for c in cells); cells = [c + [""] * (n - len(c)) for c in cells]
    vis = [[re.sub(r"[*`$\\]|@@.|\{|\}", "", c) for c in r] for r in cells]
    width = [max(len(r[j]) for r in vis) for j in range(n)]
    star = main and num in WIDE
    limit = (118 if star else 66) if main else 112
    if sum(width) + (0 if main else 2 * n) <= limit:
        spec = "l" * n
    else:
        w = [max(min(x, 90) ** 0.62, 1.6) for x in width]; tot = sum(w)
        spec = "".join(rf"L{{\dimexpr {0.985 * x / tot:.3f}\linewidth-2\tabcolsep}}" for x in w)
    size = (r"\footnotesize\setlength{\tabcolsep}{4.5pt}" if star else r"\footnotesize\setlength{\tabcolsep}{2.5pt}") if main else (r"\footnotesize" if sum(width) > 90 else r"\small")
    shade = lambda r: r"\rowcolor{wmblue!9}" if re.search(r"\((?:Ours|ours)\)", r[0]) and main else ""  # noqa: E731
    body = " \\\\\n".join(shade(r) + " & ".join(inline(c) for c in r) for r in cells[1:])
    top, rules, j = [], [], 0                                         # "Group: column" opens a group that runs to the next one
    while main and any(": " in c for c in cells[0]) and j < n:
        g, k = cells[0][j].partition(": ")[::2], j + 1
        while k < n and g[1] and ": " not in cells[0][k]:
            k += 1
        top.append(rf"\multicolumn{{{k - j}}}{{c}}{{{inline(g[0])}}}" if g[1] else "")
        if g[1]:
            rules.append(rf"\cmidrule(lr){{{j + 1}-{k}}}"); cells[0][j] = g[1]
        j = k
    grp = " & ".join(top) + " \\\\\n" + "".join(rules) + "\n" if rules else ""
    tab = f"\\begin{{tabular}}{{@{{}}{spec}@{{}}}}\n\\toprule\n{grp}" + " & ".join(inline(c) for c in cells[0]) + f" \\\\\n\\midrule\n{body} \\\\\n\\bottomrule\n\\end{{tabular}}"
    if caption is None:
        return f"\\begin{{center}}{size}\n{tab}\n\\end{{center}}"
    env = "table*" if star else "table"
    defined.add("tab:" + num)
    pos = "t" if main else "!ht"
    name = "" if num.isdigit() else f"\\renewcommand{{\\thetable}}{{{num}}}"
    if num.isdigit():
        name = f"\\setcounter{{table}}{{{int(num) - 1}}}"
    if num in LONG:
        head = " & ".join(inline(c) for c in cells[0]) + " \\\\\n\\midrule\n"
        return (f"{{{size}\n{name}\\begin{{longtable}}{{@{{}}{spec}@{{}}}}\n\\caption{{{inline(caption)}}}\\label{{tab:{num}}}\\\\\n\\toprule\n{head}\\endfirsthead\n"
                f"\\toprule\n{head}\\endhead\n\\bottomrule\n\\endfoot\n{body} \\\\\n\\end{{longtable}}}}")
    return f"\\begin{{{env}}}[{pos}]\n{name}\\caption{{{inline(caption)}}}\\label{{tab:{num}}}\n\\centering{size}\n{tab}\n\\end{{{env}}}"


def figure(num, caption):
    src, env = FIGURES[num]
    name = "" if num.isdigit() else f"\\renewcommand{{\\thefigure}}{{{num}}}"
    pos = "t" if num.isdigit() else "!ht"
    if src.endswith(".tex"):
        defined.add("fig:" + num)
        return f"\\begin{{{env}}}[{pos}]\n\\centering\\input{{figures/{src[:-4]}}}\n\\caption{{{inline(caption)}}}\\label{{fig:{num}}}\n\\end{{{env}}}"
    cands = [os.path.join(RESULTS, src)] + sorted(glob.glob(os.path.join(RESULTS, "archive_*", src)), reverse=True)
    path = next((p for p in cands if os.path.exists(p)), None)
    defined.add("fig:" + num)
    if path is None:
        report.append(f"FIGURE  {num}: {src} not found"); return ""
    if "archive_" in path:
        report.append(f"FIGURE  {num}: taken from {os.path.relpath(path, RESULTS)}, the current one is missing")
    f = os.path.basename(src); shutil.copyfile(path, os.path.join(HERE, "figures", f))
    w = r"\linewidth" if num.isdigit() else r"0.8\linewidth"
    return f"\\begin{{{env}}}[{pos}]\n{name}\\centering\\includegraphics[width={w}]{{figures/{f}}}\n\\caption{{{inline(caption)}}}\\label{{fig:{num}}}\n\\end{{{env}}}"


ITEM = re.compile(r"^(\s*)(-|\d+\.) (.*)$")


def items(lines):
    """One list, nested one level, continuation lines joined."""
    out, stack = [], []
    for ln in lines:
        m = ITEM.match(ln)
        if not m:
            out[-1] += " " + ln.strip(); continue
        d, kind = len(m.group(1)), "itemize" if m.group(2) == "-" else "enumerate"
        while stack and d < stack[-1][0]:
            out.append(f"\\end{{{stack.pop()[1]}}}")
        if not stack or d > stack[-1][0]:
            stack.append((d, kind)); out.append(f"\\begin{{{kind}}}")
        out.append("\\item " + m.group(3))
    while stack:
        out.append(f"\\end{{{stack.pop()[1]}}}")
    return "\n".join(o if o.startswith(("\\begin", "\\end")) else "\\item " + inline(o[6:]) for o in out)


SMALL = set("a an and as at but by for from in into nor of on or over per the to under up with what".split())


def title_case(t):
    """ICML headings capitalize content words; words that already carry a capital, a digit or markup stay as they are."""
    out = []
    for i, w in enumerate(t.split(" ")):
        first = i == 0 or out[-1].endswith(":")
        out.append(w if re.search(r"[A-Z0-9$\\`*]", w) or (w.strip(",.") in SMALL and not first) else w[:1].upper() + w[1:])
    return " ".join(out)


def heading(ln):
    lvl = len(ln) - len(ln.lstrip("#")); t = title_case(ln.lstrip("# ").strip())
    cmd = {1: "section", 2: "subsection", 3: "subsubsection"}[lvl]
    m = re.match(r"(?:Appendix )?([A-F]|\d)(\.\d+)?:? (.*)", t) if re.match(r"(?:Appendix [A-F]:|\d(?:\.\d)? |[A-F]\.\d+ )", t) else None
    if not m:
        return f"\\{cmd}*{{{inline(t)}}}"
    n = m.group(1) + (m.group(2) or ""); lab = ("app:" if n[0].isalpha() else "sec:") + n
    defined.add(lab)
    return f"\\{cmd}{{{inline(m.group(3))}}}\\label{{{lab}}}"


def convert(name: str, keys: dict) -> str:
    main = name in MAIN
    s = open(os.path.join(PAPER, name + ".md"), encoding="utf-8").read().replace("\r\n", "\n")
    s = re.sub(r"<!--.*?-->\n?", "", s, flags=re.S)
    if name == "0-abstract":
        s = s[s.index("## Abstract") + 11: s.index("## Keywords")]
    s = cite(placeholders(s, name), keys, name)
    s = re.sub(r"\$\$(.+?)\$\$", lambda m: "\n\n$$" + re.sub(r"\s*\n\s*", " ", m.group(1).strip()) + "$$\n\n", s, flags=re.S)
    blocks, out, cap = re.split(r"\n\s*\n", s.strip()), [], None
    for b in blocks:
        ls = b.strip("\n").split("\n")
        while ls and ls[0].startswith("#"):
            out.append(heading(ls.pop(0)))
        if not ls or not "".join(ls).strip():
            continue
        t = " ".join(x.strip() for x in ls)
        c = re.match(r"\*\*(Table|Figure) ([A-F]\.\d+|\d+)\.\*\*\s*(.*)", t, re.S)
        if t.startswith("$$"):
            x = t.strip("$ "); tag = re.search(r"\\q?quad \\?text\{\(([A-Z]\.\d)\)\}|\\q?quad \(\\mathrm\{([A-Z]\.\d)\}\)", x)
            if tag:
                x = x.replace(tag.group(0), "") + rf"\tag{{{tag.group(1) or tag.group(2)}}}"
            x = mathfix(x)
            out.append(f"\\begin{{equation*}}\n{x}\n\\end{{equation*}}" if tag or len(x) < (75 if main else 10 ** 4) or r"\begin" in x
                       else f"\\begin{{equation*}}\n\\resizebox{{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}}{{!}}{{$\\displaystyle {x}$}}\n\\end{{equation*}}")
        elif c and c.group(1) == "Figure":
            out.append(figure(c.group(2), c.group(3)))
        elif c:
            cap = (c.group(2), c.group(3))
            k = next((i for i, x in enumerate(ls) if x.startswith("|")), None)
            if k is not None:
                out.append(table(ls[k:], " ".join(ls[:k]).split(".** ", 1)[-1], cap[0], main)); cap = None
        elif ls[0].startswith("|"):
            out.append(table(ls, cap[1] if cap else None, cap[0] if cap else "", main)); cap = None
        elif ITEM.match(ls[0]):
            out.append(items(ls))
        else:
            out.append(inline(t) + ("\\nopagebreak" if re.fullmatch(r"\*\*[^*]+\*\*", t) else ""))
    t = "\n\n".join(x for x in out if x) + "\n"
    t = re.sub(r"\n\n(\\begin\{equation\*\})", r"\n\1", t)               # no paragraph break before a display
    return re.sub(r"(\\end\{equation\*\})\n\n(?=[a-z])", r"\1\n", t)       # nor after one that the sentence runs past


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(os.path.join(HERE, "sections"), exist_ok=True); os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    bib = open(BIB, encoding="utf-8").read().replace("\r\n", "\n")
    bib = re.sub(r"[;,.]?\s*[^.;{}]*\b(?:to confirm|[Cc]onfirm against)\b[^.;{}]*\.?(?=\s*\})", "", bib)   # notes to ourselves
    open(os.path.join(HERE, "references.bib"), "w", encoding="utf-8", newline="\n").write(bib)
    keys = load_bib()
    apps = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(PAPER, "appendix-*.md")))
    for name in MAIN + apps:
        t = convert(name, keys)
        if name == "6-conclusion":                       # the unnumbered statements do not count toward the page limit
            i = t.index("\\subsection*{")
            open(os.path.join(HERE, "sections", "statements.tex"), "w", encoding="utf-8", newline="\n").write(t[i:].replace("\\subsection*", "\\section*"))
            t = t[:i]
        open(os.path.join(HERE, "sections", name + ".tex"), "w", encoding="utf-8", newline="\n").write(t)
    missing = sorted(labels - defined)
    if missing:
        report.append("REFS    no target for " + ", ".join(missing))
    open(os.path.join(HERE, "build_report.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(report) + "\n")
    print(f"{len(MAIN + apps)} files; {sum(r.startswith('VALUE') for r in report)} values awaiting a check, "
          f"{sum(r.startswith('DECIDE') for r in report)} open author decisions; missing reference targets: {missing or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
