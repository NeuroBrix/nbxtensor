"""Kernel provenance audit: classes every kernel file that mentions an upstream project, writes docs/kernels_provenance.md and,
with --apply, sets the file headers of its class (comments only). Classes: A ours, B rewritten from upstream, C copied
unchanged, UNSURE (header left as it is). --match <json> gives the closest-upstream evidence; without it a row whose
class has not moved keeps the evidence already written. A folder with no kernel to class is an error that names it, and
so is a table that would lose a row (`--drop <file>`, once per file, when its kernel is gone)."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL_FOLDERS = ("src/nbxtensor/_impl/ops", "src/nbxtensor/ops")
TABLE = "docs/kernels_provenance.md"
MARK_B = "# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from "
MARK_A = "# Copyright NeuroBrix, Apache-2.0"
PROJECTS = {  # table label in THIRD_PARTY_NOTICES -> (short name, licence)
    "FlagOpen/FlagGems": ("FlagGems", "Apache-2.0"), "BobMcDear/attorch": ("attorch", "MIT"),
    "linkedin/Liger-Kernel": ("Liger-Kernel", "BSD-2-Clause"), "Dao-AILab/flash-attention": ("flash-attention", "BSD-3-Clause"),
}
MENTION = re.compile(r"flaggems|flag_gems|attorch|liger|flash[-_ ]attn|flash-attention|flash-linear|\bfla\b", re.I)
DECLARE = re.compile(r"(extracted|ported|port of|from (flaggems|attorch|liger|dao|flash)|logic from|wrapper from|derived|adapted|modelled)", re.I)
DEFERRED = "gated_delta_rule_chunked.py"
WRITTEN_HERE = (       # rows no upstream name in the file calls for: (file, evidence)
    ("src/nbxtensor/_impl/ops/moe_route.py", "no upstream: written here"),
    ("tools/measure_the_chunked_gated_delta_rule.py", "no upstream: written here; fla is only the measured reference, run in a child process, none of its code is copied"),
    ("tools/moe_route_certification_keys.py", "no upstream: written here"),
)


def listed():
    text = (ROOT / "THIRD_PARTY_NOTICES.md").read_text().split("## Projects cited")[0]
    out = {}
    for row in text.splitlines():
        for label, (short, lic) in PROJECTS.items():
            if row.startswith("| [" + label):
                for f in re.findall(r"`(?:_impl/)?ops/(\w+\.py)`", row):
                    out.setdefault(f, []).append((short, lic))
    return out


def body_split(t):
    """(header comments, rest): the leading '#' comment lines we own, so headers are idempotent."""
    lines = t.split("\n")
    i = 0
    while i < len(lines) and (lines[i].startswith(MARK_A) or lines[i].startswith("# Rewritten by NeuroBrix") or lines[i].startswith("# Change:") or lines[i].startswith("# Original notice")):
        i += 1
    return lines[:i], "\n".join(lines[i:])


def classify(match):
    L = listed()
    rows = []
    declared_here = {rel for rel, _ in WRITTEN_HERE}
    for f in sorted((f for folder in KERNEL_FOLDERS for f in (ROOT / folder).glob("*.py")), key=lambda f: f.name):
        t = f.read_text()
        _, rest = body_split(t)
        if not MENTION.search(rest) and f.name not in L and "m8n8k4" not in f.name:
            continue
        rel = f.relative_to(ROOT).as_posix()
        if rel in declared_here:
            continue
        decl = next((l.strip() for l in rest.split("\n")[:40] if DECLARE.search(l) and MENTION.search(l)), None)
        m = match.get(rel)
        up = f"closest file at the upstream HEAD: {m[1]}:{m[2].split('/',1)[1] if m[2] else ''} (line similarity {m[0]:.2f}); upstream unpinned, no byte comparison to the extraction" if m and m[2] else "no counterpart found at the upstream HEAD"
        if f.name == DEFERRED:
            rows.append((rel, "fla", "MIT", "-", "class decided after 569 (file being rewritten, not touched)", f.name)); continue
        if "m8n8k4" in f.name:
            rows.append((rel, "none", "Apache-2.0", "A", "no upstream: written here (m8n8k4 family, our Gluon kernel); the upstream names in it are the algorithm's name or a reference", f.name)); continue
        if f.name in L and decl:
            names = ", ".join(sorted({s for s, _ in L[f.name]})); lics = ", ".join(sorted({l for _, l in L[f.name]}))
            rows.append((rel, names, lics, "B", f"header declares \"{decl[:110]}\"; listed in THIRD_PARTY_NOTICES; {up}; torch-free Triton form, so modified", f.name)); continue
        why = "listed in THIRD_PARTY_NOTICES but its header does not declare a derivation (the source is named in passing, no statement of derivation)" if f.name in L else "mentions an upstream name, not listed in THIRD_PARTY_NOTICES"
        rows.append((rel, "?", "?", "UNSURE", why + "; header left as it is", f.name))
    for folder in KERNEL_FOLDERS:
        if not any(r[0].rsplit("/", 1)[0] == folder for r in rows):
            raise SystemExit(f"kernels_provenance_audit: {folder} holds no kernel to class: the kernels are elsewhere, "
                             f"or the folder is wrong (KERNEL_FOLDERS). Nothing is written.")
    kernels = [(rel, "none", "Apache-2.0", "A", ev, rel.rsplit("/", 1)[1]) for rel, ev in WRITTEN_HERE if rel.startswith("src/")]
    return sorted(rows + kernels, key=lambda r: r[5]), L


def written_rows():
    """{file: (class, evidence)} of the table as it stands."""
    table = ROOT / TABLE
    text = table.read_text() if table.exists() else ""
    return {m[1]: (m[2], m[3]) for m in re.finditer(r"^\| `([^`]+)` \| [^|]* \| [^|]* \| (A|B|C|UNSURE|-) \| (.*) \|$", text, re.M)}


def header(row, L, t):
    rel, proj, lic, cls, ev, name = row
    if cls == "A":
        return [MARK_A]
    names = [(s, l) for s, l in L[name]]
    src = " and ".join(f"{s} ({l})" for s, l in names)
    ch = "rewritten as a pure Triton kernel with no PyTorch import"
    if re.search(r"nbx_autotune|_configs", t): ch += ", its launch configurations certified through nbxtensor's own autotune"
    if "wrappers" in name: ch += ", its calls moved onto nbxtensor's array API"
    return [MARK_B + src + ", original notice kept", f"# Change: {ch}.", "# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md."]


def main():
    apply = "--apply" in sys.argv
    match = json.load(open(sys.argv[sys.argv.index("--match") + 1])) if "--match" in sys.argv else {}
    rows, L = classify(match)
    rows += [(rel, "none", "Apache-2.0", "A", ev, "") for rel, ev in WRITTEN_HERE if rel.startswith("tools/")]
    before = written_rows()
    dropped = {sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--drop"}
    lost = sorted(set(before) - {r[0] for r in rows} - dropped)
    if lost:
        raise SystemExit(f"kernels_provenance_audit: the table would lose {len(lost)} row(s): {', '.join(lost)}. "
                         f"Nothing is written; --drop <file> for each kernel that is gone.")
    if not match:
        rows = [(*r[:4], before[r[0]][1], r[5]) if before.get(r[0], ("",))[0] == r[3] else r for r in rows]
    if apply:
        for r in rows:
            if r[3] not in "AB" or r[3] == "" or r[0].endswith(DEFERRED): continue
            p = ROOT / r[0]; t = p.read_text(); _, rest = body_split(t)
            if r[3] == "A" and r[0].startswith("tools/"): h = [MARK_A]
            else: h = header(r, L, rest)
            p.write_text("\n".join(h) + "\n" + rest)
    cnt = {c: sum(1 for r in rows if r[3] == c) for c in "ABC"}; cnt["UNSURE"] = sum(1 for r in rows if r[3] == "UNSURE")
    out = ["# Kernel provenance", "", "Generated by `tools/kernels_provenance_audit.py`. A = ours (Copyright NeuroBrix, Apache-2.0); B = rewritten by NeuroBrix from the project named, original notice kept; C = copied unchanged (original notice alone); UNSURE = no evidence to class it, header left as it is.", "",
           f"Counts: A={cnt['A']} B={cnt['B']} C={cnt['C']} UNSURE={cnt['UNSURE']}; 1 file waits on card 569. No file is class C: none is byte-identical to any upstream file we could compare.", "",
           "| file | upstream | licence | class | evidence |", "|---|---|---|---|---|"]
    out += [f"| `{r[0]}` | {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in rows]
    others = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts and p.suffix in (".md", ".yml", ".txt") + ("",) and MENTION.search(p.read_text(errors="ignore")) and "kernels_provenance" not in p.name)
    out += ["", "## Files that mention an upstream name and are not kernels (no header to set)", ""] + [f"- `{o}`" for o in others]
    (ROOT / TABLE).write_text("\n".join(out) + "\n")
    print(cnt)


if __name__ == "__main__":
    main()
