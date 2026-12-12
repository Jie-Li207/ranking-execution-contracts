"""Audit the difference between an unmodified hnswlib header and its instrumented copy.

Usage: python -I header_diff_check.py <original.h> <instrumented.h> <report.md>

Reads two text files; writes a report; executes nothing from either file.
Checks, over whole lines (whitespace-trimmed):
  1. every line the instrumented copy deletes reappears among its added lines (pure code motion);
  2. every added line that is not a moved line is listed in full for human review (the hooks);
  3. counts per hunk.
Exit status 0 when check 1 holds, 1 otherwise. Check 2 is a human review item, not a pass/fail.
"""
import collections, difflib, hashlib, sys

orig_path, inst_path, report_path = sys.argv[1:4]
a = open(orig_path, encoding="utf-8", newline="").read().splitlines()
b = open(inst_path, encoding="utf-8", newline="").read().splitlines()
sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
removed, added, hunks = [], [], []
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == "equal":
        continue
    hunks.append((tag, i1 + 1, i2, j1 + 1, j2, a[i1:i2], b[j1:j2]))
    removed += [(i + 1, a[i]) for i in range(i1, i2)]
    added += [(j + 1, b[j]) for j in range(j1, j2)]
norm = lambda s: " ".join(s.split())
added_count = collections.Counter(norm(t) for _, t in added if norm(t))
unmoved_removed = []
moved_budget = collections.Counter(added_count)
for ln, t in removed:
    k = norm(t)
    if not k:
        continue
    if moved_budget[k] > 0:
        moved_budget[k] -= 1
    else:
        unmoved_removed.append((ln, t))
removed_count = collections.Counter(norm(t) for _, t in removed if norm(t))
hooks, moved = [], []
budget = collections.Counter(removed_count)
for ln, t in added:
    k = norm(t)
    if not k:
        continue
    if budget[k] > 0:
        budget[k] -= 1
        moved.append((ln, t))
    else:
        hooks.append((ln, t))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ok = not unmoved_removed
lines = [f"# Header diff audit", "",
         f"- original: `{orig_path}` SHA-256 `{sha(orig_path)}` ({len(a)} lines)",
         f"- instrumented: `{inst_path}` SHA-256 `{sha(inst_path)}` ({len(b)} lines)",
         f"- hunks: {len(hunks)}; lines removed: {len(removed)}; lines added: {len(added)}",
         f"- removed lines that do NOT reappear among added lines: **{len(unmoved_removed)}**"
         f" ({'pure code motion plus insertions' if ok else 'REVIEW REQUIRED'})",
         f"- added lines that reappear from removed lines (moved): {len(moved)}",
         f"- added lines that are new (hooks), for human review: {len(hooks)}", ""]
if unmoved_removed:
    lines += ["## Removed lines with no counterpart", ""] + [f"- L{ln}: `{t.strip()}`" for ln, t in unmoved_removed] + [""]
lines += ["## New (hook) lines in the instrumented copy", ""] + [f"- L{ln}: `{t.strip()}`" for ln, t in hooks] + [""]
lines += ["## Hunks", ""]
for tag, i1, i2, j1, j2, ra, rb in hunks:
    lines.append(f"- {tag}: original L{i1}-{i2} ({len(ra)} lines) -> instrumented L{j1}-{j2} ({len(rb)} lines)")
open(report_path, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
print(f"hunks={len(hunks)} removed={len(removed)} added={len(added)} unmoved_removed={len(unmoved_removed)} "
      f"moved={len(moved)} hooks={len(hooks)}")
sys.exit(0 if ok else 1)
