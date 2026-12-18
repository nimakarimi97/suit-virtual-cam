"""Deterministic PR review bot: diff summary, risk flags, test/benchmark report.

Run by .github/workflows/pr-review.yml on every pull request. It does not use
any external AI service or API key: it classifies changed files, flags risky
areas (workflows, packaging, vision pipeline, binaries, source changes without
tests), and renders one Markdown comment that the workflow upserts on the PR.

Usage:
    python tools/pr_review_bot.py --base origin/master --head HEAD \
        --tests-status success --benchmark-file benchmark.txt --out report.md
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

MARKER = "<!-- suit-virtual-cam-pr-review-bot -->"

CATEGORIES = (
    ("Vision pipeline", ("src/vision_pipeline.py", "src/compositing.py", "src/filters.py")),
    ("CLI / app shell", ("src/suit_cam.py",)),
    ("Garment assets", ("assets/",)),
    ("Tests", ("tests/",)),
    ("CI/CD & workflows", (".github/",)),
    ("Windows packaging", ("packaging/",)),
    ("Docs", ("docs/", "README.md", "LICENSE")),
    ("Tools", ("tools/",)),
    ("macOS app", ("macos-app/",)),
)

BINARY_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".exe", ".dll", ".task")


def classify(path: str) -> str:
    for name, prefixes in CATEGORIES:
        if any(path == p or path.startswith(p) for p in prefixes):
            return name
    return "Other"


def risk_flags(changed: list[str]) -> list[str]:
    """Human-review flags for a changed-file list. Pure and unit-tested."""
    flags: list[str] = []
    if any(p.startswith(".github/workflows/") for p in changed):
        flags.append("⚠️ **Workflow change** — verify permissions/triggers; "
                     "a broken workflow can block every PR or leak tokens.")
    if any(p.startswith("packaging/") for p in changed):
        flags.append("⚠️ **Packaging change** — verify the installer stays per-user "
                     "(no admin) and the portable ZIP still builds.")
    if any(p in ("src/vision_pipeline.py", "src/compositing.py") for p in changed):
        flags.append("👋 **Hands/arms path touched** — check hand occlusion, sleeve "
                     "alignment and matte edges manually (see docs/BENCHMARKS.md checklist).")
    src_changed = [p for p in changed if p.startswith("src/") and p.endswith(".py")]
    tests_changed = [p for p in changed if p.startswith("tests/")]
    if src_changed and not tests_changed:
        flags.append("🧪 **Source changed without tests** — add or update a test, "
                     "or explain in the PR why none is needed.")
    binaries = [p for p in changed if p.lower().endswith(BINARY_SUFFIXES)]
    if binaries:
        flags.append(f"🖼️ **Binary files changed** ({', '.join(binaries)}) — "
                     "confirm source/license and that the size is intentional.")
    if any(p == "requirements.txt" for p in changed):
        flags.append("📦 **Dependencies changed** — check licenses "
                     "(docs/THIRD_PARTY_LICENSES.md) and Windows installability.")
    if len(changed) > 25:
        flags.append(f"📏 **Large PR** ({len(changed)} files) — consider splitting "
                     "for reviewability.")
    return flags


def changed_files(base: str, head: str) -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...{head}"],
        capture_output=True, text=True, check=True,
    )
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def render_report(changed: list[str], tests_status: str, benchmark: str = "") -> str:
    by_category: dict[str, list[str]] = {}
    for path in changed:
        by_category.setdefault(classify(path), []).append(path)

    status_icon = {"success": "✅", "failure": "❌"}.get(tests_status, "⚠️")
    lines = [
        MARKER,
        "## 🤖 PR review bot",
        "",
        f"{status_icon} **Unit tests:** {tests_status} · "
        f"**Files changed:** {len(changed)}",
        "",
        "### Changes by area",
    ]
    if by_category:
        for name in sorted(by_category):
            files = ", ".join(f"`{p}`" for p in sorted(by_category[name]))
            lines.append(f"- **{name}** ({len(by_category[name])}): {files}")
    else:
        lines.append("- No file changes detected.")
    lines += ["", "### Review flags"]
    flags = risk_flags(changed)
    lines += flags if flags else ["- None. Still give hands/arms and edges a visual check."]
    if benchmark.strip():
        lines += ["", "### Synthetic benchmark (CI runner, inference excluded)",
                  "", "```", benchmark.strip()[-3000:], "```"]
    lines += [
        "",
        "### Manual checklist before merge",
        "- [ ] Hands/fingers always in front of garment (wave, point, fist, overlap)",
        "- [ ] Sleeves/cuffs follow arms (down, raised, crossed, reaching)",
        "- [ ] No halos at hair/jaw/neck/fingers; garment fades, never pops",
        "- [ ] Teams / Meet / Zoom camera selectable (when virtual-cam code changed)",
        "",
        "_Deterministic bot — no AI service, no API key. "
        "Logic: `tools/pr_review_bot.py`, workflow: `.github/workflows/pr-review.yml`._",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="origin/master")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--tests-status", default="unknown")
    parser.add_argument("--benchmark-file", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("pr-review-report.md"))
    args = parser.parse_args()

    try:
        changed = changed_files(args.base, args.head)
    except subprocess.CalledProcessError as exc:
        print(f"git diff failed: {exc.stderr}", file=sys.stderr)
        changed = []
    benchmark = ""
    if args.benchmark_file and args.benchmark_file.exists():
        benchmark = args.benchmark_file.read_text(encoding="utf-8", errors="replace")
    args.out.write_text(render_report(changed, args.tests_status, benchmark), encoding="utf-8")
    print(f"Wrote {args.out} ({len(changed)} changed files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
