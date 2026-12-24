"""Binary hygiene, Mach-O signature, NEON opcode, and path-leak checks for rdrobust-silicon."""

from __future__ import annotations

import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM64_BIN = REPO_ROOT / "dist" / "rdrobust_arm64"
MAX_BINARY_BYTES = 65536

# Constructed dynamically so this test file itself never triggers the leak scanner.
LEAK_PATTERN = re.compile(
    r"/" + r"Users/[A-Za-z0-9_.-]+|" + r"/" + r"Volumes/[A-Za-z0-9_.-]+"
)

TEXT_SUFFIXES = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".txt", ".yml", ".yaml"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", "build", "dist"}


def test_binary_exists_and_size_budget() -> None:
    assert ARM64_BIN.exists(), f"Missing ARM64 binary: {ARM64_BIN}"
    size = ARM64_BIN.stat().st_size
    assert 0 < size <= MAX_BINARY_BYTES, f"Binary size {size} exceeds {MAX_BINARY_BYTES} B budget"


def test_zero_undefined_symbols() -> None:
    proc = subprocess.run(
        ["nm", "-u", str(ARM64_BIN)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "", f"Unexpected external symbols:\n{proc.stdout}"


def test_valid_adhoc_codesign() -> None:
    proc = subprocess.run(
        ["codesign", "-vvv", str(ARM64_BIN)],
        capture_output=True,
        text=True,
        check=True,
    )
    combined = proc.stdout + proc.stderr
    assert "valid on disk" in combined, f"codesign check failed:\n{combined}"


def test_neon_opcodes_and_direct_syscalls_present() -> None:
    dis = subprocess.check_output(["otool", "-tvj", str(ARM64_BIN)], text=True)
    lines = [ln for ln in dis.splitlines() if "\t" in ln]
    assert len(lines) > 100, "Disassembly unexpectedly short"

    # Must use genuine 128-bit NEON 2xFP64 SIMD and direct XNU traps
    assert "fmla.2d" in dis, "Missing NEON fmla.2d opcodes"
    assert "faddp" in dis, "Missing NEON faddp horizontal reduction"
    assert "fmax.2d" in dis, "Missing branchless NEON fmax.2d kernel opcodes"
    assert "svc\t#0x80" in dis or "svc #0x80" in dis, "Missing direct XNU svc #0x80 syscall"
    assert "cntvct_el0" in dis.lower(), "Missing monotonic cntvct_el0 hardware timer"

    # Critical ARM64 guardrail: zero `mov x*, sp` in prologue (XZR=31 aliasing trap)
    prologue = "\n".join(lines[:30])
    assert not re.search(r"\bmov\s+x\d+,\s*sp\b", prologue), (
        f"Forbidden `mov x*, sp` detected in prologue:\n{prologue}"
    )
    assert not re.search(r"\bmov\s+x\d+,\s*sp\b", dis), (
        "Forbidden `mov x*, sp` detected in disassembly (use movz reg, #0)"
    )


def test_no_github_workflows() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    assert not wf_dir.exists(), f"Billable/forbidden .github/workflows exists: {wf_dir}"


def test_no_local_path_leaks_in_repo() -> None:
    offenders: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        rel = path.relative_to(REPO_ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if LEAK_PATTERN.search(line):
                offenders.append(f"{rel}:{lineno}: {line.strip()[:120]}")
    assert not offenders, "Local filesystem path leak(s) found:\n" + "\n".join(offenders)
