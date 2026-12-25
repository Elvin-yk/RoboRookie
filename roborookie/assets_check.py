"""Canonical asset manifest verifier and resilient HF fallback downloader for RoboRookie.

Zero Isaac Sim / PyTorch / third-party dependencies so it can fail-fast BEFORE
launching Isaac Sim (~30s startup) as well as inside `scripts/init_assets.sh`
and `DomesticSceneBuilder.__init__()`.

Fixes Issue #8: prevents silent partial downloads (e.g. Hugging Face / hf-mirror
HTTP 429 silently returning an incomplete `snapshot_download` directory) from
silently degrading foam_parcel (`K -> 0` false SUCCESS) or valet_tokens (missing clutter items).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

MANIFEST_PATH = Path(__file__).resolve().parent / "assets_manifest.json"
DEFAULT_HF_REPO = "Elvinky/RoboRookie-Assets"
DEFAULT_HF_REVISION = "6def7bd1fc47ec696ac007d1c77610dd1880b21f"


def resolve_assets_dir(explicit: str | Path | None = None) -> Path:
    """Resolve RoboRookie v2 assets directory cleanly across machines."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_dir = os.environ.get("ROBOROOKIE_ASSETS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    repo_assets = Path(__file__).resolve().parent.parent / "assets"
    if (repo_assets / "custom_usd").exists():
        return repo_assets
    return repo_assets


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict:
    """Load the canonical asset manifest bundled in the repository."""
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@dataclass
class AssetCheckReport:
    assets_dir: Path
    total_expected: int
    missing: list[tuple[str, int]] = field(default_factory=list)
    size_mismatched: list[tuple[str, int, int]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing and not self.size_mismatched

    def missing_by_group(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for rel, _ in self.missing:
            top = rel.split("/", 1)[0]
            groups.setdefault(top, []).append(rel)
        return groups

    def missing_simready_assets(self) -> list[str]:
        names = {
            rel.split("/")[1]
            for rel, _ in self.missing
            if rel.startswith("simready/") and len(rel.split("/")) >= 2
        }
        return sorted(names)

    def format_error(self) -> str:
        lines = [
            f"RoboRookie assets at {self.assets_dir} are incomplete "
            f"(missing {len(self.missing)}/{self.total_expected} files"
            + (f", {len(self.size_mismatched)} size-mismatched" if self.size_mismatched else "")
            + ").",
        ]
        by_group = self.missing_by_group()
        for grp, paths in sorted(by_group.items()):
            sample = ", ".join(paths[:4])
            more = f" (+{len(paths) - 4} more)" if len(paths) > 4 else ""
            lines.append(f"  - {grp}: {len(paths)} missing ({sample}{more})")
        sr_missing = self.missing_simready_assets()
        if sr_missing:
            sample = ", ".join(sr_missing[:8])
            more = f" (+{len(sr_missing) - 8} more)" if len(sr_missing) > 8 else ""
            lines.append(f"  - Incomplete SimReady assets ({len(sr_missing)}): {sample}{more}")
        if self.size_mismatched:
            sample = ", ".join(f"{r} (got {g}B, expected {e}B)" for r, g, e in self.size_mismatched[:4])
            more = f" (+{len(self.size_mismatched) - 4} more)" if len(self.size_mismatched) > 4 else ""
            lines.append(f"  - Truncated/size-mismatched files: {sample}{more}")
        lines.append(
            f"Repair by running:\n"
            f"  bash scripts/init_assets.sh --dir \"{self.assets_dir}\"\n"
            f"Or repair missing files directly via HTTP fallback:\n"
            f"  python3 -m roborookie.assets_check --dir \"{self.assets_dir}\" --repair\n"
            f"  (prepend HF_ENDPOINT=https://hf-mirror.com if needed)"
        )
        return "\n".join(lines)


def verify_assets(
    assets_dir: str | Path | None = None,
    *,
    strict_size: bool = False,
    manifest_path: Path = MANIFEST_PATH,
) -> AssetCheckReport:
    """Verify every canonical asset file exists (and optionally matches exact byte size)."""
    root = resolve_assets_dir(assets_dir)
    manifest = load_manifest(manifest_path)
    entries: list[list] = manifest["files"]
    report = AssetCheckReport(assets_dir=root, total_expected=len(entries))

    for rel, expected_size in entries:
        p = root / rel
        if not p.is_file():
            report.missing.append((rel, int(expected_size)))
            continue
        actual_size = p.stat().st_size
        if actual_size <= 0:
            report.missing.append((rel, int(expected_size)))
        elif strict_size and actual_size != int(expected_size):
            report.size_mismatched.append((rel, actual_size, int(expected_size)))

    return report


_RUNTIME_VERIFIED_ROOTS: set[Path] = set()


def require_assets_ready(
    assets_dir: str | Path | None = None,
    *,
    strict_size: bool = False,
    force: bool = False,
) -> AssetCheckReport:
    """Fail fast with `FileNotFoundError` if any required RoboRookie asset is missing."""
    root = resolve_assets_dir(assets_dir)
    if not force and not strict_size and root in _RUNTIME_VERIFIED_ROOTS:
        return AssetCheckReport(assets_dir=root, total_expected=0)
    report = verify_assets(root, strict_size=strict_size)
    if not report.ok:
        raise FileNotFoundError(report.format_error())
    if not strict_size:
        _RUNTIME_VERIFIED_ROOTS.add(root)
    return report


def repair_missing_assets(
    assets_dir: str | Path | None = None,
    *,
    endpoint: str | None = None,
    repo_id: str | None = None,
    revision: str | None = None,
    strict_size: bool = True,
    workers: int = 6,
    manifest_path: Path = MANIFEST_PATH,
) -> AssetCheckReport:
    """Download missing or size-mismatched files directly from HF `/resolve/<rev>/`.

    Bypasses `/api/datasets/.../revision/...` endpoints that frequently return
    HTTP 429 on mirror hosts (causing `snapshot_download` to return partial dirs).
    Uses atomic `.part` writes + exponential backoff retries.
    """
    root = resolve_assets_dir(assets_dir)
    manifest = load_manifest(manifest_path)
    repo = repo_id or os.environ.get("HF_REPO_ID") or manifest.get("repo") or DEFAULT_HF_REPO
    rev = revision or os.environ.get("HF_REVISION") or manifest.get("revision") or DEFAULT_HF_REVISION
    base_host = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    base_url = f"{base_host}/datasets/{repo}/resolve/{rev}"

    report = verify_assets(root, strict_size=strict_size, manifest_path=manifest_path)
    if report.ok:
        print(f"[assets_check] All {report.total_expected} canonical assets already intact at {root}.", flush=True)
        return report

    todo: list[tuple[str, int]] = list(report.missing) + [(rel, exp) for rel, _, exp in report.size_mismatched]
    total_mb = sum(sz for _, sz in todo) / 1e6
    print(
        f"[assets_check] Downloading {len(todo)} missing/incomplete files ({total_mb:.1f} MB) "
        f"from {base_url} ...",
        flush=True,
    )

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    headers = {"User-Agent": "RoboRookie-AssetRepair/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def _download_one(item: tuple[str, int]) -> tuple[str, bool, str]:
        rel, expected_size = item
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        url = f"{base_url}/{urllib.parse.quote(rel, safe='/')}"
        last_err = ""
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    with open(part, "wb") as f:
                        while True:
                            chunk = resp.read(262144)
                            if not chunk:
                                break
                            f.write(chunk)
                actual = part.stat().st_size
                if actual <= 0 or (strict_size and actual != expected_size):
                    last_err = f"size mismatch got={actual} expected={expected_size}"
                    part.unlink(missing_ok=True)
                    time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                    continue
                os.replace(part, dst)
                return rel, True, ""
            except urllib.error.HTTPError as e:
                last_err = f"HTTP {e.code}"
                part.unlink(missing_ok=True)
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(min(30.0, 2.0 * (2 ** attempt)))
                    continue
                return rel, False, last_err
            except Exception as e:
                last_err = str(e)
                part.unlink(missing_ok=True)
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
        return rel, False, last_err

    t0 = time.time()
    done = 0
    failures: list[tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for rel, ok, err in ex.map(_download_one, todo):
            done += 1
            if not ok:
                failures.append((rel, err))
                print(f"[assets_check] FAILED {rel}: {err}", file=sys.stderr, flush=True)
            if done % 50 == 0 or done == len(todo):
                print(
                    f"[assets_check] Progress {done}/{len(todo)} "
                    f"(failed={len(failures)}, {time.time() - t0:.1f}s)",
                    flush=True,
                )

    final_report = verify_assets(root, strict_size=strict_size, manifest_path=manifest_path)
    if failures and not final_report.ok:
        print(f"[assets_check] {len(failures)} file downloads failed.", file=sys.stderr, flush=True)
    return final_report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify or repair RoboRookie canonical assets.")
    p.add_argument("--dir", default="", help="Assets directory (defaults to ROBOROOKIE_ASSETS_DIR or ./assets).")
    p.add_argument("--strict-size", action="store_true", help="Also verify exact byte sizes against manifest.")
    p.add_argument("--repair", action="store_true", help="Download missing/incomplete files directly via HF /resolve/.")
    p.add_argument("--endpoint", default="", help="Override HF_ENDPOINT (e.g. https://hf-mirror.com).")
    p.add_argument("--repo", default="", help=f"Override HF repo id (default {DEFAULT_HF_REPO}).")
    p.add_argument("--revision", default="", help=f"Override HF revision (default {DEFAULT_HF_REVISION}).")
    p.add_argument("--workers", type=int, default=6, help="Concurrent download workers for --repair.")
    args = p.parse_args(argv)

    assets_dir = resolve_assets_dir(args.dir or None)
    if args.repair:
        report = repair_missing_assets(
            assets_dir,
            endpoint=args.endpoint or None,
            repo_id=args.repo or None,
            revision=args.revision or None,
            strict_size=args.strict_size,
            workers=args.workers,
        )
    else:
        report = verify_assets(assets_dir, strict_size=args.strict_size)

    if report.ok:
        print(
            f"[assets_check] OK: {report.total_expected}/{report.total_expected} canonical assets verified at {report.assets_dir}"
        )
        return 0
    print(f"[assets_check] ERROR: {report.format_error()}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
