"""Two-way CLI synchronization between Git-tracked `report/` and Overleaf Free Tier.

Uses `pyoverleaf` with a session cookie from `OVERLEAF_COOKIE` (loaded from environment
or git-ignored `.env`) or `--from-browser`, so no paid Overleaf Git Bridge is required.

Usage:
    python report/sync_overleaf.py status
    python report/sync_overleaf.py pull [--dry-run]
    python report/sync_overleaf.py push [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
from http.cookies import SimpleCookie
import io
import os
import pathlib
import sys
import zipfile

DEFAULT_PROJECT_ID = "6b212397c3b1694d967971d5"

# Files synced between Git `report/` and the Overleaf project root.
SYNC_PATHS: tuple[str, ...] = (
    "main.tex",
    "references.bib",
    "neurips_2026.sty",
    "checklist.tex",
    "figures/fig1_discrim.pdf",
    "figures/fig2_rl_mt3.pdf",
)


def load_dotenv(repo_root: pathlib.Path) -> None:
    for candidate in (repo_root / ".env", pathlib.Path.cwd() / ".env"):
        if not candidate.is_file():
            continue
        for raw in candidate.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def parse_cookie_header(cookie_str: str) -> dict[str, str]:
    sc = SimpleCookie()
    sc.load(cookie_str)
    out = {k: morsel.value for k, morsel in sc.items()}
    if not out and "=" in cookie_str:
        for part in cookie_str.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def connect_api(from_browser: bool):
    try:
        import pyoverleaf
    except ImportError as exc:
        raise SystemExit(
            "Missing `pyoverleaf`. Install it in a virtual environment:\n"
            "  python -m venv .venv && .venv/bin/pip install pyoverleaf"
        ) from exc

    api = pyoverleaf.Api()
    cookie_env = os.environ.get("OVERLEAF_COOKIE", "").strip()
    if cookie_env and not from_browser:
        cookies = parse_cookie_header(cookie_env)
        if not cookies:
            raise SystemExit("OVERLEAF_COOKIE was set, but no key=value pairs could be parsed.")
        api.login_from_cookies(cookies)
        return api
    if from_browser:
        api.login_from_browser()
        return api
    raise SystemExit(
        "No Overleaf credentials configured.\n"
        "Set OVERLEAF_COOKIE=\"overleaf_session2=...\" in a git-ignored `.env` file, "
        "or pass `--from-browser`."
    )


def normalize_bytes(rel_path: str, data: bytes) -> bytes:
    if rel_path.endswith((".tex", ".bib", ".sty", ".cls", ".md")):
        return data.replace(b"\r\n", b"\n")
    return data


def sha256_short(rel_path: str, data: bytes) -> str:
    return hashlib.sha256(normalize_bytes(rel_path, data)).hexdigest()[:12]


def fetch_remote_zip_files(api, project_id: str) -> dict[str, bytes]:
    raw_zip = api.download_project(project_id)
    if not raw_zip:
        raise RuntimeError(f"Empty ZIP returned by Overleaf for project {project_id}")
    files: dict[str, bytes] = {}
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename.replace("\\", "/").lstrip("/")
            files[rel] = zf.read(info.filename)
    return files


def cmd_status(api, project_id: str, report_dir: pathlib.Path) -> int:
    remote_files = fetch_remote_zip_files(api, project_id)
    all_keys = sorted(set(SYNC_PATHS) | set(remote_files.keys()))
    diffs = 0
    print(f"Overleaf project: {project_id} <-> {report_dir}")
    for rel in all_keys:
        loc_p = report_dir / rel
        has_loc = loc_p.is_file()
        has_rem = rel in remote_files
        if has_loc and has_rem:
            h_loc = sha256_short(rel, loc_p.read_bytes())
            h_rem = sha256_short(rel, remote_files[rel])
            if h_loc == h_rem:
                print(f"  [IN_SYNC]     {rel} ({h_loc})")
            else:
                print(f"  [MODIFIED]    {rel} (local={h_loc} vs remote={h_rem})")
                diffs += 1
        elif has_loc:
            h_loc = sha256_short(rel, loc_p.read_bytes())
            print(f"  [LOCAL_ONLY]  {rel} ({h_loc})")
            diffs += 1
        else:
            h_rem = sha256_short(rel, remote_files[rel])
            tag = "REMOTE_ONLY" if rel in SYNC_PATHS else "REMOTE_EXTRA"
            print(f"  [{tag:11s}] {rel} ({h_rem})")
            if rel in SYNC_PATHS:
                diffs += 1
    print(f"Tracked differences: {diffs}")
    return 0


def cmd_pull(api, project_id: str, report_dir: pathlib.Path, dry_run: bool) -> int:
    remote_files = fetch_remote_zip_files(api, project_id)
    updated = 0
    for rel in SYNC_PATHS:
        if rel not in remote_files:
            continue
        rem_bytes = normalize_bytes(rel, remote_files[rel])
        loc_p = report_dir / rel
        if loc_p.is_file() and sha256_short(rel, loc_p.read_bytes()) == sha256_short(rel, rem_bytes):
            continue
        updated += 1
        action = "WOULD_PULL" if dry_run else "PULLED"
        print(f"  [{action}] {rel} ({len(rem_bytes):,} bytes)")
        if not dry_run:
            loc_p.parent.mkdir(parents=True, exist_ok=True)
            loc_p.write_bytes(rem_bytes)
    print(f"Pull complete ({updated} file(s) {'would update' if dry_run else 'updated'}). Run `git diff` to inspect.")
    return 0


def ensure_remote_folder(api, project_id: str, root_folder, rel_dir: str) -> str:
    if not rel_dir or rel_dir == ".":
        return root_folder.id
    cur = root_folder
    for part in rel_dir.replace("\\", "/").split("/"):
        found = next((c for c in cur.children if getattr(c, "type", "") == "folder" and c.name == part), None)
        if found is None:
            found = api.project_create_folder(project_id, cur.id, part)
            cur.children.append(found)
        cur = found
    return cur.id


def cmd_push(api, project_id: str, report_dir: pathlib.Path, dry_run: bool) -> int:
    remote_files = fetch_remote_zip_files(api, project_id)
    root_folder = api.project_get_files(project_id) if not dry_run else None
    pushed = 0
    for rel in SYNC_PATHS:
        loc_p = report_dir / rel
        if not loc_p.is_file():
            continue
        payload = normalize_bytes(rel, loc_p.read_bytes())
        if rel in remote_files and sha256_short(rel, remote_files[rel]) == sha256_short(rel, payload):
            print(f"  [UNCHANGED]  {rel}")
            continue
        pushed += 1
        action = "WOULD_PUSH" if dry_run else "PUSHED"
        print(f"  [{action:10s}] {rel} ({len(payload):,} bytes)")
        if not dry_run:
            rel_posix = pathlib.PurePosixPath(rel)
            folder_id = ensure_remote_folder(api, project_id, root_folder, str(rel_posix.parent))
            api.project_upload_file(project_id, folder_id, rel_posix.name, payload)
    print(f"Push complete ({pushed} file(s) {'would upload' if dry_run else 'uploaded'}).")
    return 0


def main(argv: list[str] | None = None) -> int:
    report_dir = pathlib.Path(__file__).resolve().parent
    load_dotenv(report_dir.parent)

    ap = argparse.ArgumentParser(description="Two-way Overleaf Free Tier <-> Git report/ sync.")
    ap.add_argument("command", choices=["status", "pull", "push"])
    ap.add_argument(
        "--project-id",
        default=os.environ.get("OVERLEAF_PROJECT_ID", DEFAULT_PROJECT_ID),
        help=f"Overleaf project ID (default: {DEFAULT_PROJECT_ID})",
    )
    ap.add_argument("--from-browser", action="store_true", help="Read Overleaf cookies via browser_cookie3")
    ap.add_argument("--dry-run", action="store_true", help="Preview pull/push changes without writing")
    args = ap.parse_args(argv)

    api = connect_api(from_browser=args.from_browser)
    if args.command == "status":
        return cmd_status(api, args.project_id, report_dir)
    if args.command == "pull":
        return cmd_pull(api, args.project_id, report_dir, dry_run=args.dry_run)
    return cmd_push(api, args.project_id, report_dir, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
