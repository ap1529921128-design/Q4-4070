"""Keep Cargo, README and the dated changelog in sync. Requires Python 3.11+."""
import argparse
from datetime import date
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib


ROOT = Path(__file__).resolve().parents[1]
FILES = ("Cargo.toml", "Cargo.lock", "README.md", "CHANGELOG.md")
NUMBER = r"(?:0|[1-9][0-9]*)"
VERSION = rf"{NUMBER}\.{NUMBER}\.{NUMBER}"


def increments(version):
    major, minor, patch = map(int, version.split("."))
    return {
        "patch": f"{major}.{minor}.{patch + 1}",
        "minor": f"{major}.{minor + 1}.0",
        "major": f"{major + 1}.0.0",
    }


def entries(changelog):
    sections = re.split(r"(?m)^## ", changelog)[1:]
    if not sections:
        raise ValueError("CHANGELOG.md needs a version and date")
    result = []
    for section in sections:
        heading, _, body = section.partition("\n")
        match = re.fullmatch(rf"({VERSION}) - (\d{{4}}-\d{{2}}-\d{{2}})", heading)
        if not match or not re.search(r"(?m)^- \S", body):
            raise ValueError(f"Expected a dated version and change bullets at {heading!r}")
        version, stamp = match.groups()
        result.append((version, date.fromisoformat(stamp), body.strip()))
    for newer, older in zip(result, result[1:]):
        if newer[0] not in increments(older[0]).values() or newer[1] < older[1]:
            raise ValueError(f"Invalid version or date after {older[0]}")
    return result


def verify(files):
    package = tomllib.loads(files["Cargo.toml"])["package"]
    version = package["version"]
    if package["name"] != "q4-4070" or not re.fullmatch(VERSION, version):
        raise ValueError("Expected q4-4070 with a MAJOR.MINOR.PATCH version")
    locked = tomllib.loads(files["Cargo.lock"])["package"]
    if [item["version"] for item in locked if item["name"] == package["name"]] != [version]:
        raise ValueError("Cargo.lock does not match Cargo.toml")
    if files["README.md"].splitlines()[0] != f"# Q4-4070 v{version}":
        raise ValueError("README.md title does not match Cargo.toml")
    history = entries(files["CHANGELOG.md"])
    if history[0][0] != version:
        raise ValueError("Latest CHANGELOG.md version does not match Cargo.toml")
    return history


def replace_text(path, content):
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(content, encoding="utf-8", newline="\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def bump(files, version, kind, note):
    if not note.strip() or len(note.splitlines()) != 1:
        raise ValueError("Provide a single-line change summary")
    new = increments(version)[kind]
    updated = files.copy()
    for name in ("Cargo.toml", "Cargo.lock"):
        old = f'name = "q4-4070"\nversion = "{version}"'
        updated[name] = files[name].replace(old, f'name = "q4-4070"\nversion = "{new}"', 1)
    updated["README.md"] = files["README.md"].replace(f"v{version}", f"v{new}", 1)
    heading = f"## {version} - "
    entry = f"## {new} - {date.today().isoformat()}\n\n- {note.strip()}\n\n"
    updated["CHANGELOG.md"] = files["CHANGELOG.md"].replace(heading, entry + heading, 1)
    verify(updated)

    # Validate every edit before touching the worktree. Preserve any concurrent edits.
    written = []
    try:
        for name in FILES:
            path = ROOT / name
            if path.read_text("utf-8") != files[name]:
                raise ValueError(f"{name} changed during the version update")
            replace_text(path, updated[name])
            written.append(name)
    except BaseException:
        for name in reversed(written):
            path = ROOT / name
            if path.read_text("utf-8") == updated[name]:
                replace_text(path, files[name])
        raise
    print(f"Q4-4070 v{new}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    check = actions.add_parser("check")
    check.add_argument("--base", help="Git ref before this change")
    check.add_argument("--tag", help="Expected release tag, including the v prefix")
    check.add_argument("--exe", type=Path, help="Built executable to check")
    change = actions.add_parser("bump")
    change.add_argument("kind", choices=("patch", "minor", "major"))
    change.add_argument("note", help="One-line summary of this change")
    actions.add_parser("notes", help="Print the latest entry for a GitHub Release")
    args = parser.parse_args()

    files = {name: (ROOT / name).read_text("utf-8") for name in FILES}
    history = verify(files)
    version, _, notes = history[0]
    if args.command == "bump":
        bump(files, version, args.kind, args.note)
        return
    if args.command == "notes":
        print(notes)
        return

    if args.base:
        previous = subprocess.check_output(
            ["git", "cat-file", "blob", f"{args.base}:CHANGELOG.md"], cwd=ROOT, encoding="utf-8"
        )
        if history[1:] != entries(previous):
            raise ValueError("Add one new version above the existing changelog entries")
    if args.tag and args.tag != f"v{version}":
        raise ValueError(f"Expected tag v{version}, got {args.tag}")
    if args.exe:
        output = subprocess.check_output([args.exe.resolve(), "--version"], encoding="utf-8")
        if output.strip() != f"Q4-4070 v{version}":
            raise ValueError("Executable version does not match Cargo.toml")
    print(f"Q4-4070 v{version}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Version check failed: {error}") from error
