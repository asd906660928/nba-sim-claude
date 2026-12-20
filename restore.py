"""
Restore the model project from files downloaded with the artifact read_file tool (paths=[...]).

The tool saves each file under /tmp/claude-tool-results/ with a random name and lists {path, sha256} in its
summary. Save that "files" array to a JSON file and run:

    python3 restore.py /home/claude/nba_sim files.json

Files are matched by sha256. 'app/...' goes to the project root, 'data/...' (dashboard data) to site/data/,
'index.html' to site/index.html.
"""
import glob
import hashlib
import json
import os
import shutil
import sys


def main(root, manifest):
    with open(manifest, encoding="utf-8") as f:
        files = json.load(f)
    if isinstance(files, dict):
        files = files.get("files", [])
    by_sha = {}
    for p in glob.glob("/tmp/claude-tool-results/**/*", recursive=True):
        if os.path.isfile(p):
            with open(p, "rb") as fh:
                by_sha.setdefault(hashlib.sha256(fh.read()).hexdigest(), p)
    ok = miss = 0
    for it in files:
        src = by_sha.get(it["sha256"])
        path = it["path"]
        if path.startswith("app/"):
            dst = os.path.join(root, path[4:])
        elif path.startswith("data/"):
            dst = os.path.join(root, "site", path)
        elif path == "index.html":
            dst = os.path.join(root, "site", "index.html")
        else:
            dst = os.path.join(root, path)
        if not src:
            print("MISSING", path); miss += 1; continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        ok += 1
    print(f"restored {ok} files, missing {miss}")
    return miss == 0


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1], sys.argv[2]) else 1)
