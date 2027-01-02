"""Make an isolated test host for an optional diagnostic entry census."""
import argparse
import json
from pathlib import Path
import shutil

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("source", type=Path)
p.add_argument("tracer", type=Path)
p.add_argument("patched", type=Path)
p.add_argument("directory", type=Path)
args = p.parse_args()
if args.directory.exists():
    p.error("use a fresh directory")
shutil.copytree(args.source, args.directory)
hooks = "NumSharp.AuditHooks.dll"
shutil.copyfile(args.tracer / hooks, args.directory / hooks)
shutil.copyfile(args.patched, args.directory / "NumSharp.dll")
path = args.directory / "NumSharp.Tests.deps.json"
manifest = json.loads(path.read_text(encoding="utf-8-sig"))
deps = manifest["targets"][manifest["runtimeTarget"]["name"]]
entry = next(v for k, v in deps.items() if k.startswith("NumSharp.Tests/"))
entry["runtime"][hooks] = {}
path.write_text(json.dumps(manifest), encoding="utf-8")
