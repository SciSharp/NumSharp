"""Read the Journey 5 benchmark inputs without checking the historical reports into the source tree."""
import io
from pathlib import Path
import subprocess

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "outputs" / "journey5"
SNAPSHOT = "71cba496a9da318aff591c036a54d500ea765ddc"


def open_table(path: Path):
    """Prefer a local CSV. Only fall back to the recorded study for the default data directory."""
    try:
        return path.open(encoding="utf-8", newline="")
    except FileNotFoundError:
        if not path.is_relative_to(ROOT):
            raise

    name = path.relative_to(ROOT).as_posix()
    try:
        raw = subprocess.check_output(
            ["git", "cat-file", "blob", f"{SNAPSHOT}:docs/plans/{name}"],
            cwd=REPO, stderr=subprocess.PIPE,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise FileNotFoundError(
            f"Missing benchmark input {path}. Supply the CSV locally or fetch commit {SNAPSHOT}."
        ) from error
    return io.StringIO(raw.decode("utf-8"), newline="")
