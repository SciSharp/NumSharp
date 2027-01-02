"""Direct NumPy 2.5.4 evidence for the NumpyVersion tooling surface."""

from pathlib import Path

import numpy as np
from numpy.lib import NumpyVersion

from gen_surface_oracle import CASES, CORPUS, emit, write_jsonl


def case(member, layout, call, **params):
    emit("numpy_version", "numpy_version", layout, [],
         {"api": f"lib.NumpyVersion.{member}", **params}, "text", lambda _: call())


def cleared_repr():
    version = NumpyVersion("2.5.4")
    version.vstring = None
    return repr(version)


def compare_cleared_prerelease(first, second, clear_first, clear_second):
    left, right = NumpyVersion(first), NumpyVersion(second)
    if clear_first:
        left.pre_release = None
    if clear_second:
        right.pre_release = None
    return str(left.__lt__(right))


def main():
    if np.__version__ != "2.5.4":
        raise RuntimeError(f"NumPy 2.5.4 is required, found {np.__version__}")

    versions = {
        "release": "2.5.4",
        "leading-zeros": "012.002.000",
        "large": "99999999999999999999.0.0",
        "alpha": "1.8.0a123",
        "beta-dev": "1.8.0b2.dev-Unknown",
        "release-candidate": "1.8.0rc12",
        "development": "1.8.0dev",
        "lf-before-dev": "1.8.0\ndev",
        "unrecognized-suffix": "1.8.0+local",
        "unicode": "１.٠.𐒥rc２",
    }
    members = ("vstring", "version", "major", "minor", "bugfix", "pre_release", "is_devversion", "__repr__")
    for layout, version in versions.items():
        for member in members:
            case(member, layout,
                 lambda member=member, version=version: (
                     repr(NumpyVersion(version)) if member == "__repr__" else str(getattr(NumpyVersion(version), member))),
                 version=version)

    for version in (None, "", "2.5", " 2.5.4", "2.x.4", "1" * 4301 + ".2.3",
                    "1" * 4301 + ".2", "0" * 4301 + ".2.3", "𐒠" * 4301 + ".2.3"):
        case("__repr__", "invalid-version", lambda version=version: repr(NumpyVersion(version)), version=version)

    case("__repr__", "cleared-vstring", cleared_repr, version="2.5.4", clear_vstring=True)
    for first, second, clear_first, clear_second in (
        ("2.5.4", "2.5.4a1", True, False), ("2.5.4a1", "2.5.4", False, True),
        ("2.5.4", "2.5.4", True, False), ("2.5.4", "2.5.4", True, True),
    ):
        cleared = {"clear_prerelease": True} if clear_first else {}
        if clear_second:
            cleared["clear_other_prerelease"] = True
        case("__lt__", "cleared-prerelease", lambda: compare_cleared_prerelease(first, second, clear_first, clear_second),
             version=first, other=second, version_object=True, **cleared)

    pairs = (
        ("major", "2.0.0", "10.0.0"), ("minor", "2.9.0", "2.10.0"),
        ("patch", "2.5.3", "2.5.4"), ("alpha-beta", "2.5.4a2", "2.5.4b1"),
        ("rc-release", "2.5.4rc1", "2.5.4"), ("rc-truncation", "2.5.4rc1", "2.5.4rc12"),
        ("dev-release", "2.5.4rc1.dev-aa", "2.5.4rc1"), ("dev-hashes", "2.5.4.dev-a", "2.5.4.dev-b"),
        ("unicode-prerelease", "2.5.4rc𐒥", "2.5.4rc２"),
        ("invalid-version-argument", "2.5.4", "2.x"), ("invalid-type", "2.5.4", None),
    )
    for member in ("__lt__", "__le__", "__eq__", "__ne__", "__gt__", "__ge__"):
        for layout, first, second in pairs:
            case(member, layout,
                 lambda member=member, first=first, second=second: str(getattr(NumpyVersion(first), member)(second)),
                 version=first, other=second)
        case(member, "version-object",
             lambda member=member: str(getattr(NumpyVersion("02.5.04"), member)(NumpyVersion("2.5.4"))),
             version="02.5.04", other="2.5.4", version_object=True)

    write_jsonl(Path(CORPUS) / "numpy_version.jsonl", CASES)


if __name__ == "__main__":
    main()
