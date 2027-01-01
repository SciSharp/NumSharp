"""NumPy's dump and dumps protocol, checked by an independent reader for the generated wire files."""

import os
import pickle
import tempfile

import numpy as np

from gen_buffer_exports import export_source
from gen_surface_oracle import CASES, CORPUS, emit, write_jsonl


def run(owner, member, variant):
    with tempfile.TemporaryDirectory() as folder:
        map_path = os.path.join(folder, "mapping.bin")
        path = os.path.join(folder, "serialized.pickle")
        if owner == "memmap":
            np.arange(6, dtype=np.int16).tofile(map_path)
        source = export_source(owner, variant, map_path)
        try:
            if member == "dump":
                source.dump(path)
                with open(path, "rb") as stream:
                    wire = stream.read()
            else:
                wire = source.dumps()
            assert np.array_equal(pickle.loads(wire), source)
            return str(wire.startswith(b"\x80\x02") and wire.endswith(b"."))
        finally:
            if owner == "memmap":
                source._mmap.close()


def main():
    for owner, source, variants in (
        ("ndarray", "ndarray", ("dense", "reversed", "fortran", "empty")),
        ("matrix", "matrix", ("dense", "reversed", "fortran", "readonly")),
        ("memmap", "memmap", ("dense",)),
        ("char.chararray", "char.chararray", ("dense",)),
        ("recarray", "recarray", ("dense",)),
        ("record", "record", ("dense",)),
        ("generic", "short", ("scalar",)),
        ("ma.MaskedArray", "ma.MaskedArray", ("dense", "reversed", "fortran", "readonly")),
        ("ma.mrecords.MaskedRecords", "ma.mrecords.MaskedRecords", ("dense",)),
    ):
        for member in ("dump", "dumps"):
            for variant in variants:
                emit("pickle_wire", "pickle_wire", f"{owner}:{member}:{variant}", [],
                     {"api": f"{owner}.{member}", "owner": source, "member": member, "variant": variant},
                     "text", lambda _: run(source, member, variant))
    write_jsonl(os.path.join(CORPUS, "pickle_wire.jsonl"), CASES)


if __name__ == "__main__":
    main()
