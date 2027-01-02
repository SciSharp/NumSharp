import math
import pickle
import pickletools
from pathlib import Path
import sys
import warnings

import numpy as np
from numpy import testing as nt

warnings.simplefilter("ignore", DeprecationWarning)
assert np.__version__ == "2.5.4"

array_source = [[1, -2, 255], [256, 1024, -300]]

def numeric(value, exp, dtype, typ=np.ndarray):
    assert type(value) is typ, f"expected {typ}, got {type(value)}"
    assert value.dtype == np.dtype(dtype), f"incorrect dtype {value.dtype!r}"
    nt.assert_array_equal(value, np.array(exp, dtype=dtype))

def structure_dtype(dt):
    assert dt.names == ("segment", "vec", "text"), dt.names
    assert dt.isalignedstruct and dt.alignment == 4 and dt.itemsize == 36, dt
    assert dict(dt.metadata) == {"label": "outer-\u00e9", "note": [1, None, "\U0001f30d"], "raw": b"\0\xff"}, dt.metadata
    assert set(dt.fields) == {"segment", "t\u00edtle", "vec", "text"}
    entry = dt.fields["segment"]
    title_alias = next(k for k in dt.fields if k == "t\u00edtle")
    assert dt.fields[title_alias] is entry, "canonical and title keys must share the field tuple"
    assert entry[2] is title_alias, "title key must be the same object as tuple slot 2"
    assert title_alias not in dt.newbyteorder().fields, "NumPy must recognize and skip the alias"
    nested, offset, title = entry
    assert offset == 0 and title == "t\u00edtle" and nested.isalignedstruct, entry
    assert nested.fields["tag"][0] == np.dtype("i1") and nested.fields["tag"][1] == 0
    assert nested.fields["word"][0] == np.dtype(">i2") and nested.fields["word"][1] == 2
    vec, offset = dt.fields["vec"]
    assert offset == 4 and vec.subdtype == (np.dtype("f4"), (2, 3))
    assert dt.fields["text"] == (np.dtype(">U2"), 28)

def structured(value, expected_type):
    assert type(value) is expected_type, type(value)
    structure_dtype(value.dtype)
    assert value.shape == (2,)
    nt.assert_array_equal(value["segment"]["tag"], [-1, 2])
    nt.assert_array_equal(value["segment"]["word"], [257, -300])
    nt.assert_array_equal(value.byteswap()["segment"]["word"], [257, -11010])
    nt.assert_array_equal(value["text"], ["\u00e9\U0001f30d", "X"])
    nt.assert_array_equal(value["vec"], np.arange(12, dtype="f4").reshape(2, 2, 3) + .25)

def many_titles(value):
    dt = value.dtype
    assert dt.names == tuple(f"field{i}" for i in range(130))
    assert len(dt.fields) == 260
    for key in dt.fields:
        if key.startswith("title"):
            entry = dt.fields[key]
            assert entry[2] is key and entry is dt.fields["field" + key[5:]], key
    assert len(dt.newbyteorder().fields) == 130

def surrogate_metadata(value):
    numeric(value, [0], "i2")
    assert value.dtype.metadata["text"] == "A\ud800B\udfffC\U0001f30d\ud800"

def masked_nomask(value):
    assert type(value) is np.ma.MaskedArray and value.dtype == np.dtype("i2")
    nt.assert_array_equal(value.data, [1, 2])
    assert value._mask is not np.ma.nomask and value.fill_value == 999999
    nt.assert_array_equal(value.mask, [False, False])

def record(value):
    assert type(value) is np.record, type(value)
    structure_dtype(value.dtype)
    assert value["segment"]["tag"] == 2 and value["segment"]["word"] == -300
    assert value["text"] == "X"
    nt.assert_array_equal(value["vec"], np.arange(6, 12, dtype="f4").reshape(2, 3) + .25)

def temporal(value):
    assert type(value) is np.ndarray and value.dtype.str == "<M8[3us]", (type(value), value.dtype)
    assert value.dtype.metadata == {"unit_note": "tick"}, value.dtype.metadata
    nt.assert_array_equal(value.view("i8"), [-1, 0, 9, np.iinfo("i8").min])

def fortran(value):
    numeric(value, np.array(array_source).T, "i2")
    assert value.flags.f_contiguous and not value.flags.c_contiguous, value.flags

def mapped(value):
    numeric(value, [[5, 12], [-7, 999]], "i2", np.memmap)
    assert getattr(value, "filename", None) is None and getattr(value, "_mmap", None) is None

def chars(value, dtype, expected):
    assert type(value) is np.char.chararray and value.dtype == np.dtype(dtype), (type(value), value.dtype)
    nt.assert_array_equal(np.asarray(value), expected)

def scalar(value, cls, expected, raw=None):
    assert type(value) is cls, (type(value), cls)
    assert value == expected, (value, expected)
    if raw is not None:
        assert value.tobytes() == raw, (value.tobytes(), raw)

def strings(value, variant):
    assert type(value) is np.ndarray and isinstance(value.dtype, np.dtypes.StringDType)
    if variant == "default":
        assert not hasattr(value.dtype, "na_object") and not value.dtype.coerce
        assert value.tolist() == ["A\0\u00e9\U0001f30d", ""]
    else:
        assert value.flags.f_contiguous and not value.flags.c_contiguous
        assert value.tolist()[0][0] == "A\0\u00e9\U0001f30d" and value.tolist()[1][0] == "second"
        s = value.dtype.na_object
        if variant == "nan":
            assert value.dtype.coerce and isinstance(s, float) and math.isnan(s)
            assert all(math.isnan(item) for item in value[:, 1])
        else:
            expected = None if variant == "none" else "NA-\u00e9-long"
            assert not value.dtype.coerce and s == expected and all(item is s for item in value[:, 1])

def masked_rank0(value):
    assert type(value) is np.ma.MaskedArray and value.shape == ()
    assert value.dtype == np.dtype("i2") and int(value.data) == 7
    assert bool(value.mask) and int(value.fill_value) == -19

def string_matrix(value):
    assert type(value) is np.ndarray
    assert value.dtype == np.dtypes.StringDType()
    assert value.flags.f_contiguous and not value.flags.c_contiguous
    assert value.tolist() == [["a", "\u03b2"], ["\U0001f30d", "d"]]


def masked_matrix(value, fortran):
    assert type(value) is np.ma.MaskedArray
    nt.assert_array_equal(value.data, [[1, 2, 3], [4, 5, 6]])
    nt.assert_array_equal(value.mask, [[0, 1, 0], [1, 0, 0]])
    assert value.dtype == np.dtype("i2") and value.fill_value == -19
    assert bool(value.flags.f_contiguous) == fortran
    if fortran:
        assert value.mask.flags.f_contiguous

def masked_fields(value, records=False):
    from numpy.ma import mrecords
    assert type(value) is (mrecords.MaskedRecords if records else np.ma.MaskedArray), type(value)
    assert value.dtype.names == ("x", "y")
    nt.assert_array_equal(value.data["x"], [1, 2] if records else [1, -3])
    nt.assert_array_equal(value.data["y"], [3, 4] if records else [2.5, 8.25])
    nt.assert_array_equal(value.mask["x"], [True, False])
    nt.assert_array_equal(value.mask["y"], [False, True])
    assert tuple(value.fill_value) == ((-17, 50) if records else (-77, 9.5)), value.fill_value

def masked_string(value, na, fill):
    assert type(value) is np.ma.MaskedArray and isinstance(value.dtype, np.dtypes.StringDType)
    assert value.data.tolist()[0] == "A\0\u00e9\U0001f30d" and value.data.tolist()[2] == "z"
    nt.assert_array_equal(value.mask, [0, 0, 1])
    if na == "unavailable":
        assert not hasattr(value.dtype, "na_object") and value.data[1] == "xy"
    else:
        assert value.dtype.na_object == na and value.data[1] is value.dtype.na_object
    assert value.fill_value == fill, value.fill_value

def masked_constant(value):
    assert value is np.ma.masked

checks = {
    "native": lambda v: numeric(v, array_source, "i2"),
    "fortran": fortran,
    "swapped_reverse": lambda v: numeric(v, [-2, 256, 255, 1], "i2"),
    "strided_rows": lambda v: numeric(v, np.arange(84, dtype="i2").reshape(4, 3, 7)[::-2, ::2, 1::2], "i2"),
    "broadcast_rows": lambda v: numeric(v, np.broadcast_to([-1, 255, 317], (3, 2, 3)), "i2"),
    "structured": lambda v: structured(v, np.ndarray),
    "recarray": lambda v: structured(v, np.recarray),
    "many_titles": many_titles,
    "surrogate_metadata": surrogate_metadata,
    "matrix": lambda v: numeric(v, [[1, 2], [3, 4]], "i4", np.matrix),
    "memmap": mapped,
    "char_unicode": lambda v: chars(v, "U4", ["\u00e9 ", "\U0001f30d"]),
    "char_bytes": lambda v: chars(v, "S3", [b"\xff", b"1 X"]),
    "datetime": temporal,
    "large_negative": lambda v: numeric(v, np.arange(524297, dtype="i4")[::-3], "i4"),
    "scalar_int": lambda v: scalar(v, np.int16, -1234),
    "scalar_half": lambda v: scalar(v, np.float16, -0., b"\0\x80"),
    "scalar_unicode": lambda v: scalar(v, np.str_, "A\0\u00e9\U0001f30d"),
    "scalar_bytes": lambda v: scalar(v, np.bytes_, b"\x80\xff", b"\x80\xff"),
    "record_scalar": record,
    "scalar_array": lambda v: numeric(v, 7, "i2"),
    "zero_dim_zeros": lambda v: numeric(v, 0, "i2"),
    "empty_array": lambda v: numeric(v, np.empty((0, 3), dtype="i2"), "i2"),
    "strings_default": lambda v: strings(v, "default"),
    "strings_fortran": string_matrix,
    "strings_none": lambda v: strings(v, "none"),
    "strings_text": lambda v: strings(v, "text"),
    "strings_nan": lambda v: strings(v, "nan"),
    "masked_rank0": masked_rank0,
    "masked_c": lambda v: masked_matrix(v, False),
    "masked_f": lambda v: masked_matrix(v, True),
    "masked_structured": masked_fields,
    "masked_records": lambda v: masked_fields(v, records=True),
    "masked_nomask": masked_nomask,
    "masked_singleton": masked_constant,
    "masked_strings_default": lambda v: masked_string(v, "unavailable", "FÉ"),
    "masked_strings_none": lambda v: masked_string(v, None, "N/A"),
    "masked_strings_text": lambda v: masked_string(v, "long missing-é", "N/A"),
}
folder = Path(sys.argv[1])
failures = 0
for name, check in checks.items():
    try:
        raw = (folder / (name + ".pkl")).read_bytes()
        assert raw[:2] == b"\x80\x02"
        *_, final = pickletools.genops(raw)
        assert final[0].name == "STOP" and final[2] == len(raw) - 1
        assert all(op.proto <= 2 for op, _, _ in pickletools.genops(raw))
        value = pickle.loads(raw)
        check(value)
        print(f"PASS {name}")
    except Exception as error:
        failures += 1
        print(f"FAIL {name}: {type(error).__name__}: {ascii(str(error))}")
print(f"{len(checks)-failures}/{len(checks)} verified with NumPy {np.__version__}")
raise SystemExit(int(failures != 0))
