"""Pinned evidence for temporary floating-point error contexts."""

from pathlib import Path

import numpy as np

from gen_surface_oracle import CASES, CORPUS, emit, write_jsonl


def modes():
    return ",".join(np.geterr().values())


def protocol(scenario, mode):
    with np.errstate(all="ignore"):
        e = np.errstate(divide=mode)
        if scenario == "enter":
            before = modes()
            entered = e.__enter__()
            try:
                return f"{before}|{entered!r}|{modes()}"
            finally:
                e.__exit__(None, None, None)
        if scenario == "double_enter":
            with e:
                e.__enter__()
        if scenario == "reenter":
            with e:
                pass
            e.__enter__()
        if scenario == "invalid_enter":
            e.__enter__()
        if scenario == "exit":
            e.__enter__()
            np.seterr(all="warn")
            exited = e.__exit__(TypeError, TypeError("failure"), None)
            return f"{exited!r}|{modes()}"
        if scenario == "exit_without_enter":
            e.__exit__(None, None, None)
        if scenario == "double_exit":
            with e:
                pass
            try:
                e.__exit__(None, None, None)
            except RuntimeError as exc:
                # CPython includes process-local object addresses in the exception message.
                return f"{type(exc).__name__}|{modes()}"
        if scenario == "call":
            @e
            def wrapped(first, second):
                return first + second + ":" + modes()

            np.seterr(over="warn")
            result = wrapped("a", "b")
            np.seterr(over="call")
            return f"{result}|{wrapped('c', 'd')}|{modes()}"
        if scenario == "call_inside":
            wrapped = e(modes)
            with e:
                return f"{wrapped()}|{modes()}"
        if scenario == "call_error":
            @e
            def fail():
                raise TypeError("failure")

            try:
                fail()
            except TypeError as exc:
                return f"{exc}|{modes()}"
        if scenario == "call_invalid":
            return e(modes)()
        raise AssertionError(scenario)



def main():
    if np.__version__ != "2.5.4":
        raise RuntimeError(f"NumPy 2.5.4 is required, found {np.__version__}")
    op = "floating_error_protocol"
    for member, scenarios in {
        "__enter__": ["enter", "double_enter", "reenter", "invalid_enter"],
        "__exit__": ["exit", "exit_without_enter", "double_exit"],
        "__call__": ["call", "call_inside", "call_error", "call_invalid"],
    }.items():
        for scenario in scenarios:
            mode = "unknown" if "invalid" in scenario else "raise"
            emit(op, op, scenario, [], {"api": f"errstate.{member}", "scenario": scenario, "mode": mode},
                 "text", lambda _: protocol(scenario, mode))
    write_jsonl(Path(CORPUS) / "floating_error_protocols.jsonl", CASES)


if __name__ == "__main__":
    main()
