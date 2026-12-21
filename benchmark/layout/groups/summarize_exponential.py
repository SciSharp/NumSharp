"""Reproduce the Exponential group results from the paired per-case ledger."""
from summarize_unary import run, summarize_unary


def summarize(rows, screen):
    return summarize_unary(rows, screen, "Exponential", ("exp", "exp2", "expm1"), 25)


if __name__ == "__main__":
    run(summarize, "exponential-journey5-cases.csv", __doc__)
