"""Numbers quoted by the book, written as LaTeX macros.

The book prints a computed number with ``\\cnum{key}``; the value comes from
one of the files ``book/figures/numbers-*.tex``:

* ``numbers-figures.tex``: written by ``make_figures.py``, for the numbers
  of the experiments that draw the figures;
* ``numbers-notebooks.tex``: written by ``notebook_numbers_tex.py``, which reads
  them from the stored outputs of the notebooks, so that the book quotes
  exactly what the notebooks print.

``check_numbers_tex.py`` lists the keys the book uses that no file defines.
"""

import pathlib
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

HERE = pathlib.Path(__file__).resolve().parent
NUMS = {}


def fmt(value, spec="{:.2f}"):
    """Format ``value`` with ``spec``, rounding half up (``{:.1f}`` of 0.25 is 0.3)."""
    if isinstance(value, str):
        return value
    m = re.fullmatch(r"\{:\.(\d+)f\}", spec)
    if m:
        q = Decimal(1).scaleb(-int(m.group(1)))
        value = Decimal(repr(round(float(value), 12))).quantize(q, rounding=ROUND_HALF_UP)
        return format(value, "f")
    return spec.format(value)


def put(key, value, spec="{:.2f}"):
    r"""Record a number for the book: ``\cnum{key}`` prints it."""
    text = fmt(value, spec)
    if key in NUMS and NUMS[key] != text:
        print(f"warning: {key} = {NUMS[key]}, now {text}", file=sys.stderr)
    NUMS[key] = text


def save(name):
    path = HERE / f"numbers-{name}.tex"
    lines = [f"% written by book/figures/{pathlib.Path(sys.argv[0]).name}: do not edit"]
    lines += [f"\\expandafter\\def\\csname cnum@{k}\\endcsname{{{v}}}" for k, v in sorted(NUMS.items())]
    path.write_text("\n".join(lines) + "\n")
    print("wrote", path.name, f"({len(NUMS)} numbers)")
