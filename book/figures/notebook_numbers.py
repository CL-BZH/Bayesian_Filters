r"""Read the numbers the book quotes from the stored outputs of the notebooks.

    python book/figures/notebook_numbers.py        # after `make notebooks-refresh`

Each entry of SPECS gives a key, the notebook, a regular expression matched
against the text that the notebook printed, and the group to keep. The values
are written to book/figures/numbers-notebooks.tex, where ``\cnum{key}`` finds
them, so the book quotes exactly what the notebooks print. A pattern that no
longer matches stops the script: the notebook's printout has changed, and the
book must be checked against it.
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
NOTEBOOKS = HERE.parents[1] / "notebooks"
sys.path.insert(0, str(HERE))
from numbers_tex import put, save  # noqa: E402

NUM = r"(-?\d+(?:\.\d+)?)"

# key, notebook number, pattern, group (or a function of the match)
SPECS = [
    # notebook 00
    ("nbcorrone", "00", r"\n\s*1\s+" + NUM + r"\s+" + NUM, 1),
    ("nbcorrfive", "00", r"\n\s*5\s+" + NUM + r"\s+" + NUM, 1),
    ("nbcorrtwentyfive", "00", r"\n\s*25\s+" + NUM + r"\s+" + NUM, 1),
    ("nbcorrtwentyfiveformula", "00", r"\n\s*25\s+" + NUM + r"\s+" + NUM, 2),
    ("nbcorrfiveformula", "00", r"\n\s*5\s+" + NUM + r"\s+" + NUM, 2),
    ("nbdrsidemc", "00", r"sideways std:\s+Monte Carlo\s+" + NUM + r"\s+formula\s+" + NUM, 1),
    ("nbdrside", "00", r"sideways std:\s+Monte Carlo\s+" + NUM + r"\s+formula\s+" + NUM, 2),
    ("nbdrshortmc", "00", r"shortfall:\s+Monte Carlo\s+" + NUM + r"\s+formula\s+" + NUM, 1),
    ("nbdrshort", "00", r"shortfall:\s+Monte Carlo\s+" + NUM + r"\s+formula\s+" + NUM, 2),
    ("nbdrmedone", "00", r"after 100 steps, over 200 runs:\s+" + NUM, 1),
    ("nbdrmedtwo", "00", r"after 200 steps, over 200 runs:\s+" + NUM, 1),
    ("nbdrmedfour", "00", r"after 400 steps, over 200 runs:\s+" + NUM, 1),
    ("nbdrmedeight", "00", r"after 800 steps, over 200 runs:\s+" + NUM, 1),
    # notebook 01
    ("nbkernelunits", "01", r"round kernel\s+: .* = " + NUM + r" units = " + NUM + " cell", 1),
    ("nbkernelcell", "01", r"round kernel\s+: .* = " + NUM + r" units = " + NUM + " cell", 2),
    ("nbkernelsampled", "01", r"heading  0 deg:\s+t =  1:\s+" + NUM, 1),
    ("nbspreadzero", "01", r"heading  0 deg:.*t = 50:\s+" + NUM + r" \(model " + NUM, 1),
    ("nbspreadmodel", "01", r"heading  0 deg:.*t = 50:\s+" + NUM + r" \(model " + NUM, 2),
    ("nbspreadthirty", "01", r"heading 30 deg:.*t = 50:\s+" + NUM, 1),
    ("nbgridmedian", "01", r"grid filter: median error " + NUM, 1),
]
# the table of the two bumps (notebook 01): row k, columns 1 to 8
for k in range(1, 11):
    for c in range(1, 9):
        SPECS.append((f"tb{k}c{c}", "01", r"\n\s*%d\s+" % k + r"\s+".join([NUM] * 8) + r"\s*\n", c))
SPECS += [
]


def output_text(number):
    path = next(NOTEBOOKS.glob(f"{number}_*.ipynb"))
    nb = json.loads(path.read_text())
    parts = []
    for cell in nb["cells"]:
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                parts.append("".join(out["text"]))
            elif "text/plain" in out.get("data", {}):
                parts.append("".join(out["data"]["text/plain"]))
    return "\n" + "\n".join(parts)


def main():
    texts = {}
    failed = False
    for key, number, pattern, group in SPECS:
        text = texts.setdefault(number, output_text(number))
        m = re.search(pattern, text)
        if not m:
            print(f"{key}: no match in notebook {number} for {pattern!r}")
            failed = True
            continue
        put(key, group(m) if callable(group) else m.group(group))
    if failed:
        sys.exit(1)
    save("notebooks")


if __name__ == "__main__":
    main()
