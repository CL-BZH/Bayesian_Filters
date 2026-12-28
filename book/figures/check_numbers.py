"""List the \\cnum keys that the book and the Essentials use but no
numbers-*.tex defines.

    python book/figures/check_numbers.py
"""
import pathlib
import re
import sys

BOOK = pathlib.Path(__file__).resolve().parents[1]

used = set()
for tex in sorted([*(BOOK / "chapters").glob("*.tex"),
                   *(BOOK / "essentials").glob("*.tex")]):
    used |= set(re.findall(r"\\cnum\{([^}]*)\}", tex.read_text()))
values, status = {}, 0
for path in sorted((BOOK / "figures").glob("numbers-*.tex")):
    for key, value in re.findall(r"\\csname cnum@([^\\]*)\\endcsname\{(.*)\}$", path.read_text(), re.M):
        if values.get(key, value) != value:
            print(f"defined twice, differently: {key} ({values[key]}, {value})")
            status = 1
        values[key] = value
for key in sorted(used - set(values)):
    print("missing:", key)
    status = 1
if "-v" in sys.argv:
    for key in sorted(set(values) - used):
        print("unused:", key)
sys.exit(status)
