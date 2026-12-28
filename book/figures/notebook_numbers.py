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
    # notebook 02
    ("nbkfgps", "02", r"RMS error: raw GPS " + NUM + r",\s+KF " + NUM, 1),
    ("nbkfrms", "02", r"RMS error: raw GPS " + NUM + r",\s+KF " + NUM, 2),
    ("nbkfratio", "02", r"RMS error: raw GPS " + NUM + r",\s+KF " + NUM,
     lambda m: f"{float(m.group(1)) / float(m.group(2)):.1f}"),
    ("nbkfruns", "02", r"20 runs: measured RMS error " + NUM, 1),
    ("nbkftrace", "02", r"filter's own trace P " + NUM + r", i.e. a predicted RMS of " + NUM, 1),
    ("nbkftracerms", "02", r"filter's own trace P " + NUM + r", i.e. a predicted RMS of " + NUM, 2),
    ("nbbandlo", "02", r"\[" + NUM + r", " + NUM + r"\] = chi2_100 quantiles " + NUM + r" and " + NUM, 1),
    ("nbbandhi", "02", r"\[" + NUM + r", " + NUM + r"\] = chi2_100 quantiles " + NUM + r" and " + NUM, 2),
    ("nbchilo", "02", r"\[" + NUM + r", " + NUM + r"\] = chi2_100 quantiles " + NUM + r" and " + NUM, 3),
    ("nbchihi", "02", r"\[" + NUM + r", " + NUM + r"\] = chi2_100 quantiles " + NUM + r" and " + NUM, 4),
    # notebook 03
    ("nbjac", "03", r"max \|H - numeric\| = ([0-9.e-]+)",
     lambda m: "{:.1f}\\times10^{{{:d}}}".format(*_mantissa(float(m.group(1))))),
    ("nbekfrmse", "03", r"position RMSE " + NUM, 1),
    ("nbekfinx", "03", r"\(x, y, heading\): " + NUM + r"%, " + NUM + r"%, " + NUM + "%", 1),
    ("nbekfiny", "03", r"\(x, y, heading\): " + NUM + r"%, " + NUM + r"%, " + NUM + "%", 2),
    ("nbekfinth", "03", r"\(x, y, heading\): " + NUM + r"%, " + NUM + r"%, " + NUM + "%", 3),
    ("nbekfgap", "03", r"along the heading: " + NUM, 1),
    ("nbneesone", "03", r"average NEES at steps 1, 5, 20: " + NUM + ", " + NUM + ", " + NUM, 1),
    ("nbneesfive", "03", r"average NEES at steps 1, 5, 20: " + NUM + ", " + NUM + ", " + NUM, 2),
    ("nbneestwenty", "03", r"average NEES at steps 1, 5, 20: " + NUM + ", " + NUM + ", " + NUM, 3),
    ("nbneesband", "03", r"first step inside the band: " + NUM, 1),
    ("nbkfneesinside", "02", r"correct R: average NEES inside the band at " + NUM + "%", 1),
    ("nbkfneessmall", "02", r"R too small \(sigma / 4\): average NEES inside the band at " + NUM + "% of the steps, mean " + NUM, 2, "{:.0f}"),
    ("nbkfneeslarge", "02", r"R too large \(sigma x 4\): average NEES inside the band at " + NUM + "% of the steps, mean " + NUM, 2, "{:.1f}"),
    ("nbneesbelowhi", "03", r"below the upper edge of the band from step " + NUM, 1),
    ("nbseenzero", "03", r"landmarks seen at a step: 0: " + NUM, 1),
    ("nbseenone", "03", r"landmarks seen at a step: .*1: " + NUM, 1),
    ("nbseentwo", "03", r"landmarks seen at a step: .*2: " + NUM, 1),
    ("nbseenthree", "03", r"landmarks seen at a step: .*3: " + NUM, 1),
    ("nbseenfour", "03", r"landmarks seen at a step: .*4: " + NUM, 1),
    ("nbrhomean", "00", r"mean of rho\s+sqrt\(N\) \* RMS of rho[\s\S]*?\n\s*1000\s+" + NUM, 1, "{:.2f}"),
    # notebook 04
    ("nbukfmeanerr", "04", r"UKF: mean error\s+" + NUM, 1),
    ("nbexactmean", "04", r"exact mean \(" + NUM + r", 0\):\s+EKF " + NUM + r" away,\s+UKF " + NUM, 1),
    ("nbekfaway", "04", r"exact mean \(" + NUM + r", 0\):\s+EKF " + NUM + r" away,\s+UKF " + NUM, 2),
    ("nbukfaway", "04", r"exact mean \(" + NUM + r", 0\):\s+EKF " + NUM + r" away,\s+UKF " + NUM, 3),
    ("nbsdalong", "04", r"exact " + NUM + " / " + NUM + r",\s+UKF " + NUM + " / " + NUM, 1),
    ("nbsdacross", "04", r"exact " + NUM + " / " + NUM + r",\s+UKF " + NUM + " / " + NUM, 2),
    ("nbukfalong", "04", r"exact " + NUM + " / " + NUM + r",\s+UKF " + NUM + " / " + NUM, 3),
    ("nbukfacross", "04", r"exact " + NUM + " / " + NUM + r",\s+UKF " + NUM + " / " + NUM, 4),
    ("nbukfrmse", "04", r"UKF: RMSE " + NUM, 1, "{:.2f}"),
    ("nbekfrmsefour", "04", r"EKF: RMSE " + NUM, 1, "{:.2f}"),
    ("nbukfneesone", "04", r"UKF: average NEES at steps 1, 5, 20 =\s+" + NUM + r"\s+" + NUM + r"\s+" + NUM, 1, "{:.0f}"),
    ("nbukfneesfive", "04", r"UKF: average NEES at steps 1, 5, 20 =\s+" + NUM + r"\s+" + NUM + r"\s+" + NUM, 2),
    ("nbukfneestwenty", "04", r"UKF: average NEES at steps 1, 5, 20 =\s+" + NUM + r"\s+" + NUM + r"\s+" + NUM, 3),
    # notebook 05
    ("nbessstep", "05", r"SIS: ESS first below 2 at step " + NUM, 1),
    ("nbsisone", "05", r"below 1\.5 from step " + NUM, 1),
    ("nbpfessmedian", "05", r"PF: ESS median " + NUM, 1),
    ("nbpfessmin", "05", r"PF: ESS median " + NUM + ", minimum " + NUM, 2),
    ("nbboxprob", "05", r"with probability (\d\.\d)e-07", 1),
    ("nbboxexpected", "05", r"expected number of the 5000 uniform particles in the box: " + NUM, 1),
    ("nbresamp", "05", r"PF resampled at " + NUM + "% of the steps", 1),
    ("nbpfekfrmse", "05", r"EKF: RMSE " + NUM + r",\s+" + NUM + r" ms/step\s*\nPF: RMSE " + NUM + r",\s+" + NUM, 1),
    ("nbpfekfms", "05", r"EKF: RMSE " + NUM + r",\s+" + NUM + r" ms/step\s*\nPF: RMSE " + NUM + r",\s+" + NUM, 2),
    ("nbpfrmse", "05", r"EKF: RMSE " + NUM + r",\s+" + NUM + r" ms/step\s*\nPF: RMSE " + NUM + r",\s+" + NUM, 3),
    ("nbpfms", "05", r"EKF: RMSE " + NUM + r",\s+" + NUM + r" ms/step\s*\nPF: RMSE " + NUM + r",\s+" + NUM, 4),
    ("nbpfcost", "05", r"EKF: RMSE " + NUM + r",\s+" + NUM + r" ms/step\s*\nPF: RMSE " + NUM + r",\s+" + NUM,
     lambda m: f"{float(m.group(4)) / float(m.group(2)):.0f}"),
    ("nbessglobal", "05", r"ESS after the first measurement: " + NUM, 1),
    ("nbpostsdone", "05", r"posterior standard deviations: " + NUM + ", " + NUM + r" \(position\), " + NUM, 1),
    ("nbpostsdtwo", "05", r"posterior standard deviations: " + NUM + ", " + NUM + r" \(position\), " + NUM, 2),
    ("nbpostsdth", "05", r"posterior standard deviations: " + NUM + ", " + NUM + r" \(position\), " + NUM, 3),
    ("nbboxvol", "05", r"box volume " + NUM, 1),
    ("nbmodeoneA", "05", r"step  1: masses of the four modes " + "\\s+".join([NUM] * 4), 1),
    ("nbmodeoneB", "05", r"step  1: masses of the four modes " + "\\s+".join([NUM] * 4), 2),
    ("nbmodeoneC", "05", r"step  1: masses of the four modes " + "\\s+".join([NUM] * 4), 3),
    ("nbmodeoneD", "05", r"step  1: masses of the four modes " + "\\s+".join([NUM] * 4), 4),
    ("nbmodethirtyA", "05", r"step 30: masses of the four modes " + "\\s+".join([NUM] * 4), 1),
    ("nbmodethirtyD", "05", r"step 30: masses of the four modes " + "\\s+".join([NUM] * 4), 4),
    ("nbmodethirtyn", "05", r"step 30:[^\n]*\n\s*particles in each mode " + "\\s+".join([NUM] * 4), 4),
    ("nbaugmin", "05", r"augmented MCL\s+steps to recover: \[([^\]]*)\]",
     lambda m: str(min(int(v) for v in m.group(1).split(",")))),
    ("nbaugmax", "05", r"augmented MCL\s+steps to recover: \[([^\]]*)\]",
     lambda m: str(max(int(v) for v in m.group(1).split(",")))),
    ("nbplainlost", "05", r"plain\s+steps to recover: \[([^\]]*)\]",
     lambda m: str(m.group(1).count("None"))),
    ("nbplainok", "05", r"plain\s+steps to recover: \[([^\]]*)\]",
     lambda m: str(sum(v.strip() != "None" for v in m.group(1).split(",")))),
    ("nbplainmin", "05", r"plain\s+steps to recover: \[([^\]]*)\]",
     lambda m: str(min(int(v) for v in m.group(1).split(",") if v.strip() != "None"))),
    ("nbplainmax", "05", r"plain\s+steps to recover: \[([^\]]*)\]",
     lambda m: str(max(int(v) for v in m.group(1).split(",") if v.strip() != "None"))),
    # notebook 06: the tracking table (RMSE, mean NEES, ms / step, lost)
]
for name in ("KF", "EKF", "UKF", "PF"):
    for c, col in enumerate(("rmse", "nees", "ms"), start=1):
        SPECS.append((f"sd{name.lower()}track{col}", "06",
                      r"\n" + name + r"\s+" + NUM + r"\s+" + NUM + r"\s+" + NUM + r"\s+" + NUM + r"\s*\n", c))
    # the notebook prints the fraction of the ten runs that are lost
    SPECS.append((f"sd{name.lower()}tracklost", "06",
                  r"\n" + name + r"\s+" + NUM + r"\s+" + NUM + r"\s+" + NUM + r"\s+" + NUM + r"\s*\n",
                  lambda m: f"{10 * float(m.group(4)):.0f}"))
SPECS += [
    ("sdukfcost", "06", r"relative to the EKF \(median over the runs\): UKF " + NUM, lambda m: f"{round((float(m.group(1)) - 1) * 10) * 10:.0f}"),
    ("sdukfratio", "06", r"relative to the EKF \(median over the runs\): UKF " + NUM, 1),
    ("sdpfcost", "06", r"relative to the EKF \(median over the runs\): UKF " + NUM + ", PF " + NUM, lambda m: f"{float(m.group(2)):.0f}"),
    ("sdpfratio", "06", r"relative to the EKF \(median over the runs\): UKF " + NUM + ", PF " + NUM, 2),
]
for name in ("EKF", "UKF", "PF"):
    for c, col in enumerate(("rmse", "nees"), start=1):
        SPECS.append((f"sd{name.lower()}unc{col}", "06",
                      r"\n" + name + r"\s+" + NUM + r"\s+" + NUM + r"\s+" + NUM + r"\s*(?:\n|$)", c))
    SPECS.append((f"sd{name.lower()}unclost", "06",
                  r"\n" + name + r"\s+" + NUM + r"\s+" + NUM + r"\s+" + NUM + r"\s*(?:\n|$)",
                  lambda m: f"{10 * float(m.group(3)):.0f}"))
_PFNEES = r"PF mean NEES \(from step 20 on\), run by run:((?:\s+" + NUM + r")+)"


def _pfnees(m, which):
    v = sorted(float(x) for x in m.group(1).split())
    return {"min": f"{v[0]:.1f}", "max": f"{v[-3]:.1f}", "bad": "2"}[which]


def _kidnap(name, what):
    pat = r"\n\s*" + name + r"\s+median\s+(\d+)\s+all: \[([^\]]*)\]"
    return (pat, (lambda m: m.group(1)) if what == "median" else
            (lambda m: ", ".join(v.strip() for v in m.group(2).split(","))))


SPECS += [
    ("sdekfrunmin", "06", r"EKF RMSE run by run: from " + NUM + " to " + NUM + r"; seed 1 \(the standard run\): " + NUM, 1),
    ("sdekfrunmax", "06", r"EKF RMSE run by run: from " + NUM + " to " + NUM + r"; seed 1 \(the standard run\): " + NUM, 2),
    ("sdekfseedone", "06", r"EKF RMSE run by run: from " + NUM + " to " + NUM + r"; seed 1 \(the standard run\): " + NUM, 3),
    ("sdpfneesmin", "06", _PFNEES, lambda m: _pfnees(m, "min")),
    ("sdpfneesmax", "06", _PFNEES, lambda m: _pfnees(m, "max")),
]
for run in (6, 8):
    pat = (r"PF, run %d: position error at steps 1, 10, 20, 30, 40: " % run + r"\s+".join([NUM] * 5)
           + r" ; below 10 from step " + NUM + r", below 5 from step " + NUM)
    w = {6: "six", 8: "eight"}[run]
    SPECS += [(f"sdrun{w}start", "06", pat, 1, "{:.0f}"), (f"sdrun{w}ten", "06", pat, 6),
              (f"sdrun{w}five", "06", pat, 7)]
for name in ("EKF", "UKF", "PF"):
    for what in ("median", "all"):
        pat, fn = _kidnap(name, what)
        SPECS.append((f"sdkid{name.lower()}{what}", "06", pat, fn))
for row, key in (("uncertain start", "unc"), ("kidnapped", "kid")):
    pat = r"\n" + row + r"\s+lost (\d+) / (\d+)\s+lost (\d+) / (\d+)"
    SPECS += [(f"sdassoc{key}ekf", "06", pat, 1), (f"sdassoc{key}pf", "06", pat, 3)]
# notebook 07: the closed-loop table
for name, key in (("dead reckoning", "dr"), ("KF", "kf"), ("EKF", "ekf"), ("UKF", "ukf"), ("PF", "pf")):
    pat = r"(?:^|\n)" + name + r"\s+" + NUM + r"\s+" + NUM + r"\s+" + NUM + r"\s+(\d+)/10"
    one = ("{:.1f}",) if key == "dr" else ()
    SPECS += [(f"cl{key}ct", "07", pat, 1, *one), (f"cl{key}max", "07", pat, 2, "{:.1f}"),
              (f"cl{key}rmse", "07", pat, 3, *one), (f"cl{key}left", "07", pat, 4)]
SPECS += [
    ("clpath", "07", r"path length " + NUM + " units", 1),
    ("clsteps", "07", NUM + r" steps, distance to the path: RMS " + NUM + ", largest " + NUM, 1),
    ("clfreerms", "07", NUM + r" steps, distance to the path: RMS " + NUM + ", largest " + NUM, 2),
    ("clfreemax", "07", NUM + r" steps, distance to the path: RMS " + NUM + ", largest " + NUM, 3),
    ("clacross", "07", r"error across the path " + NUM, 1),
]
# the table of the two bumps (notebook 01): row k, columns 1 to 8
for k in range(1, 11):
    for c in range(1, 9):
        SPECS.append((f"tb{k}c{c}", "01", r"\n\s*%d\s+" % k + r"\s+".join([NUM] * 8) + r"\s*\n", c))


def _mantissa(x):
    """x = m * 10**e with 1 <= m < 10."""
    import math
    e = math.floor(math.log10(abs(x)))
    return x / 10 ** e, e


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
    for key, number, pattern, group, *spec in SPECS:
        text = texts.setdefault(number, output_text(number))
        m = re.search(pattern, text)
        if not m:
            print(f"{key}: no match in notebook {number} for {pattern!r}")
            failed = True
            continue
        value = group(m) if callable(group) else m.group(group)
        put(key, float(value) if spec else value, *spec)
    if failed:
        sys.exit(1)
    save("notebooks")


if __name__ == "__main__":
    main()
