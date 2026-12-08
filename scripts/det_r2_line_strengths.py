"""Zero-field line strengths of the four R(2) detection lines between the J=2 hyperfine groups and the
B, J'=3 (P'=-) hyperfine levels, for the detection schematic of the CU2 test.

    python scripts/det_r2_line_strengths.py

Writes results/det_r2_line_strengths.json. At E = 0 (DET plates off) every ground group (F1, F) and every
excited level (F1', F') is a degenerate set of mF sublevels, so the strength of a component is summed over
all mF, mF' and three orthogonal polarizations (basis independent, so no B field is needed):

    S(F -> F') = sum_{mF, mF'} sum_{p = x, y, z} |<F', mF'| d . e_p |F, mF>|^2      (units of d_XB^2)

The eigenstates include the zero-field hyperfine mixing of F1 in X and in B (and the J' admixtures in B).
Energies are the zero-field eigenvalues (Hz attributes, converted to MHz once, here).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from centrex_tlf import states  # noqa: E402
from centrex_tlf.hamiltonian.matrix_elements_electric_dipole import generate_ED_ME_mixed_state  # noqa: E402
from centrex_tlf.utils.plotting import _b_matrices, _x_matrices  # noqa: E402

warnings.simplefilter("ignore")
TOL = 1e-4
POLS = [np.array(v, dtype=np.complex128) for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]
GROUPS = [(2.5, 3), (2.5, 2), (1.5, 2), (1.5, 1)]          # J=2 ground groups (F1, F)
LINES = {"A": (3.5, 4), "B": (3.5, 3), "C": (2.5, 3), "D": (2.5, 2)}   # excited (F1', F') of each line


def eigenstates(qn, H, keep):
    w, V = np.linalg.eigh(H)
    out = []
    for k in range(len(w)):
        c = V[:, k]
        i0 = int(np.argmax(np.abs(c) ** 2))
        lab = qn[i0]
        if not keep(lab):
            continue
        terms = [complex(c[i]) * qn[i] for i in np.nonzero(np.abs(c) > TOL)[0]]
        st = terms[0]
        for term in terms[1:]:
            st = st + term
        out.append((w[k] / 1e6, lab, st, float(np.abs(c[i0]) ** 2)))   # Hz -> MHz
    return out


def main():
    qx, HX, _, _ = _x_matrices(0, 4)
    ground = eigenstates(qx, HX, lambda s: s.J == 2)
    qb, HB, _, _ = _b_matrices(1, 5)
    excited = eigenstates(qb, HB, lambda s: s.J == 3 and s.P == -1)
    g0 = min(e for e, *_ in ground)
    e_ref = np.mean([e for e, lab, *_ in excited if (lab.F1, lab.F) == LINES["A"]])

    res = {"ground_MHz": {}, "excited_MHz": {}, "strength": {}, "purity": {}}
    for F1, F in GROUPS:
        es = [e for e, lab, *_ in ground if (lab.F1, lab.F) == (F1, F)]
        res["ground_MHz"][f"{F1},{F}"] = float(np.mean(es) - g0)
    for name, (F1p, Fp) in LINES.items():
        es = [e for e, lab, *_ in excited if (lab.F1, lab.F) == (F1p, Fp)]
        res["excited_MHz"][name] = float(np.mean(es) - e_ref)
        res["purity"][name] = float(min(p for e, lab, s, p in excited if (lab.F1, lab.F) == (F1p, Fp)))
        row = {}
        for F1, F in GROUPS:
            S = 0.0
            for _, gl, gs, _ in ground:
                if (gl.F1, gl.F) != (F1, F):
                    continue
                for _, el, es_, _ in excited:
                    if (el.F1, el.F) != (F1p, Fp):
                        continue
                    S += sum(abs(generate_ED_ME_mixed_state(es_, gs, pol_vec=p)) ** 2 for p in POLS)
            row[f"{F1},{F}"] = float(S)
        res["strength"][name] = row
        print(name, (F1p, Fp), f"E = {res['excited_MHz'][name]:+.1f} MHz",
              {k: round(v, 4) for k, v in row.items()})
    print("ground (MHz from lowest):", {k: round(v, 3) for k, v in res["ground_MHz"].items()})
    out = ROOT / "results" / "det_r2_line_strengths.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
