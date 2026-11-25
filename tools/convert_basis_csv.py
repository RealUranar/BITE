#!/usr/bin/env python3
"""Convert NoSpherA2 BasisSetGenerator CSV basis sets to Gaussian94 (.gbs).

CSV layout (verified against def2-SVP: H = s(3)+s(1)+p(1); C = s 5,1,1 / p 3,1 / d 1):
    <ElementSymbol>                      one header line per element (blank line ends the block;
                                         an element without data is followed directly by a blank line)
    0, <l>, <exponent>, <coefficient>, <shell index>
  * column 0 is a constant (0), column 1 is the angular momentum l,
  * the LAST column is the shell index within the element: consecutive rows with the
    same index are the primitives of one contracted shell,
  * combined SP shells were unrolled into separate s and p shells by the generator, and
    general contractions appear as separate shells repeating the primitives,
  * coefficients are the Basis Set Exchange coefficients, i.e. they refer to NORMALISED
    primitives (standard basis-set-file convention). No conversion is applied; the numeric
    strings are copied verbatim (cross-checked against BSE def2-SVP gaussian94 output).

Usage: py -3.11 convert_basis_csv.py in.csv out.gbs [--max-z 36] [--name NAME]
"""
import argparse
import os
import sys

SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
           "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
           "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
           "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl "
           "Mc Lv Ts Og").split()
LETTERS = "SPDFGHIKLMN"  # l = 0..10 (no J)


def parse_csv(path):
    """Return {Z: [(l, [(exp, coef), ...]), ...]} with exponent/coefficient kept as strings."""
    data = {}
    current = None
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                current = None
                continue
            if "," not in line:
                if line not in SYMBOLS:
                    raise ValueError(f"{path}:{lineno}: unknown element '{line}'")
                current = []
                data[SYMBOLS.index(line) + 1] = current
                continue
            if current is None:
                raise ValueError(f"{path}:{lineno}: data row outside element block")
            cols = [c.strip() for c in line.split(",")]
            if len(cols) < 5:
                raise ValueError(f"{path}:{lineno}: expected 5 columns")
            l, exp, coef, idx = int(cols[1]), cols[2], cols[3], int(cols[-1])
            if current and current[-1][2] == idx:
                if current[-1][0] != l:
                    raise ValueError(f"{path}:{lineno}: l changes inside shell {idx}")
                current[-1][1].append((exp, coef))
            else:
                current.append((l, [(exp, coef)], idx))
    return {z: [(s[0], s[1]) for s in shells] for z, shells in data.items()}


def write_gbs(data, out_path, name, source, max_z):
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("!----------------------------------------------------------------------\n")
        fh.write(f"! Basis set: {name}\n")
        fh.write(f"! Source: {source} (NoSpherA2 BasisSetGenerator CSV, originating from Basis Set Exchange)\n")
        fh.write(f"! Converted by tools/convert_basis_csv.py, elements Z<={max_z}; coefficients refer to\n")
        fh.write("! normalised primitives (standard convention); SP shells are split into S and P.\n")
        fh.write("!----------------------------------------------------------------------\n\n")
        for z in sorted(data):
            if z > max_z or not data[z]:
                continue
            fh.write(f"{SYMBOLS[z - 1]:<2s}     0\n")
            for l, prims in data[z]:
                fh.write(f"{LETTERS[l]}    {len(prims)}   1.00\n")
                for e, c in prims:
                    fh.write(f"   {e:>20s}   {c:>18s}\n")
            fh.write("****\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("gbs")
    ap.add_argument("--max-z", type=int, default=36)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    data = parse_csv(a.csv)
    name = a.name or os.path.splitext(os.path.basename(a.gbs))[0]
    write_gbs(data, a.gbs, name, os.path.basename(a.csv), a.max_z)
    n = sum(1 for z in data if z <= a.max_z and data[z])
    print(f"{a.gbs}: {n} elements")
    return 0


if __name__ == "__main__":
    sys.exit(main())
