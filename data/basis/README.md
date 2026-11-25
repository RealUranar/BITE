# Bundled basis sets (Gaussian94 .gbs)

Coefficients refer to normalised primitives (standard basis-set-file convention);
shells are listed with l = S P D F G H I; SP shells are split into S and P.

Provenance: all data originate from the Basis Set Exchange (https://www.basissetexchange.org,
Pritchard et al., J. Chem. Inf. Model. 2019, 59, 4814). Please cite the original basis-set papers.

- sto-3g.gbs (H-Kr), cc-pv6z.gbs (H,C,N,O): downloaded directly from BSE (gaussian94 format).
- all others: converted with tools/convert_basis_csv.py from the NoSpherA2 BasisSetGenerator
  CSV files (generated from BSE), restricted to H-Kr (some sets lack elements, e.g. no K in
  cc-pVnZ; cc-pv6z-rifit has only H, He, B-Ne, Al-Ar):
  def2-svp, def2-tzvp, cc-pvdz, cc-pvtz, cc-pvqz, def2-universal-jkfit, def2-svp-rifit,
  def2-tzvp-rifit, cc-pv6z-rifit.
- def2-qzvpp: no orbital-basis CSV available, not bundled.
- The converted def2-SVP (H,C,O) was cross-checked against BSE: exponents identical, coefficients
  agree to < 5e-10.
