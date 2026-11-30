# Timing summary: overnight-2026-11-29

CPU: 13th Gen Intel(R) Core(TM) i9-13900; compiler: clang 22.1.8  (clang-cl, _MSC_VER=1951); arch: x86-64-v3; build: RelWithDebInfo.
Times are the minimum over the repetitions inside one benchmark run; n = number of runs (rounds). Ratio = first side / second side, geometric mean over the runs with a 95 % interval.

## deriv (17 runs)

| case | n | first side, median of minima (s) | second side (s) | ratio | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| deriv/benzene/def2-SVP int1e_ovlp | 17 | 0.0001948 | 0.0003339 | 0.583 | 0.581 .. 0.586 | first faster |
| deriv/benzene/def2-SVP int1e_ipovlp | 17 | 0.0003391 | 0.0005499 | 0.618 | 0.614 .. 0.622 | first faster |
| deriv/benzene/def2-SVP int1e_kin | 17 | 0.0002344 | 0.0006986 | 0.338 | 0.334 .. 0.342 | first faster |
| deriv/benzene/def2-SVP int1e_ipkin | 17 | 0.000882 | 0.001322 | 0.672 | 0.666 .. 0.679 | first faster |
| deriv/benzene/def2-SVP int1e_nuc | 17 | 0.002472 | 0.01328 | 0.186 | 0.186 .. 0.187 | first faster |
| deriv/benzene/def2-SVP int1e_ipnuc | 17 | 0.009668 | 0.02955 | 0.328 | 0.326 .. 0.330 | first faster |
| deriv/benzene/jkfit int2c2e | 17 | 0.003607 | 0.004122 | 0.876 | 0.870 .. 0.882 | first faster |
| deriv/benzene/jkfit int2c2e_ip1 | 17 | 0.008383 | 0.008508 | 0.989 | 0.983 .. 0.995 | first faster |
| deriv/benzene/def2-SVP+jkfit int3c2e | 17 | 0.113 | 0.1461 | 0.774 | 0.773 .. 0.775 | first faster |
| deriv/benzene/def2-SVP+jkfit int3c2e_ip1 | 17 | 0.1999 | 0.3186 | 0.628 | 0.624 .. 0.632 | first faster |
| deriv/benzene/def2-SVP+jkfit int3c2e_ip2 | 17 | 0.2142 | 0.3253 | 0.660 | 0.657 .. 0.664 | first faster |
| deriv/water/cc-pVTZ int2e | 17 | 0.02627 | 0.06067 | 0.433 | 0.431 .. 0.435 | first faster |
| deriv/water/cc-pVTZ int2e_ip1 | 17 | 0.05211 | 0.1342 | 0.388 | 0.386 .. 0.390 | first faster |
| deriv/(pp\|pp) K=1 int2e | 17 | 3.022e-07 | 3.172e-07 | 0.950 | 0.944 .. 0.956 | first faster |
| deriv/(pp\|pp) K=1 int2e_ip1 | 17 | 7.016e-07 | 7.174e-07 | 0.979 | 0.976 .. 0.983 | first faster |
| deriv/(dd\|dd) K=1 int2e | 17 | 2.701e-06 | 3.388e-06 | 0.799 | 0.794 .. 0.804 | first faster |
| deriv/(dd\|dd) K=1 int2e_ip1 | 17 | 6.983e-06 | 1.033e-05 | 0.677 | 0.674 .. 0.680 | first faster |
| deriv/(ff\|ff) K=1 int2e | 17 | 2.073e-05 | 2.733e-05 | 0.760 | 0.757 .. 0.762 | first faster |
| deriv/(ff\|ff) K=1 int2e_ip1 | 17 | 5.132e-05 | 7.637e-05 | 0.673 | 0.670 .. 0.676 | first faster |
| deriv/(dd\|f) K=1 int3c2e | 17 | 1.106e-06 | 9.19e-07 | 1.206 | 1.199 .. 1.213 | first slower |
| deriv/(dd\|f) K=1 int3c2e_ip1 | 17 | 4.86e-06 | 2.792e-06 | 1.746 | 1.737 .. 1.754 | first slower |
| deriv/(dd\|f) K=1 int3c2e_ip2 | 17 | 2.1e-06 | 2.887e-06 | 0.729 | 0.725 .. 0.733 | first faster |
| deriv/(ff\|g) K=1 int3c2e | 17 | 5.624e-06 | 5.276e-06 | 1.065 | 1.060 .. 1.069 | first slower |
| deriv/(ff\|g) K=1 int3c2e_ip1 | 17 | 2.594e-05 | 1.306e-05 | 1.983 | 1.978 .. 1.988 | first slower |
| deriv/(ff\|g) K=1 int3c2e_ip2 | 17 | 9.197e-06 | 1.317e-05 | 0.699 | 0.696 .. 0.701 | first faster |
| deriv/(dp\|h) K=1 int3c2e | 17 | 8.608e-07 | 2.24e-06 | 0.388 | 0.384 .. 0.393 | first faster |
| deriv/(dp\|h) K=1 int3c2e_ip1 | 17 | 2.81e-06 | 6.549e-06 | 0.429 | 0.428 .. 0.431 | first faster |
| deriv/(dp\|h) K=1 int3c2e_ip2 | 17 | 1.661e-06 | 6.604e-06 | 0.252 | 0.251 .. 0.254 | first faster |
| deriv/(pp\|pp) K=3 int2e | 17 | 4.929e-06 | 1.54e-05 | 0.321 | 0.320 .. 0.322 | first faster |
| deriv/(pp\|pp) K=3 int2e_ip1 | 17 | 9.667e-06 | 2.856e-05 | 0.338 | 0.338 .. 0.339 | first faster |
| deriv/(dd\|dd) K=3 int2e | 17 | 0.0001043 | 0.0001878 | 0.556 | 0.555 .. 0.558 | first faster |
| deriv/(dd\|dd) K=3 int2e_ip1 | 17 | 0.0001883 | 0.0004775 | 0.395 | 0.394 .. 0.396 | first faster |
| deriv/(ff\|ff) K=3 int2e | 17 | 0.001044 | 0.001913 | 0.544 | 0.542 .. 0.546 | first faster |
| deriv/(ff\|ff) K=3 int2e_ip1 | 17 | 0.001729 | 0.004407 | 0.393 | 0.391 .. 0.394 | first faster |
| deriv/(dd\|f) K=3 int3c2e | 17 | 9.85e-06 | 1.765e-05 | 0.564 | 0.549 .. 0.579 | first faster |
| deriv/(dd\|f) K=3 int3c2e_ip1 | 17 | 3.761e-05 | 4.786e-05 | 0.786 | 0.785 .. 0.788 | first faster |
| deriv/(dd\|f) K=3 int3c2e_ip2 | 17 | 1.612e-05 | 5.097e-05 | 0.316 | 0.316 .. 0.317 | first faster |
| deriv/(ff\|g) K=3 int3c2e | 17 | 5.142e-05 | 0.0001259 | 0.409 | 0.408 .. 0.410 | first faster |
| deriv/(ff\|g) K=3 int3c2e_ip1 | 17 | 0.0002354 | 0.0002439 | 0.968 | 0.961 .. 0.976 | first faster |
| deriv/(ff\|g) K=3 int3c2e_ip2 | 17 | 7.786e-05 | 0.0002462 | 0.316 | 0.314 .. 0.317 | first faster |
| deriv/(dp\|h) K=3 int3c2e | 17 | 7.247e-06 | 2.172e-05 | 0.333 | 0.331 .. 0.335 | first faster |
| deriv/(dp\|h) K=3 int3c2e_ip1 | 17 | 2.157e-05 | 5.234e-05 | 0.416 | 0.408 .. 0.424 | first faster |
| deriv/(dp\|h) K=3 int3c2e_ip2 | 17 | 1.23e-05 | 5.374e-05 | 0.229 | 0.228 .. 0.230 | first faster |
| deriv/benzene/def2-SVP overlap @8t | 17 | 5.2e-05 | 5.69e-05 | 0.879 | 0.813 .. 0.949 | first faster |
| deriv/benzene/def2-SVP overlap_deriv @8t | 17 | 8.41e-05 | 0.0002362 | 0.358 | 0.322 .. 0.397 | first faster |
| deriv/benzene/def2-SVP kinetic @8t | 17 | 5.34e-05 | 8.38e-05 | 0.606 | 0.551 .. 0.667 | first faster |
| deriv/benzene/def2-SVP kinetic_deriv @8t | 17 | 0.0001219 | 0.000362 | 0.328 | 0.297 .. 0.362 | first faster |
| deriv/benzene/def2-SVP nuclear @8t | 17 | 0.0002037 | 0.001083 | 0.189 | 0.185 .. 0.194 | first faster |
| deriv/benzene/def2-SVP nuclear_deriv @8t | 17 | 0.0007557 | 0.004625 | 0.162 | 0.157 .. 0.169 | first faster |
| deriv/benzene/jkfit coulomb_2c @8t | 17 | 0.000433 | 0.001328 | 0.326 | 0.314 .. 0.338 | first faster |
| deriv/benzene/jkfit coulomb_2c_deriv @8t | 17 | 0.0007995 | 0.002261 | 0.360 | 0.351 .. 0.370 | first faster |
| deriv/benzene/def2-SVP+jkfit coulomb_3c @8t | 17 | 0.00517 | 0.01251 | 0.403 | 0.388 .. 0.419 | first faster |
| deriv/benzene/def2-SVP+jkfit coulomb_3c_deriv_orb @8t | 17 | 0.02692 | 0.05759 | 0.485 | 0.467 .. 0.505 | first faster |
| deriv/benzene/def2-SVP+jkfit coulomb_3c_deriv_aux @8t | 17 | 0.02277 | 0.03085 | 0.743 | 0.710 .. 0.778 | first faster |
| deriv/benzene/def2-SVP+jkfit coulomb_3c_gradient (RI-J) @8t | 17 | 0.01153 | 0.09219 | 0.123 | 0.117 .. 0.129 | first faster |
| deriv/water/cc-pVTZ coulomb_4c @8t | 17 | 0.007573 | 0.01385 | 0.559 | 0.541 .. 0.578 | first faster |
| deriv/water/cc-pVTZ coulomb_4c_deriv @8t | 17 | 0.04457 | 0.09003 | 0.462 | 0.441 .. 0.484 | first faster |
| deriv/water/cc-pVTZ coulomb_4c_gradient J+K @1t | 17 | 0.08931 | 0.5396 | 0.169 | 0.165 .. 0.174 | first faster |
| deriv/water/cc-pVTZ coulomb_4c_gradient J+K new vs old @1t | 17 | 0.08919 | 0.1465 | 0.610 | 0.603 .. 0.617 | first faster |
| deriv/water/cc-pVTZ coulomb_4c_gradient J+K @8t | 17 | 0.01366 | 0.09581 | 0.145 | 0.139 .. 0.152 | first faster |
| deriv/water/cc-pVTZ coulomb_4c_gradient J+K new vs old @8t | 17 | 0.01923 | 0.03283 | 0.610 | 0.583 .. 0.638 | first faster |
| deriv/benzene/def2-SVP coulomb_4c_gradient J+K @1t | 17 | 1.654 | 6.383 | 0.258 | 0.254 .. 0.261 | first faster |
| deriv/benzene/def2-SVP coulomb_4c_gradient J+K new vs old @1t | 17 | 1.647 | 1.851 | 0.895 | 0.890 .. 0.899 | first faster |
| deriv/benzene/def2-SVP coulomb_4c_gradient J+K @8t | 17 | 0.3126 | 1.466 | 0.214 | 0.206 .. 0.222 | first faster |
| deriv/benzene/def2-SVP coulomb_4c_gradient J+K new vs old @8t | 17 | 0.3647 | 0.4063 | 0.892 | 0.874 .. 0.911 | first faster |

## scf (15 runs)

| case | n | first side, median of minima (s) | second side (s) | ratio | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| scf/ao_values benzene/def2-SVP d0 all vs scalar-ref | 15 | 0.00309 | 0.01612 | 0.192 | 0.190 .. 0.194 | first faster |
| scf/ao_values benzene/def2-SVP d1 all vs scalar-ref | 15 | 0.005754 | 0.02217 | 0.260 | 0.259 .. 0.261 | first faster |
| scf/ao_values benzene/def2-SVP d2 all vs scalar-ref | 15 | 0.01039 | 0.03768 | 0.276 | 0.275 .. 0.278 | first faster |
| scf/ao_values benzene/def2-SVP d0 list vs scalar-ref | 15 | 0.002752 | 0.01384 | 0.198 | 0.197 .. 0.200 | first faster |
| scf/ao_values benzene/def2-SVP d1 list vs scalar-ref | 15 | 0.004952 | 0.01949 | 0.254 | 0.254 .. 0.255 | first faster |
| scf/ao_values benzene/def2-SVP d2 list vs scalar-ref | 15 | 0.009192 | 0.03374 | 0.275 | 0.273 .. 0.277 | first faster |
| scf/ao_values benzene/def2-TZVP d0 all vs scalar-ref | 15 | 0.005213 | 0.0282 | 0.185 | 0.184 .. 0.185 | first faster |
| scf/ao_values benzene/def2-TZVP d1 all vs scalar-ref | 15 | 0.01018 | 0.04042 | 0.254 | 0.251 .. 0.258 | first faster |
| scf/ao_values benzene/def2-TZVP d2 all vs scalar-ref | 15 | 0.02044 | 0.07362 | 0.278 | 0.277 .. 0.280 | first faster |
| scf/ao_values benzene/def2-TZVP d0 list vs scalar-ref | 15 | 0.004401 | 0.02298 | 0.192 | 0.191 .. 0.193 | first faster |
| scf/ao_values benzene/def2-TZVP d1 list vs scalar-ref | 15 | 0.00874 | 0.03434 | 0.256 | 0.254 .. 0.259 | first faster |
| scf/ao_values benzene/def2-TZVP d2 list vs scalar-ref | 15 | 0.01907 | 0.06361 | 0.299 | 0.298 .. 0.301 | first faster |
| scf/ao_values decane/def2-SVP d0 all vs scalar-ref | 15 | 0.019 | 0.102 | 0.187 | 0.186 .. 0.187 | first faster |
| scf/ao_values decane/def2-SVP d1 all vs scalar-ref | 15 | 0.03644 | 0.1399 | 0.261 | 0.260 .. 0.263 | first faster |
| scf/ao_values decane/def2-SVP d2 all vs scalar-ref | 15 | 0.06435 | 0.2357 | 0.274 | 0.273 .. 0.275 | first faster |
| scf/ao_values decane/def2-SVP d0 list vs scalar-ref | 15 | 0.01206 | 0.06161 | 0.196 | 0.195 .. 0.197 | first faster |
| scf/ao_values decane/def2-SVP d1 list vs scalar-ref | 15 | 0.02222 | 0.08568 | 0.260 | 0.259 .. 0.261 | first faster |
| scf/ao_values decane/def2-SVP d2 list vs scalar-ref | 15 | 0.04223 | 0.1467 | 0.289 | 0.287 .. 0.291 | first faster |
| scf/contract_point_potential benzene/def2-SVP 200pt vs dense @1t | 15 | 0.006758 | 0.01053 | 0.641 | 0.614 .. 0.670 | first faster |
| scf/contract_point_potential benzene/def2-SVP 200pt vs dense @8t | 15 | 0.004336 | 0.006826 | 0.653 | 0.636 .. 0.671 | first faster |
| scf/contract_point_potential benzene/def2-SVP 20000pt @1t | 15 | 0.6713 | - | - | - | - |
| scf/contract_point_potential benzene/def2-SVP 20000pt @8t | 15 | 0.1009 | - | - | - | - |
| scf/b_tensor_packed benzene/def2-SVP+jkfit vs coulomb_3c_packed @1t | 15 | 0.06433 | 0.03063 | 2.102 | 2.019 .. 2.188 | first slower |
| scf/b_tensor_packed benzene/def2-SVP+jkfit vs coulomb_3c_packed @8t | 15 | 0.01032 | 0.005208 | 2.020 | 1.933 .. 2.110 | first slower |
| scf/coulomb_4c_gradient J+K water/cc-pVTZ vs dense @1t | 15 | 0.091 | 0.2496 | 0.365 | 0.357 .. 0.373 | first faster |
| scf/coulomb_4c_gradient J+K water/cc-pVTZ vs dense @8t | 15 | 0.01442 | 0.04549 | 0.325 | 0.314 .. 0.335 | first faster |
| scf/coulomb_4c_gradient J+K benzene/def2-SVP @1t | 15 | 1.658 | - | - | - | - |
| scf/coulomb_4c_gradient J+K benzene/def2-SVP @8t | 15 | 0.3187 | - | - | - | - |
| scf/build_jk nonsymmetric_k benzene/def2-SVP vs symmetric_k @1t | 15 | 0.4785 | 0.4739 | 1.011 | 0.992 .. 1.030 | no difference |
| scf/build_jk nonsymmetric_k benzene/def2-SVP vs symmetric_k @8t | 15 | 0.0793 | 0.0903 | 0.877 | 0.827 .. 0.931 | first faster |
| scf/stored_jk build water/cc-pVTZ @1t | 15 | 0.06255 | - | - | - | - |
| scf/stored_jk build water/cc-pVTZ @8t | 15 | 0.007663 | - | - | - | - |
| scf/stored_jk contract D water/cc-pVTZ vs build_jk @1t | 15 | 0.004818 | 0.04588 | 0.109 | 0.102 .. 0.116 | first faster |
| scf/stored_jk contract D water/cc-pVTZ vs build_jk @8t | 15 | 0.001285 | 0.007279 | 0.173 | 0.161 .. 0.186 | first faster |
| scf/stored_jk contract dD water/cc-pVTZ vs build_jk @1t | 15 | 0.004534 | 0.04336 | 0.105 | 0.100 .. 0.110 | first faster |
| scf/stored_jk contract dD water/cc-pVTZ vs build_jk @8t | 15 | 0.00125 | 0.007157 | 0.177 | 0.168 .. 0.187 | first faster |
| scf/stored_jk build benzene/def2-SVP @1t | 15 | 0.4277 | - | - | - | - |
| scf/stored_jk build benzene/def2-SVP @8t | 15 | 0.07751 | - | - | - | - |
| scf/stored_jk contract D benzene/def2-SVP vs build_jk @1t | 15 | 0.06153 | 0.4769 | 0.127 | 0.124 .. 0.131 | first faster |
| scf/stored_jk contract D benzene/def2-SVP vs build_jk @8t | 15 | 0.01021 | 0.08327 | 0.124 | 0.120 .. 0.129 | first faster |
| scf/stored_jk contract dD benzene/def2-SVP vs build_jk @1t | 15 | 0.05384 | 0.4156 | 0.130 | 0.128 .. 0.133 | first faster |
| scf/stored_jk contract dD benzene/def2-SVP vs build_jk @8t | 15 | 0.009708 | 0.07169 | 0.132 | 0.127 .. 0.137 | first faster |
| scf/invert_lower n=1000 vs forward-substitution @1t | 15 | 0.01265 | 0.03401 | 0.458 | 0.403 .. 0.520 | first faster |
| scf/invert_lower n=1000 vs forward-substitution @8t | 15 | 0.005217 | 0.03135 | 0.161 | 0.153 .. 0.169 | first faster |
| scf/invert_lower n=3000 vs forward-substitution @1t | 15 | 0.1659 | 0.9923 | 0.166 | 0.163 .. 0.169 | first faster |
| scf/invert_lower n=3000 vs forward-substitution @8t | 15 | 0.04555 | 1.041 | 0.043 | 0.042 .. 0.044 | first faster |
| scf/pnucp benzene/def2-svp vs nuclear @1t | 15 | 0.002955 | 0.001308 | 2.217 | 2.109 .. 2.330 | first slower |
| scf/pnucp benzene/def2-svp vs nuclear @8t | 15 | 0.0004619 | 0.0002233 | 2.142 | 2.119 .. 2.165 | first slower |
| scf/pnucp benzene/def2-tzvp vs nuclear @1t | 15 | 0.009173 | 0.00376 | 2.544 | 2.371 .. 2.730 | first slower |
| scf/pnucp benzene/def2-tzvp vs nuclear @8t | 15 | 0.001819 | 0.000768 | 2.366 | 2.339 .. 2.394 | first slower |
| scf/build_jk scaling water18/def2-SVP @1t | 15 | 23.84 | - | - | - | - |
| scf/build_jk scaling water18/def2-SVP @2t | 15 | 13.44 | - | - | - | - |
| scf/build_jk scaling water18/def2-SVP @4t | 15 | 8.045 | - | - | - | - |
| scf/build_jk scaling water18/def2-SVP @8t | 15 | 5.453 | - | - | - | - |
| scf/build_jk scaling water18/def2-SVP @16t | 15 | 3.759 | - | - | - | - |
| scf/build_jk scaling water18/def2-SVP @24t | 15 | 3.141 | - | - | - | - |
| scf/build_jk scaling water18/def2-SVP @32t | 15 | 2.779 | - | - | - | - |
| scf/build_jk scaling eicosane/def2-SVP @1t | 15 | 27.07 | - | - | - | - |
| scf/build_jk scaling eicosane/def2-SVP @2t | 15 | 15.31 | - | - | - | - |
| scf/build_jk scaling eicosane/def2-SVP @4t | 15 | 9.218 | - | - | - | - |
| scf/build_jk scaling eicosane/def2-SVP @8t | 15 | 6.23 | - | - | - | - |
| scf/build_jk scaling eicosane/def2-SVP @16t | 15 | 4.389 | - | - | - | - |
| scf/build_jk scaling eicosane/def2-SVP @24t | 15 | 3.673 | - | - | - | - |
| scf/build_jk scaling eicosane/def2-SVP @32t | 15 | 3.243 | - | - | - | - |
| scf/build_jk scaling decane/def2-SVP @1t | 15 | 5.495 | - | - | - | - |
| scf/build_jk scaling decane/def2-SVP @2t | 15 | 3.038 | - | - | - | - |
| scf/build_jk scaling decane/def2-SVP @4t | 15 | 1.837 | - | - | - | - |
| scf/build_jk scaling decane/def2-SVP @8t | 15 | 1.243 | - | - | - | - |
| scf/build_jk scaling decane/def2-SVP @16t | 15 | 0.877 | - | - | - | - |
| scf/build_jk scaling decane/def2-SVP @24t | 15 | 0.7435 | - | - | - | - |
| scf/build_jk scaling decane/def2-SVP @32t | 15 | 0.6593 | - | - | - | - |
| scf/pnucp A/B benzene/def2-svp vs old @1t | 15 | 0.008956 | 0.01532 | 0.588 | 0.584 .. 0.593 | first faster |
| scf/pnucp A/B benzene/def2-svp vs nuclear @1t | 15 | 0.008956 | 0.003913 | 2.280 | 2.250 .. 2.311 | first slower |
| scf/pnucp A/B benzene/def2-svp vs old @8t | 15 | 0.001101 | 0.002027 | 0.546 | 0.537 .. 0.555 | first faster |
| scf/pnucp A/B benzene/def2-svp vs nuclear @8t | 15 | 0.001101 | 0.0005255 | 2.117 | 2.086 .. 2.148 | first slower |
| scf/pnucp A/B benzene/def2-tzvp vs old @1t | 15 | 0.01638 | 0.02571 | 0.626 | 0.563 .. 0.696 | first faster |
| scf/pnucp A/B benzene/def2-tzvp vs nuclear @1t | 15 | 0.01638 | 0.005858 | 2.668 | 2.395 .. 2.971 | first slower |
| scf/pnucp A/B benzene/def2-tzvp vs old @8t | 15 | 0.001787 | 0.003327 | 0.548 | 0.528 .. 0.568 | first faster |
| scf/pnucp A/B benzene/def2-tzvp vs nuclear @8t | 15 | 0.001787 | 0.0007623 | 2.393 | 2.316 .. 2.471 | first slower |
| scf/ao_values benzene/def2-SVP d0 vs old @1t | 15 | 0.03382 | 0.03742 | 0.892 | 0.842 .. 0.944 | first faster |
| scf/ao_values benzene/def2-SVP d1 vs old @1t | 15 | 0.06192 | 0.07351 | 0.831 | 0.807 .. 0.855 | first faster |
| scf/ao_values benzene/def2-SVP d2 vs old @1t | 15 | 0.1198 | 0.1499 | 0.787 | 0.773 .. 0.801 | first faster |
| scf/ao_values threads water18/def2-SVP d1 buf @1t | 15 | 0.4956 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 buf @4t | 15 | 0.628 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 buf @8t | 15 | 0.8285 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 buf @16t | 15 | 1.468 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 buf @24t | 15 | 2.045 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 fresh @1t | 15 | 1.013 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 fresh @4t | 15 | 1.315 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 fresh @8t | 15 | 1.873 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 fresh @16t | 15 | 3.413 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 fresh @24t | 15 | 5.065 | - | - | - | - |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs old @1t | 15 | 0.06275 | 0.06397 | 0.991 | 0.966 .. 1.017 | no difference |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs v1 @1t | 15 | 0.06275 | 0.06325 | 1.006 | 0.980 .. 1.032 | no difference |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs coulomb_3c_packed @1t | 15 | 0.06275 | 0.02994 | 2.077 | 2.003 .. 2.154 | first slower |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs old @8t | 15 | 0.009738 | 0.009434 | 1.002 | 0.951 .. 1.055 | no difference |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs v1 @8t | 15 | 0.009738 | 0.009946 | 0.970 | 0.920 .. 1.022 | no difference |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs coulomb_3c_packed @8t | 15 | 0.009738 | 0.005088 | 1.885 | 1.797 .. 1.977 | first slower |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs old @16t | 15 | 0.009344 | 0.008683 | 1.080 | 1.044 .. 1.117 | first slower |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs v1 @16t | 15 | 0.009344 | 0.009474 | 1.007 | 0.955 .. 1.063 | no difference |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs coulomb_3c_packed @16t | 15 | 0.009344 | 0.004523 | 2.080 | 1.998 .. 2.166 | first slower |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs old @1t | 15 | 0.06168 | 0.06334 | 0.975 | 0.953 .. 0.997 | first faster |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs v1 @1t | 15 | 0.06168 | 0.06437 | 0.957 | 0.933 .. 0.981 | first faster |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs batched @1t | 15 | 0.06168 | 0.06398 | 0.970 | 0.946 .. 0.994 | first faster |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs coulomb_3c_pairs @1t | 15 | 0.06168 | 0.02955 | 2.072 | 1.985 .. 2.163 | first slower |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs old @8t | 15 | 0.0101 | 0.01072 | 0.923 | 0.871 .. 0.978 | first faster |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs v1 @8t | 15 | 0.0101 | 0.01117 | 0.880 | 0.837 .. 0.924 | first faster |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs batched @8t | 15 | 0.0101 | 0.01205 | 0.825 | 0.773 .. 0.880 | first faster |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs coulomb_3c_pairs @8t | 15 | 0.0101 | 0.005052 | 1.957 | 1.802 .. 2.126 | first slower |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs old @16t | 15 | 0.00867 | 0.00947 | 0.950 | 0.914 .. 0.987 | first faster |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs v1 @16t | 15 | 0.00867 | 0.009603 | 0.924 | 0.882 .. 0.968 | first faster |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs batched @16t | 15 | 0.00867 | 0.01394 | 0.647 | 0.611 .. 0.685 | first faster |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs coulomb_3c_pairs @16t | 15 | 0.00867 | 0.004687 | 1.905 | 1.789 .. 2.028 | first slower |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs old @1t | 15 | 0.6881 | 0.8318 | 0.832 | 0.822 .. 0.841 | first faster |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs v1 @1t | 15 | 0.6881 | 0.7105 | 0.972 | 0.963 .. 0.981 | first faster |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs coulomb_3c_packed @1t | 15 | 0.6881 | 0.2053 | 3.380 | 3.333 .. 3.429 | first slower |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs old @8t | 15 | 0.1334 | 0.1864 | 0.696 | 0.672 .. 0.720 | first faster |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs v1 @8t | 15 | 0.1334 | 0.1715 | 0.776 | 0.748 .. 0.804 | first faster |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs coulomb_3c_packed @8t | 15 | 0.1334 | 0.0484 | 2.782 | 2.676 .. 2.892 | first slower |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs old @16t | 15 | 0.1227 | 0.158 | 0.783 | 0.758 .. 0.809 | first faster |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs v1 @16t | 15 | 0.1227 | 0.1403 | 0.877 | 0.853 .. 0.901 | first faster |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs coulomb_3c_packed @16t | 15 | 0.1227 | 0.0396 | 3.111 | 3.022 .. 3.203 | first slower |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs old @1t | 15 | 0.6747 | 0.7007 | 0.973 | 0.963 .. 0.983 | first faster |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs v1 @1t | 15 | 0.6747 | 0.6929 | 0.972 | 0.962 .. 0.983 | first faster |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs batched @1t | 15 | 0.6747 | 0.7194 | 0.942 | 0.934 .. 0.951 | first faster |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs coulomb_3c_pairs @1t | 15 | 0.6747 | 0.2005 | 3.401 | 3.358 .. 3.444 | first slower |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs old @8t | 15 | 0.1282 | 0.164 | 0.787 | 0.733 .. 0.844 | first faster |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs v1 @8t | 15 | 0.1282 | 0.1659 | 0.796 | 0.751 .. 0.843 | first faster |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs batched @8t | 15 | 0.1282 | 0.1525 | 0.842 | 0.795 .. 0.891 | first faster |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs coulomb_3c_pairs @8t | 15 | 0.1282 | 0.04565 | 2.814 | 2.632 .. 3.010 | first slower |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs old @16t | 15 | 0.1172 | 0.1309 | 0.906 | 0.871 .. 0.943 | first faster |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs v1 @16t | 15 | 0.1172 | 0.1325 | 0.891 | 0.852 .. 0.932 | first faster |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs batched @16t | 15 | 0.1172 | 0.1333 | 0.891 | 0.859 .. 0.924 | first faster |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs coulomb_3c_pairs @16t | 15 | 0.1172 | 0.03773 | 3.159 | 3.027 .. 3.297 | first slower |
| scf/b_tensor_packed A/B eicosane/def2-SVP+jkfit vs old @1t | 15 | 5.338 | 11.36 | 0.469 | 0.468 .. 0.471 | first faster |
| scf/b_tensor_packed A/B eicosane/def2-SVP+jkfit vs v1 @1t | 15 | 5.338 | 6.153 | 0.867 | 0.864 .. 0.870 | first faster |
| scf/b_tensor_packed A/B eicosane/def2-SVP+jkfit vs coulomb_3c_packed @1t | 15 | 5.338 | 0.8983 | 5.927 | 5.880 .. 5.975 | first slower |
| scf/b_tensor_packed A/B eicosane/def2-SVP+jkfit vs old @8t | 15 | 1.298 | 2.555 | 0.505 | 0.498 .. 0.513 | first faster |
| scf/b_tensor_packed A/B eicosane/def2-SVP+jkfit vs v1 @8t | 15 | 1.298 | 1.402 | 0.924 | 0.908 .. 0.939 | first faster |
| scf/b_tensor_packed A/B eicosane/def2-SVP+jkfit vs coulomb_3c_packed @8t | 15 | 1.298 | 0.2172 | 5.933 | 5.791 .. 6.078 | first slower |
| scf/b_tensor_packed A/B eicosane/def2-SVP+jkfit vs old @16t | 15 | 1.077 | 2.067 | 0.520 | 0.515 .. 0.526 | first faster |
| scf/b_tensor_packed A/B eicosane/def2-SVP+jkfit vs v1 @16t | 15 | 1.077 | 1.159 | 0.931 | 0.921 .. 0.940 | first faster |
| scf/b_tensor_packed A/B eicosane/def2-SVP+jkfit vs coulomb_3c_packed @16t | 15 | 1.077 | 0.1795 | 5.956 | 5.811 .. 6.105 | first slower |
| scf/b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs old @1t | 15 | 5.172 | 6.026 | 0.863 | 0.858 .. 0.868 | first faster |
| scf/b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs v1 @1t | 15 | 5.172 | 6.032 | 0.862 | 0.857 .. 0.867 | first faster |
| scf/b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs batched @1t | 15 | 5.172 | 6.339 | 0.819 | 0.815 .. 0.823 | first faster |
| scf/b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs coulomb_3c_pairs @1t | 15 | 5.172 | 0.8672 | 5.997 | 5.934 .. 6.062 | first slower |
| scf/b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs old @8t | 15 | 1.243 | 1.357 | 0.909 | 0.897 .. 0.922 | first faster |
| scf/b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs v1 @8t | 15 | 1.243 | 1.354 | 0.913 | 0.900 .. 0.926 | first faster |
| scf/b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs batched @8t | 15 | 1.243 | 1.386 | 0.886 | 0.870 .. 0.903 | first faster |
| scf/b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs coulomb_3c_pairs @8t | 15 | 1.243 | 0.1962 | 6.317 | 6.132 .. 6.507 | first slower |
| scf/b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs old @16t | 15 | 1.019 | 1.117 | 0.910 | 0.896 .. 0.924 | first faster |
| scf/b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs v1 @16t | 15 | 1.019 | 1.106 | 0.922 | 0.906 .. 0.938 | first faster |
| scf/b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs batched @16t | 15 | 1.019 | 1.131 | 0.903 | 0.888 .. 0.918 | first faster |
| scf/b_tensor_pairs A/B eicosane/def2-SVP+jkfit vs coulomb_3c_pairs @16t | 15 | 1.019 | 0.1596 | 6.395 | 6.285 .. 6.508 | first slower |
| scf/ecp RbH/def2-SVP+ECP (29 bf) vs noscr @1t | 15 | 0.03456 | 0.03379 | 1.020 | 0.971 .. 1.072 | no difference |
| scf/ecp RbH/def2-SVP+ECP (29 bf) vs noscr @8t | 15 | 0.01009 | 0.01047 | 0.984 | 0.922 .. 1.050 | no difference |
| scf/ecp_gradient RbH/def2-SVP+ECP (29 bf) vs noscr @1t | 15 | 0.1327 | 0.1283 | 1.021 | 0.993 .. 1.049 | no difference |
| scf/ecp_gradient RbH/def2-SVP+ECP (29 bf) vs noscr @8t | 15 | 0.04893 | 0.04984 | 0.963 | 0.862 .. 1.076 | no difference |
| scf/ecp CH3I/def2-SVP+ECP (55 bf) vs noscr @1t | 15 | 0.3348 | 0.3267 | 1.012 | 0.991 .. 1.034 | no difference |
| scf/ecp CH3I/def2-SVP+ECP (55 bf) vs noscr @8t | 15 | 0.08408 | 0.09835 | 0.885 | 0.811 .. 0.965 | first faster |
| scf/ecp_gradient CH3I/def2-SVP+ECP (55 bf) vs noscr @1t | 15 | 1.415 | 1.413 | 1.005 | 0.995 .. 1.014 | no difference |
| scf/ecp_gradient CH3I/def2-SVP+ECP (55 bf) vs noscr @8t | 15 | 0.4263 | 0.4495 | 0.942 | 0.903 .. 0.982 | first faster |
| scf/StoredJK contract J water/cc-pVTZ @1t | 15 | 0.00244 | - | - | - | - |
| scf/StoredJK contract J water/cc-pVTZ @8t | 15 | 0.0004087 | - | - | - | - |
| scf/StoredJK contract K water/cc-pVTZ vs old @1t | 15 | 0.005083 | 0.00592 | 0.856 | 0.853 .. 0.860 | first faster |
| scf/StoredJK contract K water/cc-pVTZ vs old @8t | 15 | 0.000809 | 0.0008872 | 0.900 | 0.866 .. 0.936 | first faster |
| scf/StoredJK contract J+K water/cc-pVTZ vs old @1t | 15 | 0.007559 | 0.008539 | 0.892 | 0.887 .. 0.898 | first faster |
| scf/StoredJK contract J+K water/cc-pVTZ vs old @8t | 15 | 0.00115 | 0.001254 | 0.935 | 0.905 .. 0.965 | first faster |
| scf/StoredJK contract nonsymmetric_k symmetric D water/cc-pVTZ vs nsk off @1t | 15 | 0.007945 | 0.008015 | 0.995 | 0.988 .. 1.001 | no difference |
| scf/StoredJK contract nonsymmetric_k symmetric D water/cc-pVTZ vs nsk off @8t | 15 | 0.001201 | 0.001181 | 1.011 | 0.992 .. 1.030 | no difference |
| scf/StoredJK contract J benzene/def2-SVP @1t | 15 | 0.03962 | - | - | - | - |
| scf/StoredJK contract J benzene/def2-SVP @8t | 15 | 0.005305 | - | - | - | - |
| scf/StoredJK contract K benzene/def2-SVP vs old @1t | 15 | 0.04799 | 0.05987 | 0.793 | 0.760 .. 0.827 | first faster |
| scf/StoredJK contract K benzene/def2-SVP vs old @8t | 15 | 0.006962 | 0.00879 | 0.795 | 0.772 .. 0.819 | first faster |
| scf/StoredJK contract J+K benzene/def2-SVP vs old @1t | 15 | 0.06689 | 0.07843 | 0.841 | 0.806 .. 0.878 | first faster |
| scf/StoredJK contract J+K benzene/def2-SVP vs old @8t | 15 | 0.009398 | 0.0113 | 0.835 | 0.806 .. 0.866 | first faster |
| scf/StoredJK contract nonsymmetric_k symmetric D benzene/def2-SVP vs nsk off @1t | 15 | 0.06707 | 0.06391 | 1.037 | 1.004 .. 1.071 | first slower |
| scf/StoredJK contract nonsymmetric_k symmetric D benzene/def2-SVP vs nsk off @8t | 15 | 0.009547 | 0.009802 | 0.982 | 0.947 .. 1.017 | no difference |
| scf/pointpot contract benzene/def2-SVP 4000pt vs old @1t | 15 | 0.132 | 0.5157 | 0.255 | 0.252 .. 0.259 | first faster |
| scf/pointpot contract benzene/def2-SVP 4000pt vs v1 @1t | 15 | 0.132 | 0.2331 | 0.560 | 0.539 .. 0.583 | first faster |
| scf/pointpot contract benzene/def2-SVP 4000pt vs old @8t | 15 | 0.02242 | 0.1046 | 0.236 | 0.216 .. 0.258 | first faster |
| scf/pointpot contract benzene/def2-SVP 4000pt vs v1 @8t | 15 | 0.02242 | 0.05096 | 0.464 | 0.425 .. 0.506 | first faster |
| scf/pointpot contract decane/def2-SVP 4000pt vs old @1t | 15 | 0.4836 | 1.751 | 0.280 | 0.273 .. 0.286 | first faster |
| scf/pointpot contract decane/def2-SVP 4000pt vs v1 @1t | 15 | 0.4836 | 0.8347 | 0.577 | 0.552 .. 0.602 | first faster |
| scf/pointpot contract decane/def2-SVP 4000pt vs old @8t | 15 | 0.08817 | 0.4021 | 0.225 | 0.214 .. 0.237 | first faster |
| scf/pointpot contract decane/def2-SVP 4000pt vs v1 @8t | 15 | 0.08817 | 0.1967 | 0.461 | 0.437 .. 0.486 | first faster |
| scf/pointpot dense benzene/def2-SVP 100pt vs old @1t | 15 | 0.006585 | 0.01689 | 0.385 | 0.374 .. 0.397 | first faster |
| scf/pointpot dense benzene/def2-SVP 100pt vs v1 @1t | 15 | 0.006585 | 0.009421 | 0.669 | 0.638 .. 0.700 | first faster |
| scf/pointpot dense benzene/def2-SVP 100pt vs old @8t | 15 | 0.005937 | 0.01763 | 0.371 | 0.326 .. 0.421 | first faster |
| scf/pointpot dense benzene/def2-SVP 100pt vs v1 @8t | 15 | 0.005937 | 0.01043 | 0.650 | 0.599 .. 0.706 | first faster |
| scf/night ecp 12xCH3I/def2-SVP+ECP (660 bf) vs noscreen @1t | 15 | 8.508 | 9.794 | 0.869 | 0.863 .. 0.876 | first faster |
| scf/night ecp 12xCH3I/def2-SVP+ECP (660 bf) vs noscreen @8t | 15 | 1.899 | 2.193 | 0.868 | 0.860 .. 0.877 | first faster |
| scf/night ecp_gradient 12xCH3I/def2-SVP+ECP (660 bf) vs noscreen @1t | 15 | 36.78 | 41.27 | 0.888 | 0.881 .. 0.896 | first faster |
| scf/night ecp_gradient 12xCH3I/def2-SVP+ECP (660 bf) vs noscreen @8t | 15 | 8.109 | 9.022 | 0.892 | 0.888 .. 0.895 | first faster |
| scf/night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs old @1t | 15 | 6.277 | 8.567 | 0.733 | 0.732 .. 0.735 | first faster |
| scf/night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs coulomb_3c_packed @1t | 15 | 6.277 | 1.121 | 5.602 | 5.574 .. 5.630 | first slower |
| scf/night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs old @8t | 15 | 1.505 | 1.913 | 0.787 | 0.779 .. 0.796 | first faster |
| scf/night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs coulomb_3c_packed @8t | 15 | 1.505 | 0.2575 | 5.845 | 5.691 .. 6.004 | first slower |
| scf/night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs old @16t | 15 | 1.229 | 1.572 | 0.780 | 0.769 .. 0.791 | first faster |
| scf/night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs coulomb_3c_packed @16t | 15 | 1.229 | 0.2015 | 6.083 | 5.999 .. 6.168 | first slower |
| scf/night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs old @32t | 15 | 0.9374 | 1.371 | 0.684 | 0.678 .. 0.691 | first faster |
| scf/night b_tensor_packed A/B sucrose/def2-SVP+jkfit vs coulomb_3c_packed @32t | 15 | 0.9374 | 0.1595 | 5.891 | 5.822 .. 5.960 | first slower |
| scf/night b_tensor_pairs A/B sucrose/def2-SVP+jkfit vs old @1t | 15 | 6.211 | 7.278 | 0.855 | 0.851 .. 0.858 | first faster |
| scf/night b_tensor_pairs A/B sucrose/def2-SVP+jkfit vs coulomb_3c_pairs @1t | 15 | 6.211 | 1.112 | 5.626 | 5.577 .. 5.675 | first slower |
| scf/night b_tensor_pairs A/B sucrose/def2-SVP+jkfit vs old @8t | 15 | 1.499 | 1.633 | 0.914 | 0.901 .. 0.928 | first faster |
| scf/night b_tensor_pairs A/B sucrose/def2-SVP+jkfit vs coulomb_3c_pairs @8t | 15 | 1.499 | 0.2486 | 6.112 | 5.990 .. 6.235 | first slower |
| scf/night b_tensor_pairs A/B sucrose/def2-SVP+jkfit vs old @16t | 15 | 1.198 | 1.332 | 0.909 | 0.898 .. 0.919 | first faster |
| scf/night b_tensor_pairs A/B sucrose/def2-SVP+jkfit vs coulomb_3c_pairs @16t | 15 | 1.198 | 0.1956 | 6.200 | 6.108 .. 6.293 | first slower |
| scf/night b_tensor_pairs A/B sucrose/def2-SVP+jkfit vs old @32t | 15 | 0.9174 | 1.166 | 0.791 | 0.782 .. 0.800 | first faster |
| scf/night b_tensor_pairs A/B sucrose/def2-SVP+jkfit vs coulomb_3c_pairs @32t | 15 | 0.9174 | 0.1546 | 5.974 | 5.874 .. 6.075 | first slower |
| scf/night b_tensor_packed A/B eicosane/def2-SVP+jkfit vs old @32t | 15 | 0.7877 | 1.908 | 0.413 | 0.410 .. 0.416 | first faster |
| scf/night b_tensor_packed A/B eicosane/def2-SVP+jkfit vs coulomb_3c_packed @32t | 15 | 0.7877 | 0.1048 | 7.442 | 7.331 .. 7.556 | first slower |

## A/B of two builds, group ab (new / base, paired inside each round)

| case | n pairs | base, median (s) | new, median (s) | new / base | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| scf/ao_values benzene/def2-SVP d0 all vs scalar-ref | 32 | 0.003714 | 0.003602 | 0.971 | 0.940 .. 1.002 | no difference |
| scf/ao_values benzene/def2-SVP d1 all vs scalar-ref | 32 | 0.007156 | 0.005911 | 0.822 | 0.809 .. 0.837 | new faster |
| scf/ao_values benzene/def2-SVP d2 all vs scalar-ref | 32 | 0.01401 | 0.01047 | 0.762 | 0.751 .. 0.772 | new faster |
| scf/ao_values benzene/def2-SVP d0 list vs scalar-ref | 32 | 0.003036 | 0.00279 | 0.935 | 0.899 .. 0.974 | new faster |
| scf/ao_values benzene/def2-SVP d1 list vs scalar-ref | 32 | 0.006239 | 0.005007 | 0.795 | 0.778 .. 0.812 | new faster |
| scf/ao_values benzene/def2-SVP d2 list vs scalar-ref | 32 | 0.01238 | 0.009237 | 0.757 | 0.747 .. 0.767 | new faster |
| scf/ao_values benzene/def2-TZVP d0 all vs scalar-ref | 32 | 0.005969 | 0.005263 | 0.890 | 0.881 .. 0.898 | new faster |
| scf/ao_values benzene/def2-TZVP d1 all vs scalar-ref | 32 | 0.01319 | 0.01029 | 0.769 | 0.754 .. 0.785 | new faster |
| scf/ao_values benzene/def2-TZVP d2 all vs scalar-ref | 32 | 0.02825 | 0.02057 | 0.740 | 0.732 .. 0.748 | new faster |
| scf/ao_values benzene/def2-TZVP d0 list vs scalar-ref | 32 | 0.005101 | 0.004474 | 0.888 | 0.855 .. 0.922 | new faster |
| scf/ao_values benzene/def2-TZVP d1 list vs scalar-ref | 32 | 0.01157 | 0.008793 | 0.748 | 0.731 .. 0.764 | new faster |
| scf/ao_values benzene/def2-TZVP d2 list vs scalar-ref | 32 | 0.02531 | 0.01911 | 0.761 | 0.756 .. 0.766 | new faster |
| scf/ao_values decane/def2-SVP d0 all vs scalar-ref | 32 | 0.02126 | 0.01907 | 0.902 | 0.896 .. 0.908 | new faster |
| scf/ao_values decane/def2-SVP d1 all vs scalar-ref | 32 | 0.04439 | 0.03663 | 0.816 | 0.803 .. 0.829 | new faster |
| scf/ao_values decane/def2-SVP d2 all vs scalar-ref | 32 | 0.08581 | 0.06467 | 0.764 | 0.756 .. 0.772 | new faster |
| scf/ao_values decane/def2-SVP d0 list vs scalar-ref | 32 | 0.01345 | 0.01205 | 0.916 | 0.881 .. 0.953 | new faster |
| scf/ao_values decane/def2-SVP d1 list vs scalar-ref | 32 | 0.02748 | 0.02229 | 0.796 | 0.778 .. 0.815 | new faster |
| scf/ao_values decane/def2-SVP d2 list vs scalar-ref | 32 | 0.05505 | 0.04234 | 0.775 | 0.768 .. 0.783 | new faster |
| scf/ao_values threads water18/def2-SVP d1 buf @1t | 32 | 0.6033 | 0.4989 | 0.818 | 0.799 .. 0.838 | new faster |
| scf/ao_values threads water18/def2-SVP d1 buf @4t | 32 | 0.7224 | 0.6312 | 0.881 | 0.844 .. 0.920 | new faster |
| scf/ao_values threads water18/def2-SVP d1 buf @8t | 32 | 0.9847 | 0.8304 | 0.870 | 0.835 .. 0.907 | new faster |
| scf/ao_values threads water18/def2-SVP d1 buf @16t | 32 | 1.775 | 1.451 | 0.826 | 0.805 .. 0.847 | new faster |
| scf/ao_values threads water18/def2-SVP d1 buf @24t | 32 | 2.551 | 2.232 | 0.868 | 0.845 .. 0.892 | new faster |
| scf/ao_values threads water18/def2-SVP d1 fresh @1t | 32 | 1.165 | 1.064 | 0.914 | 0.899 .. 0.928 | new faster |
| scf/ao_values threads water18/def2-SVP d1 fresh @4t | 32 | 1.482 | 1.373 | 0.920 | 0.905 .. 0.934 | new faster |
| scf/ao_values threads water18/def2-SVP d1 fresh @8t | 32 | 2.08 | 2.021 | 0.956 | 0.935 .. 0.976 | new faster |
| scf/ao_values threads water18/def2-SVP d1 fresh @16t | 32 | 3.778 | 3.612 | 0.961 | 0.948 .. 0.975 | new faster |
| scf/ao_values threads water18/def2-SVP d1 fresh @24t | 32 | 5.288 | 5.241 | 0.995 | 0.980 .. 1.010 | no difference |

## A/B of two builds, group ab2 (new / base, paired inside each round)

| case | n pairs | base, median (s) | new, median (s) | new / base | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| 1e/benzene/def2-TZVP overlap | 30 | 0.0006476 | 0.0006452 | 1.000 | 0.993 .. 1.007 | no difference |
| 1e/benzene/def2-TZVP kinetic | 30 | 0.0008028 | 0.0007953 | 0.991 | 0.987 .. 0.996 | new faster |
| 1e/benzene/def2-TZVP nuclear | 30 | 0.007189 | 0.007128 | 0.992 | 0.988 .. 0.996 | new faster |
| 1e/benzene/def2-TZVP dipole | 30 | 0.00133 | 0.00131 | 0.988 | 0.982 .. 0.993 | new faster |
| 1e/benzene/def2-TZVP second moment | 30 | 0.002247 | 0.002206 | 0.984 | 0.978 .. 0.990 | new faster |
| 2c/benzene/def2-universal-jkfit (P\|Q) | 30 | 0.003617 | 0.003613 | 1.005 | 0.994 .. 1.017 | no difference |
| 2c/water/cc-pv6z-rifit (P\|Q) | 30 | 0.003661 | 0.003665 | 0.997 | 0.986 .. 1.009 | no difference |
| 3c/water/def2-svp+jkfit (ab\|P) | 30 | 0.0007885 | 0.0007793 | 0.992 | 0.979 .. 1.006 | no difference |
| 3c/benzene/def2-svp+jkfit (ab\|P) | 30 | 0.06062 | 0.05981 | 0.990 | 0.980 .. 1.000 | no difference |
| 3c/benzene/def2-tzvp+jkfit (ab\|P) a>=b | 30 | 0.1032 | 0.1017 | 0.987 | 0.983 .. 0.992 | new faster |
| 3c/benzene/def2-svp+jkfit <abP> | 30 | 0.07106 | 0.07033 | 0.987 | 0.980 .. 0.994 | new faster |
| 4c/water/def2-SVP (ab\|cd) | 30 | 0.0009421 | 0.0009439 | 1.000 | 0.992 .. 1.008 | no difference |
| 4c/water/cc-pVTZ (ab\|cd) | 30 | 0.02622 | 0.02614 | 1.003 | 0.995 .. 1.011 | no difference |
| 4c/benzene/def2-SVP (ab\|cd) | 30 | 0.3753 | 0.3752 | 0.998 | 0.994 .. 1.002 | no difference |
| micro/(ss\|ss) K=1 | 30 | 2.126e-08 | 2.126e-08 | 0.997 | 0.988 .. 1.007 | no difference |
| micro/(pp\|pp) K=1 | 30 | 3.032e-07 | 3.041e-07 | 1.011 | 0.997 .. 1.025 | no difference |
| micro/(dd\|dd) K=1 | 30 | 2.704e-06 | 2.696e-06 | 0.999 | 0.988 .. 1.009 | no difference |
| micro/(ff\|ff) K=1 | 30 | 2.078e-05 | 2.074e-05 | 0.999 | 0.994 .. 1.003 | no difference |
| micro/(gg\|gg) K=1 | 30 | 0.0001131 | 0.0001128 | 0.998 | 0.995 .. 1.002 | no difference |
| micro/(ii\|ii) K=1 | 30 | 0.001565 | 0.001561 | 1.001 | 0.996 .. 1.007 | no difference |
| micro/(ss\|s) K=1 | 30 | 2.515e-08 | 2.515e-08 | 1.027 | 0.986 .. 1.069 | no difference |
| micro/(pp\|d) K=1 | 30 | 1.894e-07 | 1.912e-07 | 1.007 | 0.986 .. 1.028 | no difference |
| micro/(dd\|f) K=1 | 30 | 1.109e-06 | 1.11e-06 | 0.994 | 0.984 .. 1.005 | no difference |
| micro/(ff\|g) K=1 | 30 | 5.599e-06 | 5.598e-06 | 1.001 | 0.991 .. 1.011 | no difference |
| micro/(gg\|i) K=1 | 30 | 2.579e-05 | 2.574e-05 | 0.998 | 0.992 .. 1.004 | no difference |
| micro/(ss\|ss) K=3 | 30 | 4.829e-07 | 4.821e-07 | 0.998 | 0.994 .. 1.002 | no difference |
| micro/(pp\|pp) K=3 | 30 | 4.952e-06 | 4.944e-06 | 0.999 | 0.989 .. 1.008 | no difference |
| micro/(dd\|dd) K=3 | 30 | 0.0001105 | 0.0001103 | 0.989 | 0.974 .. 1.005 | no difference |
| micro/(ff\|ff) K=3 | 30 | 0.00101 | 0.001008 | 0.995 | 0.985 .. 1.006 | no difference |
| micro/(gg\|gg) K=3 | 30 | 0.005833 | 0.005823 | 1.000 | 0.995 .. 1.005 | no difference |
| micro/(ii\|ii) K=3 | 30 | 0.09967 | 0.09958 | 0.996 | 0.992 .. 1.000 | no difference |
| micro/(ss\|s) K=3 | 30 | 2.972e-07 | 2.975e-07 | 1.002 | 0.999 .. 1.006 | no difference |
| micro/(pp\|d) K=3 | 30 | 2.14e-06 | 2.137e-06 | 1.006 | 0.997 .. 1.015 | no difference |
| micro/(dd\|f) K=3 | 30 | 9.371e-06 | 9.425e-06 | 1.004 | 0.997 .. 1.012 | no difference |
| micro/(ff\|g) K=3 | 30 | 5.135e-05 | 5.141e-05 | 1.000 | 0.985 .. 1.016 | no difference |
| micro/(gg\|i) K=3 | 30 | 0.0002173 | 0.0002179 | 0.994 | 0.979 .. 1.009 | no difference |
| batch/Boys mmax=0 x256 SIMD vs scalar [W=4] | 30 | 4.134e-05 | 4.168e-05 | 0.995 | 0.978 .. 1.013 | no difference |
| batch/Boys mmax=4 x256 SIMD vs scalar [W=4] | 30 | 0.0001007 | 0.0001015 | 1.002 | 0.993 .. 1.010 | no difference |
| batch/Boys mmax=8 x256 SIMD vs scalar [W=4] | 30 | 0.0001262 | 0.0001264 | 1.001 | 0.990 .. 1.012 | no difference |
| batch/Boys mmax=16 x256 SIMD vs scalar [W=4] | 30 | 0.0001861 | 0.0001859 | 1.003 | 0.998 .. 1.008 | no difference |
| batch/Boys mmax=24 x256 SIMD vs scalar [W=4] | 30 | 0.0002467 | 0.0002468 | 1.009 | 0.999 .. 1.019 | no difference |
| batch/Hermite R L=0 x64 batch vs scalar loop [W=4] | 30 | 7.48e-06 | 7.486e-06 | 0.988 | 0.963 .. 1.014 | no difference |
| batch/Hermite R L=4 x64 batch vs scalar loop [W=4] | 30 | 3.005e-05 | 2.966e-05 | 0.989 | 0.971 .. 1.008 | no difference |
| batch/Hermite R L=8 x64 batch vs scalar loop [W=4] | 30 | 0.0001195 | 0.000119 | 0.999 | 0.978 .. 1.020 | no difference |
| batch/Hermite R L=12 x64 batch vs scalar loop [W=4] | 30 | 0.00033 | 0.0003304 | 1.002 | 0.994 .. 1.010 | no difference |
| batch/Hermite R L=20 x64 batch vs scalar loop [W=4] | 30 | 0.001727 | 0.00173 | 1.001 | 0.994 .. 1.009 | no difference |
| batch/benzene/def2-TZVP nuclear 12 nuclei vs libcint | 30 | 0.00719 | 0.007126 | 0.988 | 0.983 .. 0.993 | new faster |
| batch/benzene/def2-TZVP nuclear 12 nuclei vs previous scalar | 30 | 0.00719 | 0.007124 | 0.991 | 0.987 .. 0.996 | new faster |
| batch/benzene/def2-TZVP 2000 point charges vs previous scalar (a>=b) | 30 | 0.1795 | 0.1798 | 0.996 | 0.983 .. 1.008 | no difference |

## Driver log

```
2026-11-29 12:28:03 driver started; run window 2026-11-29 22:00 .. 2026-11-30 06:30; exe D:\Claude_Integration\build\t-bench-night\bench\bite_bench.exe; base 'D:\Claude_Integration\build\t-bench-808ff6a\bench\bite_bench.exe'
2026-11-29 22:00:39 total CPU load before the run (20 s average): 7.7 %
2026-11-29 22:00:39 largest CPU consumers so far: timeout=203443s, CoreDirector=125906s, sciebo=22078s, grep=21821s, firefox=20243s, claude=19432s
2026-11-29 22:28:33 round 1 scf: exit 0, 27,8 min, load after 7,5 %
2026-11-29 22:30:48 round 1 ab: exit 0/0/0/0, 2,2 min, load after 9,1 %
2026-11-29 22:34:35 round 1 ab2: exit 0/0/0/0, 3,7 min, load after 8,4 %
2026-11-29 22:36:11 round 1 deriv: exit 0, 1,5 min, load after 7,8 %
2026-11-29 23:02:55 round 2 scf: exit 0, 26,6 min, load after 4,4 %
2026-11-29 23:05:01 round 2 ab: exit 0/0/0/0, 2,0 min, load after 5 %
2026-11-29 23:08:41 round 2 ab2: exit 0/0/0/0, 3,6 min, load after 4,2 %
2026-11-29 23:10:11 round 2 deriv: exit 0, 1,4 min, load after 5,2 %
2026-11-29 23:36:15 round 3 scf: exit 0, 26,0 min, load after 4,6 %
2026-11-29 23:38:21 round 3 ab: exit 0/0/0/0, 2,0 min, load after 3,7 %
2026-11-29 23:42:00 round 3 ab2: exit 0/0/0/0, 3,5 min, load after 5,5 %
2026-11-29 23:43:30 round 3 deriv: exit 0, 1,4 min, load after 6,7 %
2026-11-30 00:09:40 round 4 scf: exit 0, 26,1 min, load after 4,7 %
2026-11-30 00:11:45 round 4 ab: exit 0/0/0/0, 2,0 min, load after 4,6 %
2026-11-30 00:15:24 round 4 ab2: exit 0/0/0/0, 3,5 min, load after 7,3 %
2026-11-30 00:16:54 round 4 deriv: exit 0, 1,4 min, load after 5,8 %
2026-11-30 00:42:58 round 5 scf: exit 0, 26,0 min, load after 4,4 %
2026-11-30 00:45:03 round 5 ab: exit 0/0/0/0, 2,0 min, load after 4,8 %
2026-11-30 00:48:42 round 5 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-30 00:50:11 round 5 deriv: exit 0, 1,4 min, load after 4,7 %
2026-11-30 01:16:23 round 6 scf: exit 0, 26,1 min, load after 4,3 %
2026-11-30 01:18:28 round 6 ab: exit 0/0/0/0, 2,0 min, load after 7,4 %
2026-11-30 01:22:06 round 6 ab2: exit 0/0/0/0, 3,5 min, load after 3,9 %
2026-11-30 01:23:37 round 6 deriv: exit 0, 1,4 min, load after 4,2 %
2026-11-30 01:49:44 round 7 scf: exit 0, 26,0 min, load after 4,4 %
2026-11-30 01:51:49 round 7 ab: exit 0/0/0/0, 2,0 min, load after 4,4 %
2026-11-30 01:55:28 round 7 ab2: exit 0/0/0/0, 3,5 min, load after 4,4 %
2026-11-30 01:56:57 round 7 deriv: exit 0, 1,4 min, load after 4,1 %
2026-11-30 02:23:01 round 8 scf: exit 0, 26,0 min, load after 4,6 %
2026-11-30 02:25:08 round 8 ab: exit 0/0/0/0, 2,0 min, load after 4,9 %
2026-11-30 02:28:47 round 8 ab2: exit 0/0/0/0, 3,5 min, load after 4,1 %
2026-11-30 02:30:17 round 8 deriv: exit 0, 1,4 min, load after 4,6 %
2026-11-30 02:56:24 round 9 scf: exit 0, 26,0 min, load after 4,2 %
2026-11-30 02:58:29 round 9 ab: exit 0/0/0/0, 2,0 min, load after 4,9 %
2026-11-30 03:02:08 round 9 ab2: exit 0/0/0/0, 3,5 min, load after 4,2 %
2026-11-30 03:03:39 round 9 deriv: exit 0, 1,4 min, load after 5,2 %
2026-11-30 03:29:51 round 10 scf: exit 0, 26,1 min, load after 4,2 %
2026-11-30 03:31:57 round 10 ab: exit 0/0/0/0, 2,0 min, load after 4,6 %
2026-11-30 03:35:35 round 10 ab2: exit 0/0/0/0, 3,5 min, load after 4,2 %
2026-11-30 03:37:06 round 10 deriv: exit 0, 1,4 min, load after 4,6 %
2026-11-30 04:03:16 round 11 scf: exit 0, 26,1 min, load after 4,5 %
2026-11-30 04:05:21 round 11 ab: exit 0/0/0/0, 2,0 min, load after 4,6 %
2026-11-30 04:09:00 round 11 ab2: exit 0/0/0/0, 3,5 min, load after 4,4 %
2026-11-30 04:10:30 round 11 deriv: exit 0, 1,4 min, load after 4,8 %
2026-11-30 04:36:42 round 12 scf: exit 0, 26,1 min, load after 4,5 %
2026-11-30 04:38:47 round 12 ab: exit 0/0/0/0, 2,0 min, load after 4,8 %
2026-11-30 04:42:26 round 12 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-30 04:43:56 round 12 deriv: exit 0, 1,4 min, load after 4,7 %
2026-11-30 05:10:02 round 13 scf: exit 0, 26,0 min, load after 4,3 %
2026-11-30 05:12:07 round 13 ab: exit 0/0/0/0, 2,0 min, load after 4,4 %
2026-11-30 05:15:45 round 13 ab2: exit 0/0/0/0, 3,5 min, load after 4,6 %
2026-11-30 05:17:15 round 13 deriv: exit 0, 1,4 min, load after 4,6 %
2026-11-30 05:43:24 round 14 scf: exit 0, 26,1 min, load after 4,5 %
2026-11-30 05:45:30 round 14 ab: exit 0/0/0/0, 2,0 min, load after 4,4 %
2026-11-30 05:49:08 round 14 ab2: exit 0/0/0/0, 3,5 min, load after 4,3 %
2026-11-30 05:50:37 round 14 deriv: exit 0, 1,4 min, load after 5,4 %
2026-11-30 06:16:42 round 15 scf: exit 0, 26,0 min, load after 4,7 %
2026-11-30 06:18:48 round 15 ab: exit 0/0/0/0, 2,0 min, load after 4,7 %
2026-11-30 06:22:27 round 15 ab2: exit 0/0/0/0, 3,6 min, load after 4,5 %
2026-11-30 06:23:57 round 15 deriv: exit 0, 1,4 min, load after 3,9 %
2026-11-30 06:23:57 round 16 scf: skipped, 6 min left, needs about 26
2026-11-30 06:26:02 round 16 ab: exit 0/0/0/0, 2,0 min, load after 5 %
2026-11-30 06:26:02 round 16 ab2: skipped, 4 min left, needs about 3.6
2026-11-30 06:27:33 round 16 deriv: exit 0, 1,4 min, load after 4,4 %
2026-11-30 06:27:33 round 17 scf: skipped, 2.4 min left, needs about 26
2026-11-30 06:27:33 round 17 ab: skipped, 2.4 min left, needs about 2
2026-11-30 06:27:33 round 17 ab2: skipped, 2.4 min left, needs about 3.6
2026-11-30 06:29:03 round 17 deriv: exit 0, 1,4 min, load after 5,4 %
2026-11-30 06:29:03 round 18 scf: skipped, 0.9 min left, needs about 26
2026-11-30 06:29:03 round 18 ab: skipped, 0.9 min left, needs about 2
2026-11-30 06:29:03 round 18 ab2: skipped, 0.9 min left, needs about 3.6
2026-11-30 06:29:03 round 18 deriv: skipped, 0.9 min left, needs about 1.4
2026-11-30 06:29:03 finished: 63 jobs in 17 complete or partial rounds; lock released
```
