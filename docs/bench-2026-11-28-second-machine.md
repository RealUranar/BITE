# Timing summary: night of 2026-11-28 (overnight-2026-11-28-scf, overnight-2026-11-28-ab)

Binary under test: `bite_bench` built at 0f12df1 (the wave of 2026-11-28 merged; the Linux fixes of the same evening are NOT in it). In the `scf` tables the first side is the new path and the second side is what the case name says after "vs" ("old" = the `drv::*_v0` path in the same binary). In the A/B tables "base" is the binary of commit eb8e903 (timing run of 2026-11-26).

CPU: 13th Gen Intel(R) Core(TM) i9-13900; compiler: clang 22.1.8  (clang-cl, _MSC_VER=1951); arch: x86-64-v3; build: RelWithDebInfo.
Times are the minimum over the repetitions inside one benchmark run; n = number of runs (rounds). Ratio = first side / second side, geometric mean over the runs with a 95 % interval.

## scf (6 runs)

| case | n | first side, median of minima (s) | second side (s) | ratio | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| scf/ao_values benzene/def2-SVP d0 all vs scalar-ref | 6 | 0.00343 | 0.01618 | 0.203 | 0.175 .. 0.235 | first faster |
| scf/ao_values benzene/def2-SVP d1 all vs scalar-ref | 6 | 0.007261 | 0.02242 | 0.325 | 0.283 .. 0.373 | first faster |
| scf/ao_values benzene/def2-SVP d2 all vs scalar-ref | 6 | 0.01394 | 0.03837 | 0.354 | 0.330 .. 0.379 | first faster |
| scf/ao_values benzene/def2-SVP d0 list vs scalar-ref | 6 | 0.003014 | 0.01388 | 0.208 | 0.180 .. 0.240 | first faster |
| scf/ao_values benzene/def2-SVP d1 list vs scalar-ref | 6 | 0.006381 | 0.01969 | 0.314 | 0.290 .. 0.341 | first faster |
| scf/ao_values benzene/def2-SVP d2 list vs scalar-ref | 6 | 0.01232 | 0.03432 | 0.350 | 0.329 .. 0.373 | first faster |
| scf/ao_values benzene/def2-TZVP d0 all vs scalar-ref | 6 | 0.0059 | 0.02859 | 0.198 | 0.177 .. 0.221 | first faster |
| scf/ao_values benzene/def2-TZVP d1 all vs scalar-ref | 6 | 0.01347 | 0.04233 | 0.315 | 0.291 .. 0.342 | first faster |
| scf/ao_values benzene/def2-TZVP d2 all vs scalar-ref | 6 | 0.0281 | 0.07866 | 0.351 | 0.334 .. 0.369 | first faster |
| scf/ao_values benzene/def2-TZVP d0 list vs scalar-ref | 6 | 0.005036 | 0.02333 | 0.207 | 0.187 .. 0.230 | first faster |
| scf/ao_values benzene/def2-TZVP d1 list vs scalar-ref | 6 | 0.01182 | 0.03617 | 0.320 | 0.303 .. 0.338 | first faster |
| scf/ao_values benzene/def2-TZVP d2 list vs scalar-ref | 6 | 0.02515 | 0.06835 | 0.364 | 0.349 .. 0.380 | first faster |
| scf/ao_values decane/def2-SVP d0 all vs scalar-ref | 6 | 0.02134 | 0.1025 | 0.198 | 0.173 .. 0.225 | first faster |
| scf/ao_values decane/def2-SVP d1 all vs scalar-ref | 6 | 0.04509 | 0.141 | 0.324 | 0.279 .. 0.377 | first faster |
| scf/ao_values decane/def2-SVP d2 all vs scalar-ref | 6 | 0.08613 | 0.2394 | 0.351 | 0.330 .. 0.374 | first faster |
| scf/ao_values decane/def2-SVP d0 list vs scalar-ref | 6 | 0.01344 | 0.06166 | 0.207 | 0.181 .. 0.236 | first faster |
| scf/ao_values decane/def2-SVP d1 list vs scalar-ref | 6 | 0.02806 | 0.08625 | 0.316 | 0.291 .. 0.342 | first faster |
| scf/ao_values decane/def2-SVP d2 list vs scalar-ref | 6 | 0.05488 | 0.1487 | 0.361 | 0.340 .. 0.384 | first faster |
| scf/contract_point_potential benzene/def2-SVP 200pt vs dense @1t | 6 | 0.02588 | 0.02859 | 0.912 | 0.815 .. 1.021 | no difference |
| scf/contract_point_potential benzene/def2-SVP 200pt vs dense @8t | 6 | 0.01634 | 0.0184 | 0.879 | 0.775 .. 0.997 | first faster |
| scf/contract_point_potential benzene/def2-SVP 20000pt @1t | 6 | 2.62 | - | - | - | - |
| scf/contract_point_potential benzene/def2-SVP 20000pt @8t | 6 | 0.4454 | - | - | - | - |
| scf/b_tensor_packed benzene/def2-SVP+jkfit vs coulomb_3c_packed @1t | 6 | 0.07245 | 0.03453 | 2.068 | 1.879 .. 2.276 | first slower |
| scf/b_tensor_packed benzene/def2-SVP+jkfit vs coulomb_3c_packed @8t | 6 | 0.01196 | 0.005596 | 2.072 | 1.901 .. 2.257 | first slower |
| scf/coulomb_4c_gradient J+K water/cc-pVTZ vs dense @1t | 6 | 0.147 | 0.2499 | 0.590 | 0.574 .. 0.607 | first faster |
| scf/coulomb_4c_gradient J+K water/cc-pVTZ vs dense @8t | 6 | 0.02219 | 0.04192 | 0.513 | 0.473 .. 0.555 | first faster |
| scf/coulomb_4c_gradient J+K benzene/def2-SVP @1t | 6 | 1.849 | - | - | - | - |
| scf/coulomb_4c_gradient J+K benzene/def2-SVP @8t | 6 | 0.3434 | - | - | - | - |
| scf/build_jk nonsymmetric_k benzene/def2-SVP vs symmetric_k @1t | 6 | 0.4903 | 0.4763 | 1.019 | 0.997 .. 1.041 | no difference |
| scf/build_jk nonsymmetric_k benzene/def2-SVP vs symmetric_k @8t | 6 | 0.07882 | 0.0922 | 0.898 | 0.793 .. 1.017 | no difference |
| scf/stored_jk build water/cc-pVTZ @1t | 6 | 0.0558 | - | - | - | - |
| scf/stored_jk build water/cc-pVTZ @8t | 6 | 0.01083 | - | - | - | - |
| scf/stored_jk contract D water/cc-pVTZ vs build_jk @1t | 6 | 0.005884 | 0.05066 | 0.122 | 0.109 .. 0.136 | first faster |
| scf/stored_jk contract D water/cc-pVTZ vs build_jk @8t | 6 | 0.001572 | 0.007761 | 0.200 | 0.182 .. 0.220 | first faster |
| scf/stored_jk contract dD water/cc-pVTZ vs build_jk @1t | 6 | 0.005354 | 0.04113 | 0.132 | 0.129 .. 0.135 | first faster |
| scf/stored_jk contract dD water/cc-pVTZ vs build_jk @8t | 6 | 0.001324 | 0.007129 | 0.189 | 0.166 .. 0.214 | first faster |
| scf/stored_jk build benzene/def2-SVP @1t | 6 | 0.426 | - | - | - | - |
| scf/stored_jk build benzene/def2-SVP @8t | 6 | 0.07368 | - | - | - | - |
| scf/stored_jk contract D benzene/def2-SVP vs build_jk @1t | 6 | 0.08389 | 0.4761 | 0.181 | 0.173 .. 0.188 | first faster |
| scf/stored_jk contract D benzene/def2-SVP vs build_jk @8t | 6 | 0.01283 | 0.07962 | 0.169 | 0.143 .. 0.200 | first faster |
| scf/stored_jk contract dD benzene/def2-SVP vs build_jk @1t | 6 | 0.07759 | 0.4099 | 0.192 | 0.179 .. 0.205 | first faster |
| scf/stored_jk contract dD benzene/def2-SVP vs build_jk @8t | 6 | 0.01236 | 0.0747 | 0.173 | 0.151 .. 0.198 | first faster |
| scf/invert_lower n=1000 vs forward-substitution @1t | 6 | 0.01228 | 0.03367 | 0.427 | 0.346 .. 0.526 | first faster |
| scf/invert_lower n=1000 vs forward-substitution @8t | 6 | 0.004883 | 0.0303 | 0.163 | 0.149 .. 0.178 | first faster |
| scf/invert_lower n=3000 vs forward-substitution @1t | 6 | 0.1659 | 0.9607 | 0.173 | 0.169 .. 0.177 | first faster |
| scf/invert_lower n=3000 vs forward-substitution @8t | 6 | 0.04478 | 1.013 | 0.045 | 0.041 .. 0.049 | first faster |
| scf/pnucp benzene/def2-svp vs nuclear @1t | 6 | 0.004908 | 0.00127 | 3.846 | 3.817 .. 3.876 | first slower |
| scf/pnucp benzene/def2-svp vs nuclear @8t | 6 | 0.0008872 | 0.0002032 | 4.450 | 3.851 .. 5.142 | first slower |
| scf/pnucp benzene/def2-tzvp vs nuclear @1t | 6 | 0.01594 | 0.003795 | 4.043 | 3.729 .. 4.385 | first slower |
| scf/pnucp benzene/def2-tzvp vs nuclear @8t | 6 | 0.002787 | 0.0006434 | 4.306 | 4.203 .. 4.411 | first slower |
| scf/build_jk scaling water18/def2-SVP @1t vs old | 6 | 23.66 | 28.58 | 0.828 | 0.809 .. 0.847 | first faster |
| scf/build_jk scaling water18/def2-SVP @2t vs old | 6 | 13.39 | 15.91 | 0.835 | 0.811 .. 0.859 | first faster |
| scf/build_jk scaling water18/def2-SVP @4t vs old | 6 | 7.924 | 9.506 | 0.835 | 0.822 .. 0.847 | first faster |
| scf/build_jk scaling water18/def2-SVP @8t vs old | 6 | 5.412 | 6.402 | 0.842 | 0.837 .. 0.848 | first faster |
| scf/build_jk scaling water18/def2-SVP @16t vs old | 6 | 3.722 | 4.464 | 0.833 | 0.826 .. 0.841 | first faster |
| scf/build_jk scaling water18/def2-SVP @24t vs old | 6 | 3.139 | 3.762 | 0.834 | 0.829 .. 0.840 | first faster |
| scf/build_jk scaling water18/def2-SVP @32t vs old | 6 | 2.764 | 3.337 | 0.829 | 0.824 .. 0.834 | first faster |
| scf/build_jk scaling eicosane/def2-SVP @1t vs old | 6 | 26.95 | 30.72 | 0.876 | 0.842 .. 0.911 | first faster |
| scf/build_jk scaling eicosane/def2-SVP @2t vs old | 6 | 15.02 | 17.17 | 0.878 | 0.867 .. 0.889 | first faster |
| scf/build_jk scaling eicosane/def2-SVP @4t vs old | 6 | 9.148 | 10.43 | 0.875 | 0.858 .. 0.892 | first faster |
| scf/build_jk scaling eicosane/def2-SVP @8t vs old | 6 | 6.206 | 7.029 | 0.885 | 0.874 .. 0.896 | first faster |
| scf/build_jk scaling eicosane/def2-SVP @16t vs old | 6 | 4.364 | 4.974 | 0.877 | 0.873 .. 0.881 | first faster |
| scf/build_jk scaling eicosane/def2-SVP @24t vs old | 6 | 3.663 | 4.19 | 0.874 | 0.869 .. 0.879 | first faster |
| scf/build_jk scaling eicosane/def2-SVP @32t vs old | 6 | 3.234 | 3.716 | 0.872 | 0.864 .. 0.879 | first faster |
| scf/build_jk scaling decane/def2-SVP @1t vs old | 6 | 5.426 | 6.099 | 0.895 | 0.880 .. 0.909 | first faster |
| scf/build_jk scaling decane/def2-SVP @2t vs old | 6 | 3.051 | 3.437 | 0.888 | 0.875 .. 0.900 | first faster |
| scf/build_jk scaling decane/def2-SVP @4t vs old | 6 | 1.811 | 2.006 | 0.895 | 0.865 .. 0.925 | first faster |
| scf/build_jk scaling decane/def2-SVP @8t vs old | 6 | 1.227 | 1.401 | 0.878 | 0.861 .. 0.895 | first faster |
| scf/build_jk scaling decane/def2-SVP @16t vs old | 6 | 0.8695 | 1.002 | 0.863 | 0.856 .. 0.871 | first faster |
| scf/build_jk scaling decane/def2-SVP @24t vs old | 6 | 0.7362 | 0.8584 | 0.856 | 0.845 .. 0.867 | first faster |
| scf/build_jk scaling decane/def2-SVP @32t vs old | 6 | 0.6596 | 0.785 | 0.839 | 0.830 .. 0.847 | first faster |
| scf/pnucp A/B benzene/def2-svp vs old @1t | 6 | 0.01499 | 0.0167 | 0.905 | 0.894 .. 0.916 | first faster |
| scf/pnucp A/B benzene/def2-svp vs nuclear @1t | 6 | 0.01499 | 0.003899 | 3.881 | 3.830 .. 3.932 | first slower |
| scf/pnucp A/B benzene/def2-svp vs old @8t | 6 | 0.001896 | 0.00456 | 0.419 | 0.402 .. 0.437 | first faster |
| scf/pnucp A/B benzene/def2-svp vs nuclear @8t | 6 | 0.001896 | 0.0005086 | 3.633 | 3.456 .. 3.819 | first slower |
| scf/pnucp A/B benzene/def2-tzvp vs old @1t | 6 | 0.02625 | 0.02746 | 0.963 | 0.843 .. 1.100 | no difference |
| scf/pnucp A/B benzene/def2-tzvp vs nuclear @1t | 6 | 0.02625 | 0.004952 | 5.234 | 4.373 .. 6.265 | first slower |
| scf/pnucp A/B benzene/def2-tzvp vs old @8t | 6 | 0.003126 | 0.01015 | 0.324 | 0.287 .. 0.366 | first faster |
| scf/pnucp A/B benzene/def2-tzvp vs nuclear @8t | 6 | 0.003126 | 0.0008619 | 3.786 | 3.464 .. 4.137 | first slower |
| scf/ao_values ab benzene/def2-SVP d0 vs old | 6 | 0.003666 | 0.00421 | 0.866 | 0.844 .. 0.888 | first faster |
| scf/ao_values ab benzene/def2-SVP d1 vs old | 6 | 0.0074 | 0.009437 | 0.785 | 0.765 .. 0.806 | first faster |
| scf/ao_values ab benzene/def2-SVP d2 vs old | 6 | 0.01297 | 0.01776 | 0.729 | 0.722 .. 0.735 | first faster |
| scf/ao_values ab decane/def2-SVP d0 vs old | 6 | 0.01388 | 0.01616 | 0.863 | 0.855 .. 0.871 | first faster |
| scf/ao_values ab decane/def2-SVP d1 vs old | 6 | 0.02875 | 0.03681 | 0.774 | 0.763 .. 0.786 | first faster |
| scf/ao_values ab decane/def2-SVP d2 vs old | 6 | 0.05543 | 0.07554 | 0.736 | 0.730 .. 0.743 | first faster |
| scf/ao_values ab water18/def2-SVP d0 vs old | 6 | 0.0332 | 0.03879 | 0.855 | 0.852 .. 0.858 | first faster |
| scf/ao_values ab water18/def2-SVP d1 vs old | 6 | 0.0719 | 0.09102 | 0.793 | 0.780 .. 0.806 | first faster |
| scf/ao_values ab water18/def2-SVP d2 vs old | 6 | 0.1371 | 0.1873 | 0.730 | 0.725 .. 0.736 | first faster |
| scf/ao_values threads water18/def2-SVP d1 buf @1t | 6 | 0.6433 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 buf @4t | 6 | 0.8254 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 buf @8t | 6 | 1.033 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 buf @16t | 6 | 1.804 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 buf @24t | 6 | 2.383 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 fresh @1t | 6 | 1.127 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 fresh @4t | 6 | 1.438 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 fresh @8t | 6 | 2.063 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 fresh @16t | 6 | 3.407 | - | - | - | - |
| scf/ao_values threads water18/def2-SVP d1 fresh @24t | 6 | 4.525 | - | - | - | - |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs old @1t | 6 | 0.07047 | 0.06816 | 1.061 | 1.009 .. 1.116 | first slower |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs coulomb_3c_packed @1t | 6 | 0.07047 | 0.03378 | 2.109 | 2.011 .. 2.213 | first slower |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs old @8t | 6 | 0.0114 | 0.0101 | 1.149 | 1.058 .. 1.247 | first slower |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs coulomb_3c_packed @8t | 6 | 0.0114 | 0.005307 | 2.194 | 2.099 .. 2.293 | first slower |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs old @16t | 6 | 0.01276 | 0.00954 | 1.281 | 1.177 .. 1.393 | first slower |
| scf/b_tensor_packed A/B benzene/def2-SVP+jkfit vs coulomb_3c_packed @16t | 6 | 0.01276 | 0.00429 | 2.755 | 2.532 .. 2.999 | first slower |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs old @1t | 6 | 0.07166 | 0.06618 | 1.076 | 1.048 .. 1.104 | first slower |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs coulomb_3c_pairs @1t | 6 | 0.07166 | 0.03385 | 2.114 | 1.992 .. 2.245 | first slower |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs old @8t | 6 | 0.01094 | 0.01008 | 1.137 | 1.064 .. 1.215 | first slower |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs coulomb_3c_pairs @8t | 6 | 0.01094 | 0.004938 | 2.211 | 2.067 .. 2.364 | first slower |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs old @16t | 6 | 0.01246 | 0.01008 | 1.242 | 1.182 .. 1.305 | first slower |
| scf/b_tensor_pairs A/B benzene/def2-SVP+jkfit vs coulomb_3c_pairs @16t | 6 | 0.01246 | 0.004673 | 2.636 | 2.450 .. 2.837 | first slower |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs old @1t | 6 | 0.8825 | 0.8362 | 1.057 | 1.045 .. 1.069 | first slower |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs coulomb_3c_packed @1t | 6 | 0.8825 | 0.2165 | 4.113 | 3.998 .. 4.231 | first slower |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs old @8t | 6 | 0.1659 | 0.1984 | 0.827 | 0.744 .. 0.920 | first faster |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs coulomb_3c_packed @8t | 6 | 0.1659 | 0.04953 | 3.365 | 3.133 .. 3.613 | first slower |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs old @16t | 6 | 0.1529 | 0.1607 | 0.945 | 0.902 .. 0.991 | first faster |
| scf/b_tensor_packed A/B decane/def2-SVP+jkfit vs coulomb_3c_packed @16t | 6 | 0.1529 | 0.0398 | 3.817 | 3.620 .. 4.026 | first slower |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs old @1t | 6 | 0.741 | 0.7114 | 1.042 | 1.022 .. 1.061 | first slower |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs coulomb_3c_pairs @1t | 6 | 0.741 | 0.2175 | 3.463 | 3.376 .. 3.553 | first slower |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs old @8t | 6 | 0.1291 | 0.1654 | 0.795 | 0.764 .. 0.827 | first faster |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs coulomb_3c_pairs @8t | 6 | 0.1291 | 0.04722 | 2.740 | 2.511 .. 2.991 | first slower |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs old @16t | 6 | 0.1274 | 0.1306 | 0.952 | 0.914 .. 0.993 | first faster |
| scf/b_tensor_pairs A/B decane/def2-SVP+jkfit vs coulomb_3c_pairs @16t | 6 | 0.1274 | 0.03811 | 3.277 | 3.091 .. 3.473 | first slower |
| scf/ecp RbH/def2-SVP+ECP (29 bf) vs old @1t | 6 | 0.03465 | 0.04438 | 0.739 | 0.676 .. 0.809 | first faster |
| scf/ecp RbH/def2-SVP+ECP (29 bf) vs noscr @1t | 6 | 0.03465 | 0.03344 | 1.019 | 0.956 .. 1.085 | no difference |
| scf/ecp RbH/def2-SVP+ECP (29 bf) vs old @8t | 6 | 0.009468 | 0.01602 | 0.667 | 0.546 .. 0.814 | first faster |
| scf/ecp RbH/def2-SVP+ECP (29 bf) vs noscr @8t | 6 | 0.009468 | 0.01259 | 0.830 | 0.670 .. 1.029 | no difference |
| scf/ecp_gradient RbH/def2-SVP+ECP (29 bf) vs old @1t | 6 | 0.1292 | 0.1682 | 0.774 | 0.725 .. 0.825 | first faster |
| scf/ecp_gradient RbH/def2-SVP+ECP (29 bf) vs noscr @1t | 6 | 0.1292 | 0.1272 | 1.014 | 0.969 .. 1.061 | no difference |
| scf/ecp_gradient RbH/def2-SVP+ECP (29 bf) vs old @8t | 6 | 0.04522 | 0.07593 | 0.611 | 0.549 .. 0.681 | first faster |
| scf/ecp_gradient RbH/def2-SVP+ECP (29 bf) vs noscr @8t | 6 | 0.04522 | 0.05115 | 0.895 | 0.755 .. 1.061 | no difference |
| scf/ecp CH3I/def2-SVP+ECP (55 bf) vs old @1t | 6 | 0.3433 | 0.4669 | 0.735 | 0.711 .. 0.760 | first faster |
| scf/ecp CH3I/def2-SVP+ECP (55 bf) vs noscr @1t | 6 | 0.3433 | 0.3389 | 1.010 | 0.983 .. 1.038 | no difference |
| scf/ecp CH3I/def2-SVP+ECP (55 bf) vs old @8t | 6 | 0.09135 | 0.1123 | 0.780 | 0.696 .. 0.874 | first faster |
| scf/ecp CH3I/def2-SVP+ECP (55 bf) vs noscr @8t | 6 | 0.09135 | 0.1002 | 0.911 | 0.842 .. 0.986 | first faster |
| scf/ecp_gradient CH3I/def2-SVP+ECP (55 bf) vs old @1t | 6 | 1.436 | 1.848 | 0.779 | 0.767 .. 0.791 | first faster |
| scf/ecp_gradient CH3I/def2-SVP+ECP (55 bf) vs noscr @1t | 6 | 1.436 | 1.426 | 1.012 | 0.992 .. 1.033 | no difference |
| scf/ecp_gradient CH3I/def2-SVP+ECP (55 bf) vs old @8t | 6 | 0.438 | 0.5414 | 0.805 | 0.766 .. 0.846 | first faster |
| scf/ecp_gradient CH3I/def2-SVP+ECP (55 bf) vs noscr @8t | 6 | 0.438 | 0.4489 | 0.997 | 0.898 .. 1.107 | no difference |
| scf/StoredJK contract J water/cc-pVTZ vs old @1t | 6 | 0.00271 | 0.003437 | 0.783 | 0.772 .. 0.795 | first faster |
| scf/StoredJK contract J water/cc-pVTZ vs old @8t | 6 | 0.0005474 | 0.0006679 | 0.832 | 0.787 .. 0.879 | first faster |
| scf/StoredJK contract K water/cc-pVTZ vs old @1t | 6 | 0.00553 | 0.00553 | 0.984 | 0.945 .. 1.024 | no difference |
| scf/StoredJK contract K water/cc-pVTZ vs old @8t | 6 | 0.0009791 | 0.0009765 | 0.992 | 0.972 .. 1.011 | no difference |
| scf/StoredJK contract J+K water/cc-pVTZ vs old @1t | 6 | 0.007394 | 0.008465 | 0.877 | 0.865 .. 0.889 | first faster |
| scf/StoredJK contract J+K water/cc-pVTZ vs old @8t | 6 | 0.001294 | 0.001429 | 0.906 | 0.873 .. 0.940 | first faster |
| scf/StoredJK contract nonsymmetric_k symmetric D water/cc-pVTZ vs old @1t | 6 | 0.007787 | 0.01367 | 0.576 | 0.553 .. 0.599 | first faster |
| scf/StoredJK contract nonsymmetric_k symmetric D water/cc-pVTZ vs nsk off @1t | 6 | 0.007787 | 0.007884 | 0.990 | 0.964 .. 1.017 | no difference |
| scf/StoredJK contract nonsymmetric_k symmetric D water/cc-pVTZ vs old @8t | 6 | 0.00134 | 0.002257 | 0.604 | 0.585 .. 0.624 | first faster |
| scf/StoredJK contract nonsymmetric_k symmetric D water/cc-pVTZ vs nsk off @8t | 6 | 0.00134 | 0.001308 | 0.998 | 0.938 .. 1.063 | no difference |
| scf/StoredJK contract J benzene/def2-SVP vs old @1t | 6 | 0.04629 | 0.04954 | 0.945 | 0.864 .. 1.033 | no difference |
| scf/StoredJK contract J benzene/def2-SVP vs old @8t | 6 | 0.006373 | 0.006818 | 0.937 | 0.878 .. 1.000 | no difference |
| scf/StoredJK contract K benzene/def2-SVP vs old @1t | 6 | 0.06873 | 0.06734 | 1.027 | 0.985 .. 1.070 | no difference |
| scf/StoredJK contract K benzene/def2-SVP vs old @8t | 6 | 0.00981 | 0.009661 | 1.025 | 0.942 .. 1.114 | no difference |
| scf/StoredJK contract J+K benzene/def2-SVP vs old @1t | 6 | 0.09012 | 0.0904 | 0.979 | 0.935 .. 1.026 | no difference |
| scf/StoredJK contract J+K benzene/def2-SVP vs old @8t | 6 | 0.01276 | 0.01315 | 0.964 | 0.857 .. 1.083 | no difference |
| scf/StoredJK contract nonsymmetric_k symmetric D benzene/def2-SVP vs old @1t | 6 | 0.08521 | 0.1307 | 0.635 | 0.568 .. 0.709 | first faster |
| scf/StoredJK contract nonsymmetric_k symmetric D benzene/def2-SVP vs nsk off @1t | 6 | 0.08521 | 0.08578 | 1.007 | 0.952 .. 1.066 | no difference |
| scf/StoredJK contract nonsymmetric_k symmetric D benzene/def2-SVP vs old @8t | 6 | 0.01279 | 0.0207 | 0.635 | 0.606 .. 0.666 | first faster |
| scf/StoredJK contract nonsymmetric_k symmetric D benzene/def2-SVP vs nsk off @8t | 6 | 0.01279 | 0.0129 | 1.003 | 0.947 .. 1.062 | no difference |

## Driver log

```
2026-11-28 15:31:13 driver started; run window 2026-11-28 22:00 .. 2026-11-29 02:00; exe D:\Claude_Integration\build\t-bench\bench\bite_bench.exe; base ''
2026-11-28 22:00:24 total CPU load before the run (20 s average): 4.6 %
2026-11-28 22:00:24 largest CPU consumers so far: timeout=142800s, CoreDirector=117629s, sciebo=21943s, firefox=19410s, claude=18667s, firefox=17070s
2026-11-28 22:34:07 round 1 scf: exit 0, 33,6 min, load after 4,5 %
2026-11-28 23:07:39 round 2 scf: exit 0, 33,4 min, load after 4,7 %
2026-11-28 23:41:07 round 3 scf: exit 0, 33,4 min, load after 4,3 %
2026-11-29 00:14:52 round 4 scf: exit 0, 33,6 min, load after 4,6 %
2026-11-29 00:48:34 round 5 scf: exit 0, 33,6 min, load after 4,5 %
2026-11-29 01:22:25 round 6 scf: exit 0, 33,8 min, load after 4,2 %
2026-11-29 01:22:25 round 7 scf: skipped, 37.6 min left, needs about 33.8
2026-11-29 01:22:25 finished: 6 jobs in 6 complete or partial rounds; lock released
```

## A/B of two builds, group ab2 (new / base, paired inside each round)

| case | n pairs | base, median (s) | new, median (s) | new / base | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| 1e/benzene/def2-TZVP overlap | 168 | 0.000643 | 0.0006474 | 1.007 | 1.005 .. 1.008 | new slower |
| 1e/benzene/def2-TZVP kinetic | 168 | 0.0007958 | 0.0007994 | 1.005 | 1.004 .. 1.007 | new slower |
| 1e/benzene/def2-TZVP nuclear | 168 | 0.007181 | 0.007136 | 0.993 | 0.992 .. 0.994 | new faster |
| 1e/benzene/def2-TZVP dipole | 168 | 0.0013 | 0.001337 | 1.028 | 1.027 .. 1.029 | new slower |
| 1e/benzene/def2-TZVP second moment | 168 | 0.002195 | 0.002243 | 1.021 | 1.020 .. 1.022 | new slower |
| 2c/benzene/def2-universal-jkfit (P\|Q) | 168 | 0.003636 | 0.003605 | 0.991 | 0.988 .. 0.993 | new faster |
| 2c/water/cc-pv6z-rifit (P\|Q) | 168 | 0.003712 | 0.003646 | 0.979 | 0.975 .. 0.984 | new faster |
| 3c/water/def2-svp+jkfit (ab\|P) | 168 | 0.0007904 | 0.0008075 | 1.022 | 1.020 .. 1.024 | new slower |
| 3c/benzene/def2-svp+jkfit (ab\|P) | 168 | 0.06208 | 0.0636 | 1.025 | 1.024 .. 1.027 | new slower |
| 3c/benzene/def2-tzvp+jkfit (ab\|P) a>=b | 168 | 0.1052 | 0.1079 | 1.037 | 0.974 .. 1.104 | no difference |
| 3c/benzene/def2-svp+jkfit <abP> | 168 | 0.07043 | 0.07106 | 1.007 | 1.004 .. 1.011 | new slower |
| 4c/water/def2-SVP (ab\|cd) | 168 | 0.0009586 | 0.0009583 | 1.001 | 0.997 .. 1.004 | no difference |
| 4c/water/cc-pVTZ (ab\|cd) | 168 | 0.02604 | 0.02603 | 0.999 | 0.997 .. 1.000 | new faster |
| 4c/benzene/def2-SVP (ab\|cd) | 168 | 0.3733 | 0.372 | 0.996 | 0.995 .. 0.998 | new faster |
| micro/(ss\|ss) K=1 | 168 | 2.124e-08 | 2.125e-08 | 0.998 | 0.992 .. 1.003 | no difference |
| micro/(pp\|pp) K=1 | 168 | 3.024e-07 | 3.01e-07 | 0.993 | 0.991 .. 0.995 | new faster |
| micro/(dd\|dd) K=1 | 168 | 2.692e-06 | 2.686e-06 | 0.996 | 0.993 .. 0.999 | new faster |
| micro/(ff\|ff) K=1 | 168 | 2.084e-05 | 2.083e-05 | 0.999 | 0.998 .. 1.000 | new faster |
| micro/(gg\|gg) K=1 | 168 | 0.0001124 | 0.0001126 | 1.001 | 1.000 .. 1.002 | new slower |
| micro/(ii\|ii) K=1 | 168 | 0.001561 | 0.001564 | 1.002 | 1.000 .. 1.003 | new slower |
| micro/(ss\|s) K=1 | 168 | 2.513e-08 | 2.513e-08 | 0.994 | 0.983 .. 1.004 | no difference |
| micro/(pp\|d) K=1 | 168 | 1.887e-07 | 1.912e-07 | 1.010 | 1.003 .. 1.018 | new slower |
| micro/(dd\|f) K=1 | 168 | 1.126e-06 | 1.114e-06 | 0.989 | 0.984 .. 0.993 | new faster |
| micro/(ff\|g) K=1 | 168 | 5.574e-06 | 5.597e-06 | 1.004 | 1.002 .. 1.007 | new slower |
| micro/(gg\|i) K=1 | 168 | 2.574e-05 | 2.564e-05 | 0.997 | 0.995 .. 0.998 | new faster |
| micro/(ss\|ss) K=3 | 168 | 4.823e-07 | 4.825e-07 | 1.000 | 0.999 .. 1.001 | no difference |
| micro/(pp\|pp) K=3 | 168 | 4.945e-06 | 4.936e-06 | 0.998 | 0.997 .. 1.000 | new faster |
| micro/(dd\|dd) K=3 | 168 | 0.0001102 | 0.0001105 | 1.003 | 1.002 .. 1.003 | new slower |
| micro/(ff\|ff) K=3 | 168 | 0.001014 | 0.001016 | 1.001 | 1.000 .. 1.002 | no difference |
| micro/(gg\|gg) K=3 | 168 | 0.005834 | 0.005834 | 1.000 | 0.999 .. 1.001 | no difference |
| micro/(ii\|ii) K=3 | 168 | 0.09928 | 0.09958 | 1.003 | 1.002 .. 1.003 | new slower |
| micro/(ss\|s) K=3 | 168 | 2.972e-07 | 2.973e-07 | 1.001 | 0.999 .. 1.003 | no difference |
| micro/(pp\|d) K=3 | 168 | 2.143e-06 | 2.108e-06 | 0.984 | 0.982 .. 0.986 | new faster |
| micro/(dd\|f) K=3 | 168 | 9.51e-06 | 9.407e-06 | 0.990 | 0.988 .. 0.992 | new faster |
| micro/(ff\|g) K=3 | 168 | 5.155e-05 | 5.153e-05 | 1.000 | 0.999 .. 1.001 | no difference |
| micro/(gg\|i) K=3 | 168 | 0.0002178 | 0.0002178 | 1.000 | 1.000 .. 1.001 | no difference |
| batch/Boys mmax=0 x256 SIMD vs scalar [W=4] | 168 | 4.098e-05 | 4.13e-05 | 0.999 | 0.995 .. 1.003 | no difference |
| batch/Boys mmax=4 x256 SIMD vs scalar [W=4] | 168 | 0.0001002 | 0.0001005 | 1.001 | 0.999 .. 1.004 | no difference |
| batch/Boys mmax=8 x256 SIMD vs scalar [W=4] | 168 | 0.0001263 | 0.0001265 | 1.002 | 1.001 .. 1.004 | new slower |
| batch/Boys mmax=16 x256 SIMD vs scalar [W=4] | 168 | 0.0001857 | 0.0001858 | 1.001 | 1.000 .. 1.003 | no difference |
| batch/Boys mmax=24 x256 SIMD vs scalar [W=4] | 168 | 0.0002463 | 0.0002465 | 1.001 | 1.000 .. 1.002 | no difference |
| batch/Hermite R L=0 x64 batch vs scalar loop [W=4] | 168 | 7.516e-06 | 7.486e-06 | 0.998 | 0.994 .. 1.002 | no difference |
| batch/Hermite R L=4 x64 batch vs scalar loop [W=4] | 168 | 2.972e-05 | 2.978e-05 | 1.004 | 0.998 .. 1.009 | no difference |
| batch/Hermite R L=8 x64 batch vs scalar loop [W=4] | 168 | 0.0001183 | 0.0001185 | 1.003 | 0.999 .. 1.007 | no difference |
| batch/Hermite R L=12 x64 batch vs scalar loop [W=4] | 168 | 0.0003283 | 0.0003302 | 1.005 | 1.003 .. 1.007 | new slower |
| batch/Hermite R L=20 x64 batch vs scalar loop [W=4] | 168 | 0.001728 | 0.00173 | 1.002 | 1.000 .. 1.005 | no difference |
| batch/benzene/def2-TZVP nuclear 12 nuclei vs libcint | 168 | 0.00719 | 0.007143 | 0.994 | 0.992 .. 0.996 | new faster |
| batch/benzene/def2-TZVP nuclear 12 nuclei vs previous scalar | 168 | 0.007185 | 0.007138 | 0.993 | 0.991 .. 0.995 | new faster |
| batch/benzene/def2-TZVP 2000 point charges vs previous scalar (a>=b) | 168 | 0.1796 | 0.1797 | 1.002 | 0.998 .. 1.006 | no difference |

## Driver log

```
2026-11-29 01:22:25 driver started; run window 2026-11-29 01:22 .. 2026-11-29 06:30; exe D:\Claude_Integration\build\t-bench\bench\bite_bench.exe; base ''
2026-11-29 01:22:46 total CPU load before the run (20 s average): 4.5 %
2026-11-29 01:22:46 largest CPU consumers so far: timeout=151068s, CoreDirector=118982s, sciebo=21963s, firefox=19532s, claude=18781s, firefox=17158s
2026-11-29 01:26:24 round 1 ab2: exit 0/0/0/0, 3,5 min, load after 5 %
2026-11-29 01:30:02 round 2 ab2: exit 0/0/0/0, 3,5 min, load after 5,2 %
2026-11-29 01:33:40 round 3 ab2: exit 0/0/0/0, 3,5 min, load after 7 %
2026-11-29 01:37:21 round 4 ab2: exit 0/0/0/0, 3,6 min, load after 4,6 %
2026-11-29 01:40:59 round 5 ab2: exit 0/0/0/0, 3,5 min, load after 5,2 %
2026-11-29 01:44:37 round 6 ab2: exit 0/0/0/0, 3,5 min, load after 5 %
2026-11-29 01:48:16 round 7 ab2: exit 0/0/0/0, 3,5 min, load after 4,7 %
2026-11-29 01:51:55 round 8 ab2: exit 0/0/0/0, 3,5 min, load after 4,9 %
2026-11-29 01:55:33 round 9 ab2: exit 0/0/0/0, 3,5 min, load after 4,6 %
2026-11-29 01:59:12 round 10 ab2: exit 0/0/0/0, 3,5 min, load after 3,9 %
2026-11-29 02:02:51 round 11 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-29 02:06:29 round 12 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-29 02:10:08 round 13 ab2: exit 0/0/0/0, 3,6 min, load after 4,3 %
2026-11-29 02:13:47 round 14 ab2: exit 0/0/0/0, 3,5 min, load after 5,2 %
2026-11-29 02:17:26 round 15 ab2: exit 0/0/0/0, 3,5 min, load after 4,4 %
2026-11-29 02:21:05 round 16 ab2: exit 0/0/0/0, 3,6 min, load after 4,9 %
2026-11-29 02:24:44 round 17 ab2: exit 0/0/0/0, 3,5 min, load after 4,6 %
2026-11-29 02:28:22 round 18 ab2: exit 0/0/0/0, 3,5 min, load after 4,3 %
2026-11-29 02:32:01 round 19 ab2: exit 0/0/0/0, 3,5 min, load after 4,7 %
2026-11-29 02:35:40 round 20 ab2: exit 0/0/0/0, 3,5 min, load after 4,4 %
2026-11-29 02:39:18 round 21 ab2: exit 0/0/0/0, 3,5 min, load after 4,2 %
2026-11-29 02:42:56 round 22 ab2: exit 0/0/0/0, 3,5 min, load after 4 %
2026-11-29 02:46:34 round 23 ab2: exit 0/0/0/0, 3,5 min, load after 4,8 %
2026-11-29 02:50:13 round 24 ab2: exit 0/0/0/0, 3,5 min, load after 3,8 %
2026-11-29 02:53:52 round 25 ab2: exit 0/0/0/0, 3,5 min, load after 5 %
2026-11-29 02:57:31 round 26 ab2: exit 0/0/0/0, 3,5 min, load after 4,3 %
2026-11-29 03:01:10 round 27 ab2: exit 0/0/0/0, 3,5 min, load after 5,1 %
2026-11-29 03:04:48 round 28 ab2: exit 0/0/0/0, 3,5 min, load after 3,9 %
2026-11-29 03:08:27 round 29 ab2: exit 0/0/0/0, 3,5 min, load after 4,8 %
2026-11-29 03:12:06 round 30 ab2: exit 0/0/0/0, 3,5 min, load after 4,3 %
2026-11-29 03:15:44 round 31 ab2: exit 0/0/0/0, 3,5 min, load after 4,3 %
2026-11-29 03:19:23 round 32 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-29 03:23:02 round 33 ab2: exit 0/0/0/0, 3,5 min, load after 4,8 %
2026-11-29 03:26:40 round 34 ab2: exit 0/0/0/0, 3,5 min, load after 4,6 %
2026-11-29 03:30:19 round 35 ab2: exit 0/0/0/0, 3,5 min, load after 5,3 %
2026-11-29 03:33:56 round 36 ab2: exit 0/0/0/0, 3,5 min, load after 4,7 %
2026-11-29 03:37:35 round 37 ab2: exit 0/0/0/0, 3,5 min, load after 6,8 %
2026-11-29 03:41:14 round 38 ab2: exit 0/0/0/0, 3,5 min, load after 4,4 %
2026-11-29 03:44:53 round 39 ab2: exit 0/0/0/0, 3,6 min, load after 4,9 %
2026-11-29 03:48:32 round 40 ab2: exit 0/0/0/0, 3,6 min, load after 4,5 %
2026-11-29 03:52:12 round 41 ab2: exit 0/0/0/0, 3,6 min, load after 4,6 %
2026-11-29 03:55:50 round 42 ab2: exit 0/0/0/0, 3,5 min, load after 4,8 %
2026-11-29 03:59:29 round 43 ab2: exit 0/0/0/0, 3,6 min, load after 4,4 %
2026-11-29 04:03:08 round 44 ab2: exit 0/0/0/0, 3,6 min, load after 4,2 %
2026-11-29 04:06:48 round 45 ab2: exit 0/0/0/0, 3,6 min, load after 3,9 %
2026-11-29 04:10:28 round 46 ab2: exit 0/0/0/0, 3,6 min, load after 4,4 %
2026-11-29 04:14:07 round 47 ab2: exit 0/0/0/0, 3,6 min, load after 4,9 %
2026-11-29 04:17:45 round 48 ab2: exit 0/0/0/0, 3,5 min, load after 4,4 %
2026-11-29 04:21:23 round 49 ab2: exit 0/0/0/0, 3,5 min, load after 5,1 %
2026-11-29 04:25:01 round 50 ab2: exit 0/0/0/0, 3,5 min, load after 5,1 %
2026-11-29 04:28:39 round 51 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-29 04:32:17 round 52 ab2: exit 0/0/0/0, 3,5 min, load after 4,9 %
2026-11-29 04:35:55 round 53 ab2: exit 0/0/0/0, 3,5 min, load after 4,6 %
2026-11-29 04:39:33 round 54 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-29 04:43:11 round 55 ab2: exit 0/0/0/0, 3,5 min, load after 4,7 %
2026-11-29 04:46:49 round 56 ab2: exit 0/0/0/0, 3,5 min, load after 5 %
2026-11-29 04:50:27 round 57 ab2: exit 0/0/0/0, 3,5 min, load after 6,6 %
2026-11-29 04:54:05 round 58 ab2: exit 0/0/0/0, 3,5 min, load after 4,2 %
2026-11-29 04:57:43 round 59 ab2: exit 0/0/0/0, 3,5 min, load after 4,9 %
2026-11-29 05:01:21 round 60 ab2: exit 0/0/0/0, 3,5 min, load after 4,4 %
2026-11-29 05:04:59 round 61 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-29 05:08:38 round 62 ab2: exit 0/0/0/0, 3,5 min, load after 4,4 %
2026-11-29 05:12:16 round 63 ab2: exit 0/0/0/0, 3,5 min, load after 3,8 %
2026-11-29 05:15:54 round 64 ab2: exit 0/0/0/0, 3,5 min, load after 5 %
2026-11-29 05:19:32 round 65 ab2: exit 0/0/0/0, 3,5 min, load after 4,8 %
2026-11-29 05:23:10 round 66 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-29 05:26:48 round 67 ab2: exit 0/0/0/0, 3,5 min, load after 4,4 %
2026-11-29 05:30:26 round 68 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-29 05:34:04 round 69 ab2: exit 0/0/0/0, 3,5 min, load after 4 %
2026-11-29 05:37:41 round 70 ab2: exit 0/0/0/0, 3,5 min, load after 4,1 %
2026-11-29 05:41:20 round 71 ab2: exit 0/0/0/0, 3,5 min, load after 4,6 %
2026-11-29 05:44:58 round 72 ab2: exit 0/0/0/0, 3,5 min, load after 6,4 %
2026-11-29 05:48:35 round 73 ab2: exit 0/0/0/0, 3,5 min, load after 4,3 %
2026-11-29 05:52:13 round 74 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-29 05:55:51 round 75 ab2: exit 0/0/0/0, 3,5 min, load after 4,4 %
2026-11-29 05:59:29 round 76 ab2: exit 0/0/0/0, 3,5 min, load after 4,4 %
2026-11-29 06:03:07 round 77 ab2: exit 0/0/0/0, 3,5 min, load after 4 %
2026-11-29 06:06:45 round 78 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-29 06:10:24 round 79 ab2: exit 0/0/0/0, 3,5 min, load after 4,3 %
2026-11-29 06:14:02 round 80 ab2: exit 0/0/0/0, 3,5 min, load after 5,6 %
2026-11-29 06:17:39 round 81 ab2: exit 0/0/0/0, 3,5 min, load after 5,3 %
2026-11-29 06:21:17 round 82 ab2: exit 0/0/0/0, 3,5 min, load after 4,7 %
2026-11-29 06:24:55 round 83 ab2: exit 0/0/0/0, 3,5 min, load after 4,5 %
2026-11-29 06:28:33 round 84 ab2: exit 0/0/0/0, 3,5 min, load after 4,1 %
2026-11-29 06:28:33 round 85 ab2: skipped, 1.4 min left, needs about 3.5
2026-11-29 06:28:33 finished: 84 jobs in 84 complete or partial rounds; lock released
```
