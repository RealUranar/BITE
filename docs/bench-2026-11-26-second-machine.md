# Timing summary: overnight-2026-11-26

CPU: 13th Gen Intel(R) Core(TM) i9-13900; compiler: clang 22.1.8  (clang-cl, _MSC_VER=1951); arch: x86-64-v3; build: RelWithDebInfo.
Times are the minimum over the repetitions inside one benchmark run; n = number of runs (rounds). Ratio = first side / second side, geometric mean over the runs with a 95 % interval.

## all (26 runs)

| case | n | first side, median of minima (s) | second side (s) | ratio | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| 1e/benzene/def2-TZVP overlap | 26 | 0.0006428 | 0.0009318 | 0.690 | 0.689 .. 0.691 | first faster |
| 1e/benzene/def2-TZVP kinetic | 26 | 0.0007954 | 0.001803 | 0.441 | 0.440 .. 0.443 | first faster |
| 1e/benzene/def2-TZVP nuclear | 26 | 0.007163 | 0.05584 | 0.128 | 0.128 .. 0.128 | first faster |
| 1e/benzene/def2-TZVP dipole | 26 | 0.0013 | 0.001471 | 0.884 | 0.883 .. 0.886 | first faster |
| 1e/benzene/def2-TZVP second moment | 26 | 0.002193 | 0.002814 | 0.780 | 0.779 .. 0.781 | first faster |
| 2c/benzene/def2-universal-jkfit (P\|Q) | 26 | 0.003636 | 0.004112 | 0.885 | 0.883 .. 0.888 | first faster |
| 2c/water/cc-pv6z-rifit (P\|Q) | 26 | 0.003729 | 0.004206 | 0.889 | 0.886 .. 0.893 | first faster |
| 3c/water/def2-svp+jkfit (ab\|P) | 26 | 0.0007926 | 0.001304 | 0.608 | 0.605 .. 0.611 | first faster |
| 3c/benzene/def2-svp+jkfit (ab\|P) | 26 | 0.06185 | 0.1465 | 0.422 | 0.420 .. 0.424 | first faster |
| 3c/benzene/def2-tzvp+jkfit (ab\|P) a>=b | 26 | 0.1049 | 0.2151 | 0.488 | 0.486 .. 0.489 | first faster |
| 3c/benzene/def2-svp+jkfit <abP> | 26 | 0.07014 | 0.1098 | 0.640 | 0.637 .. 0.644 | first faster |
| 4c/water/def2-SVP (ab\|cd) | 26 | 0.0009586 | 0.001827 | 0.520 | 0.517 .. 0.523 | first faster |
| 4c/water/cc-pVTZ (ab\|cd) | 26 | 0.02593 | 0.0604 | 0.430 | 0.428 .. 0.431 | first faster |
| 4c/benzene/def2-SVP (ab\|cd) | 26 | 0.3719 | 0.6707 | 0.555 | 0.554 .. 0.556 | first faster |
| micro/(ss\|ss) K=1 | 26 | 2.125e-08 | 5.835e-08 | 0.365 | 0.362 .. 0.369 | first faster |
| micro/(pp\|pp) K=1 | 26 | 3.026e-07 | 3.489e-07 | 0.868 | 0.866 .. 0.871 | first faster |
| micro/(dd\|dd) K=1 | 26 | 2.692e-06 | 3.371e-06 | 0.801 | 0.797 .. 0.806 | first faster |
| micro/(ff\|ff) K=1 | 26 | 2.092e-05 | 2.95e-05 | 0.709 | 0.708 .. 0.710 | first faster |
| micro/(gg\|gg) K=1 | 26 | 0.0001126 | 0.0001809 | 0.622 | 0.622 .. 0.623 | first faster |
| micro/(ii\|ii) K=1 | 26 | 0.001556 | 0.004916 | 0.317 | 0.315 .. 0.318 | first faster |
| micro/(ss\|s) K=1 | 26 | 2.513e-08 | 5.595e-08 | 0.449 | 0.447 .. 0.451 | first faster |
| micro/(pp\|d) K=1 | 26 | 1.883e-07 | 2.443e-07 | 0.777 | 0.768 .. 0.786 | first faster |
| micro/(dd\|f) K=1 | 26 | 1.13e-06 | 8.084e-07 | 1.421 | 1.387 .. 1.455 | first slower |
| micro/(ff\|g) K=1 | 26 | 5.578e-06 | 5.393e-06 | 1.035 | 1.032 .. 1.039 | first slower |
| micro/(gg\|i) K=1 | 26 | 2.58e-05 | 3.027e-05 | 0.857 | 0.854 .. 0.860 | first faster |
| micro/(ss\|ss) K=3 | 26 | 4.826e-07 | 1.24e-06 | 0.390 | 0.388 .. 0.392 | first faster |
| micro/(pp\|pp) K=3 | 26 | 4.942e-06 | 1.668e-05 | 0.297 | 0.296 .. 0.297 | first faster |
| micro/(dd\|dd) K=3 | 26 | 0.0001102 | 0.0001912 | 0.577 | 0.575 .. 0.578 | first faster |
| micro/(ff\|ff) K=3 | 26 | 0.001013 | 0.001821 | 0.556 | 0.555 .. 0.557 | first faster |
| micro/(gg\|gg) K=3 | 26 | 0.005824 | 0.01201 | 0.485 | 0.484 .. 0.487 | first faster |
| micro/(ii\|ii) K=3 | 26 | 0.09918 | 0.2187 | 0.453 | 0.453 .. 0.454 | first faster |
| micro/(ss\|s) K=3 | 26 | 2.972e-07 | 4.568e-07 | 0.653 | 0.646 .. 0.660 | first faster |
| micro/(pp\|d) K=3 | 26 | 2.147e-06 | 4.117e-06 | 0.523 | 0.521 .. 0.525 | first faster |
| micro/(dd\|f) K=3 | 26 | 9.496e-06 | 1.712e-05 | 0.556 | 0.554 .. 0.559 | first faster |
| micro/(ff\|g) K=3 | 26 | 5.16e-05 | 0.0001284 | 0.402 | 0.401 .. 0.402 | first faster |
| micro/(gg\|i) K=3 | 26 | 0.000218 | 0.0004451 | 0.492 | 0.490 .. 0.493 | first faster |
| batch/Boys mmax=0 x256 SIMD vs scalar [W=4] | 26 | 4.143e-05 | 0.0001 | 0.412 | 0.408 .. 0.415 | first faster |
| batch/Boys mmax=4 x256 SIMD vs scalar [W=4] | 26 | 0.0001006 | 0.0002185 | 0.460 | 0.458 .. 0.463 | first faster |
| batch/Boys mmax=8 x256 SIMD vs scalar [W=4] | 26 | 0.0001263 | 0.0003308 | 0.382 | 0.381 .. 0.383 | first faster |
| batch/Boys mmax=16 x256 SIMD vs scalar [W=4] | 26 | 0.0001858 | 0.0005669 | 0.328 | 0.328 .. 0.329 | first faster |
| batch/Boys mmax=24 x256 SIMD vs scalar [W=4] | 26 | 0.0002468 | 0.0007557 | 0.327 | 0.326 .. 0.328 | first faster |
| batch/Hermite R L=0 x64 batch vs scalar loop [W=4] | 26 | 7.49e-06 | 3.281e-05 | 0.229 | 0.228 .. 0.229 | first faster |
| batch/Hermite R L=4 x64 batch vs scalar loop [W=4] | 26 | 2.991e-05 | 0.0001719 | 0.177 | 0.173 .. 0.181 | first faster |
| batch/Hermite R L=8 x64 batch vs scalar loop [W=4] | 26 | 0.0001188 | 0.0009255 | 0.129 | 0.128 .. 0.130 | first faster |
| batch/Hermite R L=12 x64 batch vs scalar loop [W=4] | 26 | 0.0003294 | 0.002702 | 0.122 | 0.122 .. 0.122 | first faster |
| batch/Hermite R L=20 x64 batch vs scalar loop [W=4] | 26 | 0.00173 | 0.01166 | 0.148 | 0.148 .. 0.149 | first faster |
| batch/benzene/def2-TZVP nuclear 12 nuclei vs libcint | 26 | 0.00718 | 0.05588 | 0.129 | 0.128 .. 0.129 | first faster |
| batch/benzene/def2-TZVP nuclear 12 nuclei vs previous scalar | 26 | 0.007177 | 0.01623 | 0.442 | 0.441 .. 0.444 | first faster |
| batch/benzene/def2-TZVP 2000 point charges vs previous scalar (a>=b) | 26 | 0.1789 | 0.9425 | 0.191 | 0.189 .. 0.192 | first faster |

## contracted (26 runs)

| case | n | first side, median of minima (s) | second side (s) | ratio | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| contracted/gamma decane/def2-SVP+jkfit vs dense @1t | 26 | 0.09959 | 0.2068 | 0.484 | 0.480 .. 0.487 | first faster |
| contracted/gamma decane/def2-SVP+jkfit vs libcint @1t | 26 | 0.09959 | 0.6438 | 0.155 | 0.154 .. 0.156 | first faster |
| contracted/gamma decane/def2-SVP+jkfit vs dense @8t | 26 | 0.02 | 0.05236 | 0.379 | 0.359 .. 0.401 | first faster |
| contracted/gamma decane/def2-SVP+jkfit vs libcint @8t | 26 | 0.02 | 0.1291 | 0.156 | 0.147 .. 0.164 | first faster |
| contracted/gamma decane/def2-SVP+jkfit vs dense @32t | 26 | 0.01085 | 0.02602 | 0.413 | 0.407 .. 0.419 | first faster |
| contracted/gamma decane/def2-SVP+jkfit vs libcint @32t | 26 | 0.01085 | 0.04685 | 0.231 | 0.227 .. 0.234 | first faster |
| contracted/J(c) decane/def2-SVP+jkfit vs dense @1t | 26 | 0.1228 | 0.2336 | 0.548 | 0.515 .. 0.583 | first faster |
| contracted/J(c) decane/def2-SVP+jkfit vs libcint @1t | 26 | 0.1228 | 0.7674 | 0.167 | 0.159 .. 0.176 | first faster |
| contracted/J(c) decane/def2-SVP+jkfit vs dense @8t | 26 | 0.0215 | 0.05775 | 0.395 | 0.364 .. 0.429 | first faster |
| contracted/J(c) decane/def2-SVP+jkfit vs libcint @8t | 26 | 0.0215 | 0.1233 | 0.185 | 0.171 .. 0.200 | first faster |
| contracted/J(c) decane/def2-SVP+jkfit vs dense @32t | 26 | 0.009391 | 0.02584 | 0.361 | 0.357 .. 0.365 | first faster |
| contracted/J(c) decane/def2-SVP+jkfit vs libcint @32t | 26 | 0.009391 | 0.04575 | 0.202 | 0.196 .. 0.208 | first faster |
| contracted/RI fit decane/def2-SVP+jkfit vs dense @1t | 26 | 0.151 | 0.2917 | 0.537 | 0.498 .. 0.578 | first faster |
| contracted/RI fit decane/def2-SVP+jkfit vs libcint @1t | 26 | 0.151 | 0.8053 | 0.191 | 0.180 .. 0.203 | first faster |
| contracted/RI fit decane/def2-SVP+jkfit vs dense @8t | 26 | 0.03421 | 0.06639 | 0.522 | 0.499 .. 0.545 | first faster |
| contracted/RI fit decane/def2-SVP+jkfit vs libcint @8t | 26 | 0.03421 | 0.1375 | 0.250 | 0.240 .. 0.260 | first faster |
| contracted/RI fit decane/def2-SVP+jkfit vs dense @32t | 26 | 0.02473 | 0.03541 | 0.685 | 0.666 .. 0.704 | first faster |
| contracted/RI fit decane/def2-SVP+jkfit vs libcint @32t | 26 | 0.02473 | 0.05951 | 0.384 | 0.360 .. 0.411 | first faster |
| contracted/gamma benzene/def2-TZVP+jkfit vs dense @1t | 26 | 0.07459 | 0.1158 | 0.616 | 0.555 .. 0.683 | first faster |
| contracted/gamma benzene/def2-TZVP+jkfit vs libcint @1t | 26 | 0.07459 | 0.2748 | 0.270 | 0.245 .. 0.298 | first faster |
| contracted/gamma benzene/def2-TZVP+jkfit vs dense @8t | 26 | 0.007293 | 0.02126 | 0.336 | 0.321 .. 0.351 | first faster |
| contracted/gamma benzene/def2-TZVP+jkfit vs libcint @8t | 26 | 0.007293 | 0.04352 | 0.164 | 0.153 .. 0.177 | first faster |
| contracted/gamma benzene/def2-TZVP+jkfit vs dense @32t | 26 | 0.004729 | 0.01166 | 0.410 | 0.403 .. 0.417 | first faster |
| contracted/gamma benzene/def2-TZVP+jkfit vs libcint @32t | 26 | 0.004729 | 0.02015 | 0.226 | 0.217 .. 0.235 | first faster |
| contracted/J(c) benzene/def2-TZVP+jkfit vs dense @1t | 26 | 0.06868 | 0.1148 | 0.612 | 0.554 .. 0.675 | first faster |
| contracted/J(c) benzene/def2-TZVP+jkfit vs libcint @1t | 26 | 0.06868 | 0.2575 | 0.272 | 0.247 .. 0.299 | first faster |
| contracted/J(c) benzene/def2-TZVP+jkfit vs dense @8t | 26 | 0.007914 | 0.02271 | 0.349 | 0.328 .. 0.371 | first faster |
| contracted/J(c) benzene/def2-TZVP+jkfit vs libcint @8t | 26 | 0.007914 | 0.04209 | 0.187 | 0.173 .. 0.201 | first faster |
| contracted/J(c) benzene/def2-TZVP+jkfit vs dense @32t | 26 | 0.003985 | 0.0118 | 0.340 | 0.333 .. 0.347 | first faster |
| contracted/J(c) benzene/def2-TZVP+jkfit vs libcint @32t | 26 | 0.003985 | 0.02212 | 0.190 | 0.183 .. 0.198 | first faster |
| contracted/J+K benzene/def2-SVP vs dense @1t | 26 | 0.6117 | 0.8071 | 0.746 | 0.708 .. 0.786 | first faster |
| contracted/J+K benzene/def2-SVP vs libcint @1t | 26 | 0.6117 | 0.8837 | 0.677 | 0.649 .. 0.707 | first faster |
| contracted/J+K benzene/def2-SVP vs dense @8t | 26 | 0.1098 | 0.1891 | 0.576 | 0.558 .. 0.593 | first faster |
| contracted/J+K benzene/def2-SVP vs libcint @8t | 26 | 0.1098 | 0.1446 | 0.758 | 0.724 .. 0.792 | first faster |
| contracted/J+K benzene/def2-SVP vs dense @32t | 26 | 0.05908 | 0.1232 | 0.497 | 0.480 .. 0.514 | first faster |
| contracted/J+K benzene/def2-SVP vs libcint @32t | 26 | 0.05908 | 0.08531 | 0.707 | 0.662 .. 0.756 | first faster |
| contracted/J+K decane/def2-SVP vs libcint @1t | 26 | 7.527 | 9.353 | 0.801 | 0.786 .. 0.815 | first faster |
| contracted/J+K decane/def2-SVP vs libcint @8t | 26 | 1.328 | 1.59 | 0.818 | 0.795 .. 0.842 | first faster |
| contracted/J+K decane/def2-SVP vs libcint @32t | 26 | 0.8345 | 0.9269 | 0.878 | 0.842 .. 0.917 | first faster |

## deriv (26 runs)

| case | n | first side, median of minima (s) | second side (s) | ratio | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| deriv/benzene/def2-SVP int1e_ovlp | 26 | 0.0001939 | 0.0003354 | 0.578 | 0.577 .. 0.579 | first faster |
| deriv/benzene/def2-SVP int1e_ipovlp | 26 | 0.0003375 | 0.0005554 | 0.610 | 0.606 .. 0.614 | first faster |
| deriv/benzene/def2-SVP int1e_kin | 26 | 0.0002335 | 0.0006955 | 0.337 | 0.336 .. 0.337 | first faster |
| deriv/benzene/def2-SVP int1e_ipkin | 26 | 0.0008695 | 0.001349 | 0.645 | 0.644 .. 0.647 | first faster |
| deriv/benzene/def2-SVP int1e_nuc | 26 | 0.002485 | 0.01328 | 0.187 | 0.187 .. 0.188 | first faster |
| deriv/benzene/def2-SVP int1e_ipnuc | 26 | 0.009715 | 0.02953 | 0.329 | 0.328 .. 0.330 | first faster |
| deriv/benzene/jkfit int2c2e | 26 | 0.003645 | 0.004114 | 0.888 | 0.884 .. 0.892 | first faster |
| deriv/benzene/jkfit int2c2e_ip1 | 26 | 0.008437 | 0.008489 | 0.997 | 0.991 .. 1.002 | no difference |
| deriv/benzene/def2-SVP+jkfit int3c2e | 26 | 0.1133 | 0.1463 | 0.775 | 0.774 .. 0.776 | first faster |
| deriv/benzene/def2-SVP+jkfit int3c2e_ip1 | 26 | 0.2011 | 0.3174 | 0.634 | 0.633 .. 0.636 | first faster |
| deriv/benzene/def2-SVP+jkfit int3c2e_ip2 | 26 | 0.2142 | 0.3242 | 0.661 | 0.658 .. 0.663 | first faster |
| deriv/water/cc-pVTZ int2e | 26 | 0.02609 | 0.06024 | 0.434 | 0.432 .. 0.436 | first faster |
| deriv/water/cc-pVTZ int2e_ip1 | 26 | 0.05186 | 0.1339 | 0.388 | 0.387 .. 0.389 | first faster |
| deriv/(pp\|pp) K=1 int2e | 26 | 2.992e-07 | 3.233e-07 | 0.926 | 0.924 .. 0.927 | first faster |
| deriv/(pp\|pp) K=1 int2e_ip1 | 26 | 6.977e-07 | 7.324e-07 | 0.957 | 0.945 .. 0.968 | first faster |
| deriv/(dd\|dd) K=1 int2e | 26 | 2.675e-06 | 3.366e-06 | 0.797 | 0.793 .. 0.800 | first faster |
| deriv/(dd\|dd) K=1 int2e_ip1 | 26 | 7.044e-06 | 1.026e-05 | 0.688 | 0.686 .. 0.690 | first faster |
| deriv/(ff\|ff) K=1 int2e | 26 | 2.095e-05 | 2.734e-05 | 0.767 | 0.765 .. 0.769 | first faster |
| deriv/(ff\|ff) K=1 int2e_ip1 | 26 | 5.124e-05 | 7.626e-05 | 0.672 | 0.671 .. 0.673 | first faster |
| deriv/(dd\|f) K=1 int3c2e | 26 | 1.126e-06 | 9.206e-07 | 1.224 | 1.218 .. 1.230 | first slower |
| deriv/(dd\|f) K=1 int3c2e_ip1 | 26 | 4.893e-06 | 2.785e-06 | 1.758 | 1.750 .. 1.765 | first slower |
| deriv/(dd\|f) K=1 int3c2e_ip2 | 26 | 2.121e-06 | 2.859e-06 | 0.743 | 0.742 .. 0.745 | first faster |
| deriv/(ff\|g) K=1 int3c2e | 26 | 5.6e-06 | 5.262e-06 | 1.067 | 1.061 .. 1.073 | first slower |
| deriv/(ff\|g) K=1 int3c2e_ip1 | 26 | 2.59e-05 | 1.304e-05 | 1.987 | 1.981 .. 1.994 | first slower |
| deriv/(ff\|g) K=1 int3c2e_ip2 | 26 | 9.166e-06 | 1.31e-05 | 0.700 | 0.698 .. 0.702 | first faster |
| deriv/(dp\|h) K=1 int3c2e | 26 | 8.745e-07 | 2.155e-06 | 0.406 | 0.400 .. 0.412 | first faster |
| deriv/(dp\|h) K=1 int3c2e_ip1 | 26 | 2.822e-06 | 6.286e-06 | 0.452 | 0.449 .. 0.455 | first faster |
| deriv/(dp\|h) K=1 int3c2e_ip2 | 26 | 1.655e-06 | 6.306e-06 | 0.264 | 0.262 .. 0.265 | first faster |
| deriv/(pp\|pp) K=3 int2e | 26 | 4.935e-06 | 1.542e-05 | 0.320 | 0.320 .. 0.321 | first faster |
| deriv/(pp\|pp) K=3 int2e_ip1 | 26 | 9.668e-06 | 2.872e-05 | 0.337 | 0.336 .. 0.338 | first faster |
| deriv/(dd\|dd) K=3 int2e | 26 | 0.0001043 | 0.0001869 | 0.558 | 0.557 .. 0.560 | first faster |
| deriv/(dd\|dd) K=3 int2e_ip1 | 26 | 0.0001888 | 0.0004779 | 0.395 | 0.394 .. 0.396 | first faster |
| deriv/(ff\|ff) K=3 int2e | 26 | 0.001044 | 0.001911 | 0.546 | 0.545 .. 0.547 | first faster |
| deriv/(ff\|ff) K=3 int2e_ip1 | 26 | 0.001735 | 0.004405 | 0.394 | 0.393 .. 0.394 | first faster |
| deriv/(dd\|f) K=3 int3c2e | 26 | 9.89e-06 | 1.764e-05 | 0.560 | 0.558 .. 0.563 | first faster |
| deriv/(dd\|f) K=3 int3c2e_ip1 | 26 | 3.764e-05 | 4.785e-05 | 0.787 | 0.785 .. 0.788 | first faster |
| deriv/(dd\|f) K=3 int3c2e_ip2 | 26 | 1.622e-05 | 5.108e-05 | 0.318 | 0.318 .. 0.319 | first faster |
| deriv/(ff\|g) K=3 int3c2e | 26 | 5.165e-05 | 0.0001253 | 0.412 | 0.411 .. 0.412 | first faster |
| deriv/(ff\|g) K=3 int3c2e_ip1 | 26 | 0.0002349 | 0.0002436 | 0.964 | 0.962 .. 0.966 | first faster |
| deriv/(ff\|g) K=3 int3c2e_ip2 | 26 | 7.8e-05 | 0.0002444 | 0.319 | 0.319 .. 0.320 | first faster |
| deriv/(dp\|h) K=3 int3c2e | 26 | 7.201e-06 | 2.16e-05 | 0.334 | 0.332 .. 0.336 | first faster |
| deriv/(dp\|h) K=3 int3c2e_ip1 | 26 | 2.154e-05 | 5.196e-05 | 0.415 | 0.414 .. 0.416 | first faster |
| deriv/(dp\|h) K=3 int3c2e_ip2 | 26 | 1.233e-05 | 5.342e-05 | 0.231 | 0.231 .. 0.232 | first faster |
| deriv/benzene/def2-SVP overlap @8t | 26 | 6.235e-05 | 6.91e-05 | 0.859 | 0.798 .. 0.924 | first faster |
| deriv/benzene/def2-SVP overlap_deriv @8t | 26 | 8.205e-05 | 0.0002812 | 0.294 | 0.271 .. 0.318 | first faster |
| deriv/benzene/def2-SVP kinetic @8t | 26 | 5.81e-05 | 0.0001071 | 0.554 | 0.514 .. 0.597 | first faster |
| deriv/benzene/def2-SVP kinetic_deriv @8t | 26 | 0.0001191 | 0.0004446 | 0.279 | 0.264 .. 0.296 | first faster |
| deriv/benzene/def2-SVP nuclear @8t | 26 | 0.000242 | 0.001342 | 0.185 | 0.179 .. 0.191 | first faster |
| deriv/benzene/def2-SVP nuclear_deriv @8t | 26 | 0.0008366 | 0.005211 | 0.156 | 0.149 .. 0.162 | first faster |
| deriv/benzene/jkfit coulomb_2c @8t | 26 | 0.0004595 | 0.001495 | 0.311 | 0.298 .. 0.325 | first faster |
| deriv/benzene/jkfit coulomb_2c_deriv @8t | 26 | 0.0008568 | 0.002353 | 0.359 | 0.349 .. 0.370 | first faster |
| deriv/benzene/def2-SVP+jkfit coulomb_3c @8t | 26 | 0.00661 | 0.01465 | 0.447 | 0.431 .. 0.464 | first faster |
| deriv/benzene/def2-SVP+jkfit coulomb_3c_deriv_orb @8t | 26 | 0.03342 | 0.06322 | 0.522 | 0.501 .. 0.544 | first faster |
| deriv/benzene/def2-SVP+jkfit coulomb_3c_deriv_aux @8t | 26 | 0.02613 | 0.03411 | 0.755 | 0.724 .. 0.788 | first faster |
| deriv/benzene/def2-SVP+jkfit coulomb_3c_gradient (RI-J) @8t | 26 | 0.01379 | 0.1029 | 0.134 | 0.128 .. 0.140 | first faster |
| deriv/water/cc-pVTZ coulomb_4c @8t | 26 | 0.008625 | 0.01444 | 0.604 | 0.590 .. 0.618 | first faster |
| deriv/water/cc-pVTZ coulomb_4c_deriv @8t | 26 | 0.04751 | 0.1053 | 0.441 | 0.431 .. 0.451 | first faster |

## mt (26 runs)

| case | n | first side, median of minima (s) | second side (s) | ratio | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| mt/(ab\|P) benzene/def2-TZVP+jkfit dense @1t | 26 | 0.09683 | 0.2426 | 0.398 | 0.395 .. 0.401 | first faster |
| mt/(ab\|P) benzene/def2-TZVP+jkfit dense @8t | 26 | 0.01454 | 0.03295 | 0.440 | 0.435 .. 0.446 | first faster |
| mt/(ab\|P) benzene/def2-TZVP+jkfit dense @32t | 26 | 0.009726 | 0.01967 | 0.497 | 0.491 .. 0.504 | first faster |
| mt/(ab\|P) decane/def2-SVP+jkfit packed @1t | 26 | 0.1982 | 0.6591 | 0.302 | 0.298 .. 0.305 | first faster |
| mt/(ab\|P) decane/def2-SVP+jkfit packed @8t | 26 | 0.04155 | 0.1274 | 0.328 | 0.316 .. 0.340 | first faster |
| mt/(ab\|P) decane/def2-SVP+jkfit packed @32t | 26 | 0.01966 | 0.04703 | 0.417 | 0.415 .. 0.420 | first faster |
| mt/(ab\|cd) benzene/def2-SVP dense @1t | 26 | 0.6528 | 1.254 | 0.523 | 0.507 .. 0.540 | first faster |
| mt/(ab\|cd) benzene/def2-SVP dense @8t | 26 | 0.1142 | 0.2206 | 0.518 | 0.504 .. 0.532 | first faster |
| mt/(ab\|cd) benzene/def2-SVP dense @32t | 26 | 0.05723 | 0.1378 | 0.415 | 0.412 .. 0.418 | first faster |
| mt/(P\|Q) decane/jkfit @1t | 26 | 0.01792 | 0.01709 | 1.107 | 1.046 .. 1.171 | first slower |
| mt/(P\|Q) decane/jkfit @8t | 26 | 0.001808 | 0.002661 | 0.687 | 0.668 .. 0.707 | first faster |
| mt/(P\|Q) decane/jkfit @32t | 26 | 0.0009494 | 0.004711 | 0.202 | 0.192 .. 0.212 | first faster |
| mt/<abP> decane/def2-SVP+jkfit packed @1t | 26 | 0.3353 | 0.5812 | 0.585 | 0.562 .. 0.609 | first faster |
| mt/<abP> decane/def2-SVP+jkfit packed @8t | 26 | 0.05593 | 0.09716 | 0.580 | 0.555 .. 0.606 | first faster |
| mt/<abP> decane/def2-SVP+jkfit packed @32t | 26 | 0.02281 | 0.03717 | 0.613 | 0.607 .. 0.619 | first faster |

## scf (27 runs)

| case | n | first side, median of minima (s) | second side (s) | ratio | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| scf/ao_values benzene/def2-SVP d0 all vs scalar-ref | 27 | 0.004014 | 0.01609 | 0.253 | 0.245 .. 0.260 | first faster |
| scf/ao_values benzene/def2-SVP d1 all vs scalar-ref | 27 | 0.008808 | 0.02211 | 0.398 | 0.397 .. 0.399 | first faster |
| scf/ao_values benzene/def2-SVP d2 all vs scalar-ref | 27 | 0.01907 | 0.03749 | 0.510 | 0.507 .. 0.514 | first faster |
| scf/ao_values benzene/def2-SVP d0 list vs scalar-ref | 27 | 0.003522 | 0.01379 | 0.260 | 0.251 .. 0.269 | first faster |
| scf/ao_values benzene/def2-SVP d1 list vs scalar-ref | 27 | 0.007695 | 0.0194 | 0.397 | 0.396 .. 0.399 | first faster |
| scf/ao_values benzene/def2-SVP d2 list vs scalar-ref | 27 | 0.01703 | 0.03349 | 0.510 | 0.507 .. 0.513 | first faster |
| scf/ao_values benzene/def2-TZVP d0 all vs scalar-ref | 27 | 0.006967 | 0.02806 | 0.252 | 0.245 .. 0.259 | first faster |
| scf/ao_values benzene/def2-TZVP d1 all vs scalar-ref | 27 | 0.01589 | 0.04035 | 0.394 | 0.393 .. 0.394 | first faster |
| scf/ao_values benzene/def2-TZVP d2 all vs scalar-ref | 27 | 0.03488 | 0.07342 | 0.476 | 0.473 .. 0.479 | first faster |
| scf/ao_values benzene/def2-TZVP d0 list vs scalar-ref | 27 | 0.005925 | 0.02278 | 0.264 | 0.256 .. 0.272 | first faster |
| scf/ao_values benzene/def2-TZVP d1 list vs scalar-ref | 27 | 0.01362 | 0.03425 | 0.398 | 0.397 .. 0.400 | first faster |
| scf/ao_values benzene/def2-TZVP d2 list vs scalar-ref | 27 | 0.03052 | 0.06352 | 0.481 | 0.479 .. 0.483 | first faster |
| scf/ao_values decane/def2-SVP d0 all vs scalar-ref | 27 | 0.02479 | 0.1018 | 0.246 | 0.240 .. 0.253 | first faster |
| scf/ao_values decane/def2-SVP d1 all vs scalar-ref | 27 | 0.0544 | 0.1396 | 0.390 | 0.389 .. 0.390 | first faster |
| scf/ao_values decane/def2-SVP d2 all vs scalar-ref | 27 | 0.117 | 0.2353 | 0.499 | 0.495 .. 0.503 | first faster |
| scf/ao_values decane/def2-SVP d0 list vs scalar-ref | 27 | 0.01563 | 0.06133 | 0.260 | 0.251 .. 0.269 | first faster |
| scf/ao_values decane/def2-SVP d1 list vs scalar-ref | 27 | 0.03428 | 0.08527 | 0.403 | 0.402 .. 0.404 | first faster |
| scf/ao_values decane/def2-SVP d2 list vs scalar-ref | 27 | 0.07532 | 0.1457 | 0.518 | 0.515 .. 0.520 | first faster |
| scf/contract_point_potential benzene/def2-SVP 200pt vs dense @1t | 27 | 0.02807 | 0.02879 | 0.983 | 0.914 .. 1.056 | no difference |
| scf/contract_point_potential benzene/def2-SVP 200pt vs dense @8t | 27 | 0.01944 | 0.02264 | 0.835 | 0.767 .. 0.909 | first faster |
| scf/contract_point_potential benzene/def2-SVP 20000pt @1t | 27 | 3.16 | - | - | - | - |
| scf/contract_point_potential benzene/def2-SVP 20000pt @8t | 27 | 0.5732 | - | - | - | - |
| scf/b_tensor_packed benzene/def2-SVP+jkfit vs coulomb_3c_packed @1t | 27 | 0.07026 | 0.03235 | 2.104 | 1.917 .. 2.310 | first slower |
| scf/b_tensor_packed benzene/def2-SVP+jkfit vs coulomb_3c_packed @8t | 27 | 0.01289 | 0.006201 | 2.015 | 1.941 .. 2.091 | first slower |
| scf/coulomb_4c_gradient J+K water/cc-pVTZ vs dense @1t | 27 | 0.1667 | 0.279 | 0.598 | 0.565 .. 0.633 | first faster |
| scf/coulomb_4c_gradient J+K water/cc-pVTZ vs dense @8t | 27 | 0.02775 | 0.05443 | 0.526 | 0.506 .. 0.548 | first faster |
| scf/coulomb_4c_gradient J+K benzene/def2-SVP @1t | 27 | 2.227 | - | - | - | - |
| scf/coulomb_4c_gradient J+K benzene/def2-SVP @8t | 27 | 0.3755 | - | - | - | - |
| scf/build_jk nonsymmetric_k benzene/def2-SVP vs symmetric_k @1t | 27 | 0.5913 | 0.6022 | 1.015 | 0.973 .. 1.059 | no difference |
| scf/build_jk nonsymmetric_k benzene/def2-SVP vs symmetric_k @8t | 27 | 0.1037 | 0.1045 | 0.996 | 0.962 .. 1.030 | no difference |
| scf/stored_jk build water/cc-pVTZ @1t | 27 | 0.07041 | - | - | - | - |
| scf/stored_jk build water/cc-pVTZ @8t | 27 | 0.008368 | - | - | - | - |
| scf/stored_jk contract D water/cc-pVTZ vs build_jk @1t | 27 | 0.006668 | 0.05569 | 0.117 | 0.107 .. 0.127 | first faster |
| scf/stored_jk contract D water/cc-pVTZ vs build_jk @8t | 27 | 0.001664 | 0.008255 | 0.203 | 0.190 .. 0.217 | first faster |
| scf/stored_jk contract dD water/cc-pVTZ vs build_jk @1t | 27 | 0.005023 | 0.05467 | 0.102 | 0.093 .. 0.112 | first faster |
| scf/stored_jk contract dD water/cc-pVTZ vs build_jk @8t | 27 | 0.001767 | 0.008213 | 0.210 | 0.199 .. 0.222 | first faster |
| scf/stored_jk build benzene/def2-SVP @1t | 27 | 0.5078 | - | - | - | - |
| scf/stored_jk build benzene/def2-SVP @8t | 27 | 0.08814 | - | - | - | - |
| scf/stored_jk contract D benzene/def2-SVP vs build_jk @1t | 27 | 0.09405 | 0.5837 | 0.160 | 0.152 .. 0.167 | first faster |
| scf/stored_jk contract D benzene/def2-SVP vs build_jk @8t | 27 | 0.01495 | 0.1049 | 0.141 | 0.137 .. 0.145 | first faster |
| scf/stored_jk contract dD benzene/def2-SVP vs build_jk @1t | 27 | 0.08174 | 0.5199 | 0.156 | 0.151 .. 0.162 | first faster |
| scf/stored_jk contract dD benzene/def2-SVP vs build_jk @8t | 27 | 0.01353 | 0.09309 | 0.146 | 0.142 .. 0.150 | first faster |
| scf/invert_lower n=1000 vs forward-substitution @1t | 27 | 0.02093 | 0.03758 | 0.529 | 0.487 .. 0.576 | first faster |
| scf/invert_lower n=1000 vs forward-substitution @8t | 27 | 0.006301 | 0.03478 | 0.171 | 0.165 .. 0.178 | first faster |
| scf/invert_lower n=3000 vs forward-substitution @1t | 27 | 0.1962 | 1.131 | 0.171 | 0.164 .. 0.178 | first faster |
| scf/invert_lower n=3000 vs forward-substitution @8t | 27 | 0.05576 | 1.225 | 0.044 | 0.043 .. 0.046 | first faster |
| scf/pnucp benzene/def2-svp vs nuclear @1t | 27 | 0.00586 | 0.001318 | 4.527 | 4.418 .. 4.639 | first slower |
| scf/pnucp benzene/def2-svp vs nuclear @8t | 27 | 0.002302 | 0.0002465 | 9.123 | 8.645 .. 9.628 | first slower |
| scf/pnucp benzene/def2-tzvp vs nuclear @1t | 27 | 0.0257 | 0.005868 | 4.756 | 4.403 .. 5.138 | first slower |
| scf/pnucp benzene/def2-tzvp vs nuclear @8t | 27 | 0.01157 | 0.0008725 | 12.558 | 11.869 .. 13.286 | first slower |

## A/B of two builds, group ab (new / base, paired inside each round)

| case | n pairs | base, median (s) | new, median (s) | new / base | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| scf/b_tensor_packed benzene/def2-SVP+jkfit vs coulomb_3c_packed @1t | 52 | 0.08314 | 0.0615 | 0.743 | 0.737 .. 0.748 | new faster |
| scf/b_tensor_packed benzene/def2-SVP+jkfit vs coulomb_3c_packed @8t | 52 | 0.01207 | 0.008966 | 0.725 | 0.711 .. 0.740 | new faster |

## A/B of two builds, group ab2 (new / base, paired inside each round)

| case | n pairs | base, median (s) | new, median (s) | new / base | 95 % interval | verdict |
|---|---|---|---|---|---|---|
| scf/build_jk nonsymmetric_k benzene/def2-SVP vs symmetric_k @1t | 52 | 0.5277 | 0.4809 | 0.912 | 0.909 .. 0.915 | new faster |
| scf/build_jk nonsymmetric_k benzene/def2-SVP vs symmetric_k @8t | 52 | 0.1147 | 0.106 | 0.922 | 0.897 .. 0.947 | new faster |

## Driver log

```
2026-11-26 20:03:16 driver started; run window 2026-11-26 20:03 .. 2026-11-27 01:00; exe D:\Claude_Integration\build\t-bench\bench\bite_bench.exe; base 'D:\Claude_Integration\.claude\worktrees\bench-base\build\bench\bench\gtoint_bench.exe'
2026-11-26 20:03:36 total CPU load before the run (20 s average): 4.9 %
2026-11-26 20:03:36 largest CPU consumers so far: CoreDirector=101544s, sciebo=21639s, timeout=19232s, firefox=17141s, claude=16913s, firefox=15595s
2026-11-26 20:04:44 round 1 scf: exit 0, 1,0 min, load after 5,4 %
2026-11-26 20:04:52 round 1 ab: exit 0/0/0/0, 0,0 min, load after 7,5 %
2026-11-26 20:05:15 round 1 ab2: exit 0/0/0/0, 0,3 min, load after 5,3 %
2026-11-26 20:06:14 round 1 all: exit 0, 0,9 min, load after 8,2 %
2026-11-26 20:06:39 round 1 mt: exit 0, 0,3 min, load after 7,1 %
2026-11-26 20:08:20 round 1 contracted: exit 0, 1,6 min, load after 4,9 %
2026-11-26 20:09:04 round 1 deriv: exit 0, 0,6 min, load after 5 %
2026-11-26 20:10:09 round 2 scf: exit 0, 1,0 min, load after 5 %
2026-11-26 20:10:17 round 2 ab: exit 0/0/0/0, 0,0 min, load after 4,4 %
2026-11-26 20:10:39 round 2 ab2: exit 0/0/0/0, 0,3 min, load after 4,8 %
2026-11-26 20:11:38 round 2 all: exit 0, 0,9 min, load after 5,2 %
2026-11-26 20:12:03 round 2 mt: exit 0, 0,3 min, load after 6,5 %
2026-11-26 20:13:46 round 2 contracted: exit 0, 1,6 min, load after 4,8 %
2026-11-26 20:14:29 round 2 deriv: exit 0, 0,6 min, load after 4,6 %
2026-11-26 20:15:35 round 3 scf: exit 0, 1,0 min, load after 4,8 %
2026-11-26 20:15:43 round 3 ab: exit 0/0/0/0, 0,0 min, load after 4,9 %
2026-11-26 20:16:05 round 3 ab2: exit 0/0/0/0, 0,3 min, load after 4,7 %
2026-11-26 20:17:05 round 3 all: exit 0, 0,9 min, load after 5,6 %
2026-11-26 20:17:29 round 3 mt: exit 0, 0,3 min, load after 4,7 %
2026-11-26 20:19:14 round 3 contracted: exit 0, 1,6 min, load after 5,4 %
2026-11-26 20:19:57 round 3 deriv: exit 0, 0,6 min, load after 4,4 %
2026-11-26 20:21:02 round 4 scf: exit 0, 1,0 min, load after 4,4 %
2026-11-26 20:21:11 round 4 ab: exit 0/0/0/0, 0,0 min, load after 4,6 %
2026-11-26 20:21:33 round 4 ab2: exit 0/0/0/0, 0,3 min, load after 5,5 %
2026-11-26 20:22:32 round 4 all: exit 0, 0,9 min, load after 4 %
2026-11-26 20:22:55 round 4 mt: exit 0, 0,3 min, load after 5,2 %
2026-11-26 20:24:40 round 4 contracted: exit 0, 1,7 min, load after 4,7 %
2026-11-26 20:25:24 round 4 deriv: exit 0, 0,6 min, load after 5 %
2026-11-26 20:26:31 round 5 scf: exit 0, 1,0 min, load after 4,9 %
2026-11-26 20:26:39 round 5 ab: exit 0/0/0/0, 0,0 min, load after 4,7 %
2026-11-26 20:27:01 round 5 ab2: exit 0/0/0/0, 0,3 min, load after 5,4 %
2026-11-26 20:28:00 round 5 all: exit 0, 0,9 min, load after 4,3 %
2026-11-26 20:28:24 round 5 mt: exit 0, 0,3 min, load after 6,3 %
2026-11-26 20:30:10 round 5 contracted: exit 0, 1,7 min, load after 4,8 %
2026-11-26 20:30:53 round 5 deriv: exit 0, 0,6 min, load after 4,4 %
2026-11-26 20:32:00 round 6 scf: exit 0, 1,0 min, load after 5 %
2026-11-26 20:32:08 round 6 ab: exit 0/0/0/0, 0,0 min, load after 4,6 %
2026-11-26 20:32:30 round 6 ab2: exit 0/0/0/0, 0,3 min, load after 5,1 %
2026-11-26 20:33:30 round 6 all: exit 0, 0,9 min, load after 4,6 %
2026-11-26 20:33:54 round 6 mt: exit 0, 0,3 min, load after 4,6 %
2026-11-26 20:35:36 round 6 contracted: exit 0, 1,6 min, load after 5,6 %
2026-11-26 20:36:19 round 6 deriv: exit 0, 0,6 min, load after 4,8 %
2026-11-26 20:37:26 round 7 scf: exit 0, 1,0 min, load after 5,1 %
2026-11-26 20:37:35 round 7 ab: exit 0/0/0/0, 0,0 min, load after 4,4 %
2026-11-26 20:37:56 round 7 ab2: exit 0/0/0/0, 0,3 min, load after 4,4 %
2026-11-26 20:38:55 round 7 all: exit 0, 0,9 min, load after 4,5 %
2026-11-26 20:39:19 round 7 mt: exit 0, 0,3 min, load after 4,7 %
2026-11-26 20:40:58 round 7 contracted: exit 0, 1,5 min, load after 4,9 %
2026-11-26 20:41:41 round 7 deriv: exit 0, 0,6 min, load after 4,6 %
2026-11-26 20:42:48 round 8 scf: exit 0, 1,0 min, load after 4,8 %
2026-11-26 20:42:56 round 8 ab: exit 0/0/0/0, 0,0 min, load after 4,4 %
2026-11-26 20:43:18 round 8 ab2: exit 0/0/0/0, 0,3 min, load after 4,8 %
2026-11-26 20:44:18 round 8 all: exit 0, 0,9 min, load after 4,9 %
2026-11-26 20:44:42 round 8 mt: exit 0, 0,3 min, load after 4,7 %
2026-11-26 20:46:21 round 8 contracted: exit 0, 1,6 min, load after 4,5 %
2026-11-26 20:47:05 round 8 deriv: exit 0, 0,6 min, load after 5,6 %
2026-11-26 20:48:13 round 9 scf: exit 0, 1,0 min, load after 4,4 %
2026-11-26 20:48:21 round 9 ab: exit 0/0/0/0, 0,0 min, load after 5,1 %
2026-11-26 20:48:43 round 9 ab2: exit 0/0/0/0, 0,3 min, load after 4,8 %
2026-11-26 20:49:43 round 9 all: exit 0, 0,9 min, load after 4,3 %
2026-11-26 20:50:06 round 9 mt: exit 0, 0,3 min, load after 4,5 %
2026-11-26 20:51:45 round 9 contracted: exit 0, 1,5 min, load after 4,8 %
2026-11-26 20:52:29 round 9 deriv: exit 0, 0,6 min, load after 4,9 %
2026-11-26 20:53:37 round 10 scf: exit 0, 1,0 min, load after 4,9 %
2026-11-26 20:53:45 round 10 ab: exit 0/0/0/0, 0,0 min, load after 4,1 %
2026-11-26 20:54:07 round 10 ab2: exit 0/0/0/0, 0,3 min, load after 4,5 %
2026-11-26 20:55:06 round 10 all: exit 0, 0,9 min, load after 4,7 %
2026-11-26 20:55:30 round 10 mt: exit 0, 0,3 min, load after 4,8 %
2026-11-26 20:57:09 round 10 contracted: exit 0, 1,5 min, load after 4,7 %
2026-11-26 20:57:53 round 10 deriv: exit 0, 0,6 min, load after 4,2 %
2026-11-26 20:58:57 round 11 scf: exit 0, 1,0 min, load after 4,5 %
2026-11-26 20:59:05 round 11 ab: exit 0/0/0/0, 0,0 min, load after 4,5 %
2026-11-26 20:59:28 round 11 ab2: exit 0/0/0/0, 0,3 min, load after 4,6 %
2026-11-26 21:00:27 round 11 all: exit 0, 0,9 min, load after 4,7 %
2026-11-26 21:00:51 round 11 mt: exit 0, 0,3 min, load after 4,2 %
2026-11-26 21:02:31 round 11 contracted: exit 0, 1,6 min, load after 4,1 %
2026-11-26 21:03:15 round 11 deriv: exit 0, 0,6 min, load after 4,7 %
2026-11-26 21:04:20 round 12 scf: exit 0, 1,0 min, load after 5,7 %
2026-11-26 21:04:29 round 12 ab: exit 0/0/0/0, 0,0 min, load after 6,2 %
2026-11-26 21:04:51 round 12 ab2: exit 0/0/0/0, 0,3 min, load after 5,5 %
2026-11-26 21:05:50 round 12 all: exit 0, 0,9 min, load after 4,8 %
2026-11-26 21:06:14 round 12 mt: exit 0, 0,3 min, load after 5,4 %
2026-11-26 21:07:56 round 12 contracted: exit 0, 1,6 min, load after 4,9 %
2026-11-26 21:08:40 round 12 deriv: exit 0, 0,6 min, load after 6,1 %
2026-11-26 21:09:45 round 13 scf: exit 0, 1,0 min, load after 5 %
2026-11-26 21:09:54 round 13 ab: exit 0/0/0/0, 0,0 min, load after 4,9 %
2026-11-26 21:10:16 round 13 ab2: exit 0/0/0/0, 0,3 min, load after 5,2 %
2026-11-26 21:11:15 round 13 all: exit 0, 0,9 min, load after 4,8 %
2026-11-26 21:11:39 round 13 mt: exit 0, 0,3 min, load after 5,4 %
2026-11-26 21:13:21 round 13 contracted: exit 0, 1,6 min, load after 5 %
2026-11-26 21:14:05 round 13 deriv: exit 0, 0,6 min, load after 4,9 %
2026-11-26 21:15:10 round 14 scf: exit 0, 1,0 min, load after 4,5 %
2026-11-26 21:15:19 round 14 ab: exit 0/0/0/0, 0,0 min, load after 4,9 %
2026-11-26 21:15:41 round 14 ab2: exit 0/0/0/0, 0,3 min, load after 4,3 %
2026-11-26 21:16:40 round 14 all: exit 0, 0,9 min, load after 4,9 %
2026-11-26 21:17:04 round 14 mt: exit 0, 0,3 min, load after 4 %
2026-11-26 21:18:49 round 14 contracted: exit 0, 1,7 min, load after 6,5 %
2026-11-26 21:19:33 round 14 deriv: exit 0, 0,6 min, load after 4,6 %
2026-11-26 21:20:40 round 15 scf: exit 0, 1,0 min, load after 4,7 %
2026-11-26 21:20:48 round 15 ab: exit 0/0/0/0, 0,0 min, load after 4,2 %
2026-11-26 21:21:10 round 15 ab2: exit 0/0/0/0, 0,3 min, load after 4,2 %
2026-11-26 21:22:10 round 15 all: exit 0, 0,9 min, load after 4,8 %
2026-11-26 21:22:33 round 15 mt: exit 0, 0,3 min, load after 5 %
2026-11-26 21:24:17 round 15 contracted: exit 0, 1,6 min, load after 4,1 %
2026-11-26 21:25:01 round 15 deriv: exit 0, 0,6 min, load after 5,2 %
2026-11-26 21:26:09 round 16 scf: exit 0, 1,0 min, load after 4,5 %
2026-11-26 21:26:17 round 16 ab: exit 0/0/0/0, 0,0 min, load after 5,4 %
2026-11-26 21:26:40 round 16 ab2: exit 0/0/0/0, 0,3 min, load after 4,2 %
2026-11-26 21:27:39 round 16 all: exit 0, 0,9 min, load after 4,7 %
2026-11-26 21:28:03 round 16 mt: exit 0, 0,3 min, load after 4,7 %
2026-11-26 21:29:44 round 16 contracted: exit 0, 1,6 min, load after 4,8 %
2026-11-26 21:30:28 round 16 deriv: exit 0, 0,6 min, load after 4,7 %
2026-11-26 21:31:36 round 17 scf: exit 0, 1,0 min, load after 4,6 %
2026-11-26 21:31:45 round 17 ab: exit 0/0/0/0, 0,0 min, load after 4,4 %
2026-11-26 21:32:07 round 17 ab2: exit 0/0/0/0, 0,3 min, load after 4,9 %
2026-11-26 21:33:06 round 17 all: exit 0, 0,9 min, load after 4,2 %
2026-11-26 21:33:30 round 17 mt: exit 0, 0,3 min, load after 5,1 %
2026-11-26 21:35:10 round 17 contracted: exit 0, 1,6 min, load after 4,8 %
2026-11-26 21:35:53 round 17 deriv: exit 0, 0,6 min, load after 5,2 %
2026-11-26 21:37:00 round 18 scf: exit 0, 1,0 min, load after 4,3 %
2026-11-26 21:37:08 round 18 ab: exit 0/0/0/0, 0,0 min, load after 4,5 %
2026-11-26 21:37:30 round 18 ab2: exit 0/0/0/0, 0,3 min, load after 4,5 %
2026-11-26 21:38:29 round 18 all: exit 0, 0,9 min, load after 6,7 %
2026-11-26 21:38:53 round 18 mt: exit 0, 0,3 min, load after 4,6 %
2026-11-26 21:40:33 round 18 contracted: exit 0, 1,6 min, load after 5,1 %
2026-11-26 21:41:17 round 18 deriv: exit 0, 0,6 min, load after 4,6 %
2026-11-26 21:42:26 round 19 scf: exit 0, 1,0 min, load after 4,4 %
2026-11-26 21:42:34 round 19 ab: exit 0/0/0/0, 0,0 min, load after 5,1 %
2026-11-26 21:42:56 round 19 ab2: exit 0/0/0/0, 0,3 min, load after 5 %
2026-11-26 21:43:55 round 19 all: exit 0, 0,9 min, load after 5 %
2026-11-26 21:44:19 round 19 mt: exit 0, 0,3 min, load after 6 %
2026-11-26 21:46:01 round 19 contracted: exit 0, 1,6 min, load after 4,7 %
2026-11-26 21:46:44 round 19 deriv: exit 0, 0,6 min, load after 4,1 %
2026-11-26 21:47:54 round 20 scf: exit 0, 1,1 min, load after 5 %
2026-11-26 21:48:02 round 20 ab: exit 0/0/0/0, 0,0 min, load after 4,3 %
2026-11-26 21:48:24 round 20 ab2: exit 0/0/0/0, 0,3 min, load after 4,5 %
2026-11-26 21:49:23 round 20 all: exit 0, 0,9 min, load after 4,2 %
2026-11-26 21:49:47 round 20 mt: exit 0, 0,3 min, load after 4,9 %
2026-11-26 21:51:27 round 20 contracted: exit 0, 1,6 min, load after 5,3 %
2026-11-26 21:52:11 round 20 deriv: exit 0, 0,6 min, load after 4,6 %
2026-11-26 21:53:19 round 21 scf: exit 0, 1,0 min, load after 7,2 %
2026-11-26 21:53:27 round 21 ab: exit 0/0/0/0, 0,0 min, load after 4,7 %
2026-11-26 21:53:49 round 21 ab2: exit 0/0/0/0, 0,3 min, load after 4,7 %
2026-11-26 21:54:48 round 21 all: exit 0, 0,9 min, load after 4,8 %
2026-11-26 21:55:13 round 21 mt: exit 0, 0,3 min, load after 5 %
2026-11-26 21:56:55 round 21 contracted: exit 0, 1,6 min, load after 4,4 %
2026-11-26 21:57:38 round 21 deriv: exit 0, 0,6 min, load after 4,3 %
2026-11-26 21:58:44 round 22 scf: exit 0, 1,0 min, load after 4,6 %
2026-11-26 21:58:52 round 22 ab: exit 0/0/0/0, 0,0 min, load after 4,1 %
2026-11-26 21:59:15 round 22 ab2: exit 0/0/0/0, 0,3 min, load after 4,4 %
2026-11-26 22:00:14 round 22 all: exit 0, 0,9 min, load after 4,7 %
2026-11-26 22:00:38 round 22 mt: exit 0, 0,3 min, load after 4,3 %
2026-11-26 22:02:21 round 22 contracted: exit 0, 1,6 min, load after 4,5 %
2026-11-26 22:03:05 round 22 deriv: exit 0, 0,6 min, load after 4,5 %
2026-11-26 22:04:11 round 23 scf: exit 0, 1,0 min, load after 4,8 %
2026-11-26 22:04:19 round 23 ab: exit 0/0/0/0, 0,0 min, load after 5,6 %
2026-11-26 22:04:41 round 23 ab2: exit 0/0/0/0, 0,3 min, load after 4,6 %
2026-11-26 22:05:41 round 23 all: exit 0, 0,9 min, load after 4,3 %
2026-11-26 22:06:05 round 23 mt: exit 0, 0,3 min, load after 4,6 %
2026-11-26 22:07:48 round 23 contracted: exit 0, 1,6 min, load after 4,5 %
2026-11-26 22:08:32 round 23 deriv: exit 0, 0,6 min, load after 5,1 %
2026-11-26 22:09:39 round 24 scf: exit 0, 1,0 min, load after 5,3 %
2026-11-26 22:09:48 round 24 ab: exit 0/0/0/0, 0,0 min, load after 4,9 %
2026-11-26 22:10:10 round 24 ab2: exit 0/0/0/0, 0,3 min, load after 4,6 %
2026-11-26 22:11:09 round 24 all: exit 0, 0,9 min, load after 4,7 %
2026-11-26 22:11:33 round 24 mt: exit 0, 0,3 min, load after 4,7 %
2026-11-26 22:13:18 round 24 contracted: exit 0, 1,6 min, load after 4,7 %
2026-11-26 22:14:01 round 24 deriv: exit 0, 0,6 min, load after 4,7 %
2026-11-26 22:15:08 round 25 scf: exit 0, 1,0 min, load after 5 %
2026-11-26 22:15:16 round 25 ab: exit 0/0/0/0, 0,0 min, load after 4,5 %
2026-11-26 22:15:38 round 25 ab2: exit 0/0/0/0, 0,3 min, load after 4,4 %
2026-11-26 22:16:37 round 25 all: exit 0, 0,9 min, load after 4,4 %
2026-11-26 22:17:02 round 25 mt: exit 0, 0,3 min, load after 5,9 %
2026-11-26 22:18:47 round 25 contracted: exit 0, 1,6 min, load after 6 %
2026-11-26 22:19:31 round 25 deriv: exit 0, 0,6 min, load after 4,7 %
2026-11-26 22:20:37 round 26 scf: exit 0, 1,0 min, load after 4,3 %
2026-11-26 22:20:46 round 26 ab: exit 0/0/0/0, 0,0 min, load after 4,1 %
2026-11-26 22:21:08 round 26 ab2: exit 0/0/0/0, 0,3 min, load after 4,9 %
2026-11-26 22:22:07 round 26 all: exit 0, 0,9 min, load after 4,9 %
2026-11-26 22:22:31 round 26 mt: exit 0, 0,3 min, load after 4,8 %
2026-11-26 22:24:18 round 26 contracted: exit 0, 1,7 min, load after 5,7 %
2026-11-26 22:25:01 round 26 deriv: exit 0, 0,6 min, load after 6,5 %
2026-11-26 22:26:04 driver stopped by the coordinator on request (variance check); the job in flight was allowed to finish
2026-11-26 22:26:52 BITE run ended early after 26 complete rounds (spread already small); lock file marked RELEASED (could not be deleted from the coordinator's tool), machine handed to DUSK
```
