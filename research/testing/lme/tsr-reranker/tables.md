# Tables

Every cell is r@1 / r@10 / r@25 over the full 500-case pool. The
shortlist ceiling is the fraction of cases with a positive in the
top-K shortlist, so r@K can never exceed it.

## 1. LOTO main grid

| run | K | ceiling | stage1 | raw_pair | cross_pair | cross_raw_pair | cross_raw_hard | cross_raw_shuf | cross_raw_certshuf | label_free |
|---|---|---|---|---|---|---|---|---|---|
| rr_base_em_cert | 10 | 0.176 | 0.044 / 0.176 / 0.264 | 0.036 / 0.176 / 0.176 | 0.022 / 0.176 / 0.176 | 0.030 / 0.176 / 0.176 | 0.046 / 0.176 / 0.176 | 0.072 / 0.176 / 0.176 | 0.014 / 0.176 / 0.176 | 0.064 / 0.176 / 0.176 |
| rr_base_em_cert | 25 | 0.264 | 0.044 / 0.176 / 0.264 | 0.042 / 0.158 / 0.264 | 0.048 / 0.168 / 0.264 | 0.042 / 0.166 / 0.264 | 0.034 / 0.134 / 0.264 | 0.022 / 0.108 / 0.264 | 0.030 / 0.154 / 0.264 | 0.060 / 0.172 / 0.264 |
| rr_base_em_cert | 50 | 0.324 | 0.044 / 0.176 / 0.264 | 0.044 / 0.158 / 0.232 | 0.038 / 0.158 / 0.250 | 0.056 / 0.156 / 0.260 | 0.044 / 0.122 / 0.188 | 0.038 / 0.106 / 0.170 | 0.030 / 0.150 / 0.226 | 0.060 / 0.138 / 0.232 |
| rr_base_em_cert_k5 | 5 | 0.122 | 0.044 / 0.176 / 0.264 | 0.060 / 0.122 / 0.122 | 0.076 / 0.122 / 0.122 | 0.078 / 0.122 / 0.122 | 0.078 / 0.122 / 0.122 | 0.078 / 0.122 / 0.122 | 0.050 / 0.122 / 0.122 | 0.056 / 0.122 / 0.122 |
| rr_base_em_prior | 10 | 0.070 | 0.032 / 0.070 / 0.100 | 0.026 / 0.070 / 0.070 | 0.028 / 0.070 / 0.070 | 0.028 / 0.070 / 0.070 | 0.026 / 0.070 / 0.070 | 0.030 / 0.070 / 0.070 | 0.028 / 0.070 / 0.070 | 0.042 / 0.070 / 0.070 |
| rr_base_em_prior | 25 | 0.100 | 0.032 / 0.070 / 0.100 | 0.032 / 0.056 / 0.100 | 0.020 / 0.058 / 0.100 | 0.034 / 0.060 / 0.100 | 0.028 / 0.058 / 0.100 | 0.036 / 0.070 / 0.100 | 0.024 / 0.050 / 0.100 | 0.040 / 0.086 / 0.100 |
| rr_base_em_prior_k5 | 5 | 0.058 | 0.032 / 0.070 / 0.100 | 0.024 / 0.058 / 0.058 | 0.030 / 0.058 / 0.058 | 0.026 / 0.058 / 0.058 | 0.026 / 0.058 / 0.058 | 0.030 / 0.058 / 0.058 | 0.028 / 0.058 / 0.058 | 0.036 / 0.058 / 0.058 |
| rr_base_judge_cert | 10 | 0.238 | 0.036 / 0.238 / 0.334 | 0.104 / 0.238 / 0.238 | 0.118 / 0.238 / 0.238 | 0.124 / 0.238 / 0.238 | 0.102 / 0.238 / 0.238 | 0.100 / 0.238 / 0.238 | 0.094 / 0.238 / 0.238 | 0.048 / 0.238 / 0.238 |
| rr_base_judge_cert | 25 | 0.334 | 0.036 / 0.238 / 0.334 | 0.128 / 0.244 / 0.334 | 0.130 / 0.252 / 0.334 | 0.130 / 0.252 / 0.334 | 0.066 / 0.208 / 0.334 | 0.128 / 0.260 / 0.334 | 0.114 / 0.246 / 0.334 | 0.056 / 0.232 / 0.334 |
| rr_base_judge_cert_k5 | 5 | 0.168 | 0.036 / 0.238 / 0.334 | 0.096 / 0.168 / 0.168 | 0.080 / 0.168 / 0.168 | 0.090 / 0.168 / 0.168 | 0.090 / 0.168 / 0.168 | 0.084 / 0.168 / 0.168 | 0.102 / 0.168 / 0.168 | 0.040 / 0.168 / 0.168 |
| rr_base_judge_prior | 10 | 0.320 | 0.202 / 0.320 / 0.368 | 0.234 / 0.320 / 0.320 | 0.204 / 0.320 / 0.320 | 0.212 / 0.320 / 0.320 | 0.210 / 0.320 / 0.320 | 0.180 / 0.320 / 0.320 | 0.216 / 0.320 / 0.320 | 0.184 / 0.320 / 0.320 |
| rr_base_judge_prior | 25 | 0.368 | 0.202 / 0.320 / 0.368 | 0.200 / 0.308 / 0.368 | 0.188 / 0.298 / 0.368 | 0.188 / 0.288 / 0.368 | 0.130 / 0.288 / 0.368 | 0.194 / 0.326 / 0.368 | 0.196 / 0.300 / 0.368 | 0.138 / 0.312 / 0.368 |
| rr_cap_em_cert | 10 | 0.206 | 0.074 / 0.206 / 0.296 | 0.060 / 0.206 / 0.206 | 0.040 / 0.206 / 0.206 | 0.040 / 0.206 / 0.206 | 0.044 / 0.206 / 0.206 | 0.046 / 0.206 / 0.206 | 0.036 / 0.206 / 0.206 | 0.062 / 0.206 / 0.206 |
| rr_cap_em_cert | 25 | 0.296 | 0.074 / 0.206 / 0.296 | 0.046 / 0.146 / 0.296 | 0.046 / 0.164 / 0.296 | 0.038 / 0.158 / 0.296 | 0.046 / 0.144 / 0.296 | 0.056 / 0.170 / 0.296 | 0.036 / 0.140 / 0.296 | 0.066 / 0.200 / 0.296 |

## 2. Heldout split (case-level md5 parity, both directions)

| run | K | variant | r@1 / r@10 / r@25 |
|---|---|---|---|
| rr_base_em_cert | 25 | raw_pair | 0.078 / 0.230 / 0.264 |
| rr_base_em_cert | 25 | cross_pair | 0.098 / 0.224 / 0.264 |
| rr_base_em_cert | 25 | cross_raw_pair | 0.108 / 0.226 / 0.264 |
| rr_base_em_cert | 25 | cross_raw_shuf | 0.034 / 0.132 / 0.264 |
| rr_base_em_cert_k5 | 5 | raw_pair | 0.074 / 0.122 / 0.122 |
| rr_base_em_cert_k5 | 5 | cross_pair | 0.062 / 0.122 / 0.122 |
| rr_base_em_cert_k5 | 5 | cross_raw_pair | 0.068 / 0.122 / 0.122 |
| rr_base_em_cert_k5 | 5 | cross_raw_shuf | 0.022 / 0.122 / 0.122 |
| rr_base_em_prior | 25 | raw_pair | 0.054 / 0.082 / 0.100 |
| rr_base_em_prior | 25 | cross_pair | 0.046 / 0.078 / 0.100 |
| rr_base_em_prior | 25 | cross_raw_pair | 0.048 / 0.070 / 0.100 |
| rr_base_em_prior | 25 | cross_raw_shuf | 0.026 / 0.068 / 0.100 |
| rr_base_em_prior_k5 | 5 | raw_pair | 0.046 / 0.058 / 0.058 |
| rr_base_em_prior_k5 | 5 | cross_pair | 0.050 / 0.058 / 0.058 |
| rr_base_em_prior_k5 | 5 | cross_raw_pair | 0.050 / 0.058 / 0.058 |
| rr_base_em_prior_k5 | 5 | cross_raw_shuf | 0.018 / 0.058 / 0.058 |
| rr_base_judge_cert | 25 | raw_pair | 0.134 / 0.262 / 0.334 |
| rr_base_judge_cert | 25 | cross_pair | 0.150 / 0.280 / 0.334 |
| rr_base_judge_cert | 25 | cross_raw_pair | 0.148 / 0.278 / 0.334 |
| rr_base_judge_cert | 25 | cross_raw_shuf | 0.120 / 0.258 / 0.334 |
| rr_base_judge_cert_k5 | 5 | raw_pair | 0.106 / 0.168 / 0.168 |
| rr_base_judge_cert_k5 | 5 | cross_pair | 0.094 / 0.168 / 0.168 |
| rr_base_judge_cert_k5 | 5 | cross_raw_pair | 0.102 / 0.168 / 0.168 |
| rr_base_judge_cert_k5 | 5 | cross_raw_shuf | 0.098 / 0.168 / 0.168 |
| rr_base_judge_prior | 25 | raw_pair | 0.216 / 0.338 / 0.368 |
| rr_base_judge_prior | 25 | cross_pair | 0.220 / 0.338 / 0.368 |
| rr_base_judge_prior | 25 | cross_raw_pair | 0.214 / 0.326 / 0.368 |
| rr_base_judge_prior | 25 | cross_raw_shuf | 0.184 / 0.294 / 0.368 |
| rr_cap_em_cert | 25 | raw_pair | 0.096 / 0.234 / 0.296 |
| rr_cap_em_cert | 25 | cross_pair | 0.092 / 0.238 / 0.296 |
| rr_cap_em_cert | 25 | cross_raw_pair | 0.094 / 0.232 / 0.296 |
| rr_cap_em_cert | 25 | cross_raw_shuf | 0.056 / 0.130 / 0.296 |

## 3. Top-1 calibration by score decile (K = heldout K)

| run | variant | decile | n | precision | base rate |
|---|---|---|---|---|---|
| rr_base_em_cert | raw_pair | 1 | 50 | 0.020 | 0.620 |
| rr_base_em_cert | raw_pair | 2 | 50 | 0.020 | 0.280 |
| rr_base_em_cert | raw_pair | 3 | 50 | 0.020 | 0.440 |
| rr_base_em_cert | raw_pair | 4 | 50 | 0.000 | 0.460 |
| rr_base_em_cert | raw_pair | 5 | 50 | 0.020 | 0.480 |
| rr_base_em_cert | raw_pair | 6 | 50 | 0.040 | 0.400 |
| rr_base_em_cert | raw_pair | 7 | 50 | 0.120 | 0.580 |
| rr_base_em_cert | raw_pair | 8 | 50 | 0.120 | 0.540 |
| rr_base_em_cert | raw_pair | 9 | 50 | 0.040 | 0.660 |
| rr_base_em_cert | raw_pair | 10 | 50 | 0.020 | 0.680 |
| rr_base_em_cert | cross_pair | 1 | 50 | 0.080 | 0.560 |
| rr_base_em_cert | cross_pair | 2 | 50 | 0.040 | 0.540 |
| rr_base_em_cert | cross_pair | 3 | 50 | 0.020 | 0.480 |
| rr_base_em_cert | cross_pair | 4 | 50 | 0.080 | 0.580 |
| rr_base_em_cert | cross_pair | 5 | 50 | 0.020 | 0.420 |
| rr_base_em_cert | cross_pair | 6 | 50 | 0.100 | 0.500 |
| rr_base_em_cert | cross_pair | 7 | 50 | 0.060 | 0.420 |
| rr_base_em_cert | cross_pair | 8 | 50 | 0.040 | 0.600 |
| rr_base_em_cert | cross_pair | 9 | 50 | 0.000 | 0.520 |
| rr_base_em_cert | cross_pair | 10 | 50 | 0.040 | 0.520 |
| rr_base_em_cert | cross_raw_pair | 1 | 50 | 0.000 | 0.520 |
| rr_base_em_cert | cross_raw_pair | 2 | 50 | 0.040 | 0.460 |
| rr_base_em_cert | cross_raw_pair | 3 | 50 | 0.120 | 0.760 |
| rr_base_em_cert | cross_raw_pair | 4 | 50 | 0.060 | 0.640 |
| rr_base_em_cert | cross_raw_pair | 5 | 50 | 0.040 | 0.500 |
| rr_base_em_cert | cross_raw_pair | 6 | 50 | 0.020 | 0.380 |
| rr_base_em_cert | cross_raw_pair | 7 | 50 | 0.020 | 0.340 |
| rr_base_em_cert | cross_raw_pair | 8 | 50 | 0.000 | 0.440 |
| rr_base_em_cert | cross_raw_pair | 9 | 50 | 0.080 | 0.460 |
| rr_base_em_cert | cross_raw_pair | 10 | 50 | 0.040 | 0.640 |
| rr_base_em_cert | cross_raw_hard | 1 | 50 | 0.060 | 0.500 |
| rr_base_em_cert | cross_raw_hard | 2 | 50 | 0.040 | 0.560 |
| rr_base_em_cert | cross_raw_hard | 3 | 50 | 0.040 | 0.520 |
| rr_base_em_cert | cross_raw_hard | 4 | 50 | 0.060 | 0.620 |
| rr_base_em_cert | cross_raw_hard | 5 | 50 | 0.000 | 0.400 |
| rr_base_em_cert | cross_raw_hard | 6 | 50 | 0.040 | 0.560 |
| rr_base_em_cert | cross_raw_hard | 7 | 50 | 0.060 | 0.420 |
| rr_base_em_cert | cross_raw_hard | 8 | 50 | 0.020 | 0.460 |
| rr_base_em_cert | cross_raw_hard | 9 | 50 | 0.000 | 0.640 |
| rr_base_em_cert | cross_raw_hard | 10 | 50 | 0.020 | 0.460 |
| rr_base_em_cert | cross_raw_shuf | 1 | 50 | 0.020 | 0.660 |
| rr_base_em_cert | cross_raw_shuf | 2 | 50 | 0.020 | 0.620 |
| rr_base_em_cert | cross_raw_shuf | 3 | 50 | 0.020 | 0.560 |
| rr_base_em_cert | cross_raw_shuf | 4 | 50 | 0.000 | 0.380 |
| rr_base_em_cert | cross_raw_shuf | 5 | 50 | 0.040 | 0.460 |
| rr_base_em_cert | cross_raw_shuf | 6 | 50 | 0.020 | 0.480 |
| rr_base_em_cert | cross_raw_shuf | 7 | 50 | 0.020 | 0.420 |
| rr_base_em_cert | cross_raw_shuf | 8 | 50 | 0.040 | 0.540 |
| rr_base_em_cert | cross_raw_shuf | 9 | 50 | 0.040 | 0.540 |
| rr_base_em_cert | cross_raw_shuf | 10 | 50 | 0.000 | 0.480 |
| rr_base_em_cert | cross_raw_certshuf | 1 | 50 | 0.000 | 0.680 |
| rr_base_em_cert | cross_raw_certshuf | 2 | 50 | 0.040 | 0.420 |
| rr_base_em_cert | cross_raw_certshuf | 3 | 50 | 0.040 | 0.460 |
| rr_base_em_cert | cross_raw_certshuf | 4 | 50 | 0.020 | 0.540 |
| rr_base_em_cert | cross_raw_certshuf | 5 | 50 | 0.060 | 0.480 |
| rr_base_em_cert | cross_raw_certshuf | 6 | 50 | 0.060 | 0.540 |
| rr_base_em_cert | cross_raw_certshuf | 7 | 50 | 0.020 | 0.520 |
| rr_base_em_cert | cross_raw_certshuf | 8 | 50 | 0.020 | 0.440 |
| rr_base_em_cert | cross_raw_certshuf | 9 | 50 | 0.040 | 0.560 |
| rr_base_em_cert | cross_raw_certshuf | 10 | 50 | 0.000 | 0.500 |
| rr_base_em_cert_k5 | raw_pair | 1 | 45 | 0.000 | 0.467 |
| rr_base_em_cert_k5 | raw_pair | 2 | 53 | 0.000 | 0.623 |
| rr_base_em_cert_k5 | raw_pair | 3 | 52 | 0.000 | 0.500 |
| rr_base_em_cert_k5 | raw_pair | 4 | 50 | 0.020 | 0.280 |
| rr_base_em_cert_k5 | raw_pair | 5 | 50 | 0.180 | 0.480 |
| rr_base_em_cert_k5 | raw_pair | 6 | 50 | 0.060 | 0.560 |
| rr_base_em_cert_k5 | raw_pair | 7 | 50 | 0.120 | 0.640 |
| rr_base_em_cert_k5 | raw_pair | 8 | 50 | 0.020 | 0.540 |
| rr_base_em_cert_k5 | raw_pair | 9 | 50 | 0.000 | 0.440 |
| rr_base_em_cert_k5 | raw_pair | 10 | 50 | 0.200 | 0.600 |
| rr_base_em_cert_k5 | cross_pair | 1 | 50 | 0.080 | 0.400 |
| rr_base_em_cert_k5 | cross_pair | 2 | 50 | 0.100 | 0.500 |
| rr_base_em_cert_k5 | cross_pair | 3 | 50 | 0.020 | 0.620 |
| rr_base_em_cert_k5 | cross_pair | 4 | 50 | 0.080 | 0.620 |
| rr_base_em_cert_k5 | cross_pair | 5 | 50 | 0.020 | 0.480 |
| rr_base_em_cert_k5 | cross_pair | 6 | 50 | 0.040 | 0.500 |
| rr_base_em_cert_k5 | cross_pair | 7 | 50 | 0.120 | 0.520 |
| rr_base_em_cert_k5 | cross_pair | 8 | 50 | 0.060 | 0.560 |
| rr_base_em_cert_k5 | cross_pair | 9 | 46 | 0.174 | 0.478 |
| rr_base_em_cert_k5 | cross_pair | 10 | 54 | 0.074 | 0.463 |
| rr_base_em_cert_k5 | cross_raw_pair | 1 | 49 | 0.020 | 0.429 |
| rr_base_em_cert_k5 | cross_raw_pair | 2 | 51 | 0.039 | 0.627 |
| rr_base_em_cert_k5 | cross_raw_pair | 3 | 50 | 0.020 | 0.520 |
| rr_base_em_cert_k5 | cross_raw_pair | 4 | 50 | 0.040 | 0.460 |
| rr_base_em_cert_k5 | cross_raw_pair | 5 | 50 | 0.040 | 0.560 |
| rr_base_em_cert_k5 | cross_raw_pair | 6 | 50 | 0.060 | 0.540 |
| rr_base_em_cert_k5 | cross_raw_pair | 7 | 50 | 0.040 | 0.440 |
| rr_base_em_cert_k5 | cross_raw_pair | 8 | 50 | 0.100 | 0.400 |
| rr_base_em_cert_k5 | cross_raw_pair | 9 | 50 | 0.260 | 0.580 |
| rr_base_em_cert_k5 | cross_raw_pair | 10 | 50 | 0.160 | 0.580 |
| rr_base_em_cert_k5 | cross_raw_hard | 1 | 49 | 0.020 | 0.429 |
| rr_base_em_cert_k5 | cross_raw_hard | 2 | 51 | 0.039 | 0.627 |
| rr_base_em_cert_k5 | cross_raw_hard | 3 | 50 | 0.020 | 0.520 |
| rr_base_em_cert_k5 | cross_raw_hard | 4 | 50 | 0.040 | 0.460 |
| rr_base_em_cert_k5 | cross_raw_hard | 5 | 50 | 0.040 | 0.560 |
| rr_base_em_cert_k5 | cross_raw_hard | 6 | 50 | 0.060 | 0.540 |
| rr_base_em_cert_k5 | cross_raw_hard | 7 | 50 | 0.040 | 0.440 |
| rr_base_em_cert_k5 | cross_raw_hard | 8 | 50 | 0.100 | 0.400 |
| rr_base_em_cert_k5 | cross_raw_hard | 9 | 50 | 0.260 | 0.580 |
| rr_base_em_cert_k5 | cross_raw_hard | 10 | 50 | 0.160 | 0.580 |
| rr_base_em_cert_k5 | cross_raw_shuf | 1 | 50 | 0.060 | 0.600 |
| rr_base_em_cert_k5 | cross_raw_shuf | 2 | 49 | 0.000 | 0.531 |
| rr_base_em_cert_k5 | cross_raw_shuf | 3 | 50 | 0.000 | 0.460 |
| rr_base_em_cert_k5 | cross_raw_shuf | 4 | 50 | 0.020 | 0.480 |
| rr_base_em_cert_k5 | cross_raw_shuf | 5 | 50 | 0.000 | 0.540 |
| rr_base_em_cert_k5 | cross_raw_shuf | 6 | 51 | 0.039 | 0.471 |
| rr_base_em_cert_k5 | cross_raw_shuf | 7 | 50 | 0.020 | 0.480 |
| rr_base_em_cert_k5 | cross_raw_shuf | 8 | 50 | 0.100 | 0.440 |
| rr_base_em_cert_k5 | cross_raw_shuf | 9 | 50 | 0.280 | 0.620 |
| rr_base_em_cert_k5 | cross_raw_shuf | 10 | 50 | 0.260 | 0.520 |
| rr_base_em_cert_k5 | cross_raw_certshuf | 1 | 50 | 0.020 | 0.460 |
| rr_base_em_cert_k5 | cross_raw_certshuf | 2 | 50 | 0.020 | 0.600 |
| rr_base_em_cert_k5 | cross_raw_certshuf | 3 | 50 | 0.020 | 0.520 |
| rr_base_em_cert_k5 | cross_raw_certshuf | 4 | 50 | 0.040 | 0.400 |
| rr_base_em_cert_k5 | cross_raw_certshuf | 5 | 50 | 0.100 | 0.560 |
| rr_base_em_cert_k5 | cross_raw_certshuf | 6 | 50 | 0.000 | 0.600 |
| rr_base_em_cert_k5 | cross_raw_certshuf | 7 | 50 | 0.020 | 0.420 |
| rr_base_em_cert_k5 | cross_raw_certshuf | 8 | 50 | 0.060 | 0.500 |
| rr_base_em_cert_k5 | cross_raw_certshuf | 9 | 50 | 0.080 | 0.500 |
| rr_base_em_cert_k5 | cross_raw_certshuf | 10 | 50 | 0.140 | 0.580 |
| rr_base_em_prior | raw_pair | 1 | 50 | 0.040 | 0.480 |
| rr_base_em_prior | raw_pair | 2 | 50 | 0.000 | 0.440 |
| rr_base_em_prior | raw_pair | 3 | 50 | 0.000 | 0.540 |
| rr_base_em_prior | raw_pair | 4 | 50 | 0.040 | 0.400 |
| rr_base_em_prior | raw_pair | 5 | 50 | 0.020 | 0.340 |
| rr_base_em_prior | raw_pair | 6 | 50 | 0.040 | 0.540 |
| rr_base_em_prior | raw_pair | 7 | 50 | 0.040 | 0.600 |
| rr_base_em_prior | raw_pair | 8 | 50 | 0.040 | 0.500 |
| rr_base_em_prior | raw_pair | 9 | 49 | 0.102 | 0.653 |
| rr_base_em_prior | raw_pair | 10 | 51 | 0.000 | 0.647 |
| rr_base_em_prior | cross_pair | 1 | 50 | 0.000 | 0.600 |
| rr_base_em_prior | cross_pair | 2 | 50 | 0.000 | 0.520 |
| rr_base_em_prior | cross_pair | 3 | 50 | 0.000 | 0.520 |
| rr_base_em_prior | cross_pair | 4 | 50 | 0.040 | 0.560 |
| rr_base_em_prior | cross_pair | 5 | 50 | 0.060 | 0.520 |
| rr_base_em_prior | cross_pair | 6 | 50 | 0.040 | 0.500 |
| rr_base_em_prior | cross_pair | 7 | 50 | 0.000 | 0.620 |
| rr_base_em_prior | cross_pair | 8 | 50 | 0.040 | 0.440 |
| rr_base_em_prior | cross_pair | 9 | 50 | 0.020 | 0.360 |
| rr_base_em_prior | cross_pair | 10 | 50 | 0.000 | 0.500 |
| rr_base_em_prior | cross_raw_pair | 1 | 50 | 0.020 | 0.560 |
| rr_base_em_prior | cross_raw_pair | 2 | 50 | 0.040 | 0.480 |
| rr_base_em_prior | cross_raw_pair | 3 | 50 | 0.020 | 0.560 |
| rr_base_em_prior | cross_raw_pair | 4 | 50 | 0.060 | 0.500 |
| rr_base_em_prior | cross_raw_pair | 5 | 50 | 0.040 | 0.480 |
| rr_base_em_prior | cross_raw_pair | 6 | 50 | 0.020 | 0.480 |
| rr_base_em_prior | cross_raw_pair | 7 | 50 | 0.060 | 0.460 |
| rr_base_em_prior | cross_raw_pair | 8 | 50 | 0.020 | 0.580 |
| rr_base_em_prior | cross_raw_pair | 9 | 50 | 0.040 | 0.560 |
| rr_base_em_prior | cross_raw_pair | 10 | 50 | 0.020 | 0.480 |
| rr_base_em_prior | cross_raw_hard | 1 | 50 | 0.000 | 0.520 |
| rr_base_em_prior | cross_raw_hard | 2 | 50 | 0.000 | 0.580 |
| rr_base_em_prior | cross_raw_hard | 3 | 50 | 0.020 | 0.520 |
| rr_base_em_prior | cross_raw_hard | 4 | 50 | 0.060 | 0.600 |
| rr_base_em_prior | cross_raw_hard | 5 | 50 | 0.000 | 0.380 |
| rr_base_em_prior | cross_raw_hard | 6 | 50 | 0.000 | 0.520 |
| rr_base_em_prior | cross_raw_hard | 7 | 50 | 0.040 | 0.420 |
| rr_base_em_prior | cross_raw_hard | 8 | 50 | 0.020 | 0.560 |
| rr_base_em_prior | cross_raw_hard | 9 | 50 | 0.040 | 0.560 |
| rr_base_em_prior | cross_raw_hard | 10 | 50 | 0.100 | 0.480 |
| rr_base_em_prior | cross_raw_shuf | 1 | 50 | 0.020 | 0.620 |
| rr_base_em_prior | cross_raw_shuf | 2 | 50 | 0.000 | 0.620 |
| rr_base_em_prior | cross_raw_shuf | 3 | 50 | 0.020 | 0.500 |
| rr_base_em_prior | cross_raw_shuf | 4 | 50 | 0.060 | 0.560 |
| rr_base_em_prior | cross_raw_shuf | 5 | 50 | 0.000 | 0.540 |
| rr_base_em_prior | cross_raw_shuf | 6 | 50 | 0.080 | 0.420 |
| rr_base_em_prior | cross_raw_shuf | 7 | 50 | 0.040 | 0.500 |
| rr_base_em_prior | cross_raw_shuf | 8 | 50 | 0.080 | 0.480 |
| rr_base_em_prior | cross_raw_shuf | 9 | 50 | 0.040 | 0.460 |
| rr_base_em_prior | cross_raw_shuf | 10 | 50 | 0.020 | 0.440 |
| rr_base_em_prior | cross_raw_certshuf | 1 | 50 | 0.000 | 0.640 |
| rr_base_em_prior | cross_raw_certshuf | 2 | 50 | 0.000 | 0.480 |
| rr_base_em_prior | cross_raw_certshuf | 3 | 50 | 0.000 | 0.460 |
| rr_base_em_prior | cross_raw_certshuf | 4 | 50 | 0.040 | 0.520 |
| rr_base_em_prior | cross_raw_certshuf | 5 | 50 | 0.000 | 0.500 |
| rr_base_em_prior | cross_raw_certshuf | 6 | 50 | 0.040 | 0.420 |
| rr_base_em_prior | cross_raw_certshuf | 7 | 50 | 0.000 | 0.560 |
| rr_base_em_prior | cross_raw_certshuf | 8 | 50 | 0.020 | 0.580 |
| rr_base_em_prior | cross_raw_certshuf | 9 | 50 | 0.040 | 0.480 |
| rr_base_em_prior | cross_raw_certshuf | 10 | 50 | 0.100 | 0.500 |
| rr_base_em_prior_k5 | raw_pair | 1 | 50 | 0.000 | 0.480 |
| rr_base_em_prior_k5 | raw_pair | 2 | 50 | 0.040 | 0.560 |
| rr_base_em_prior_k5 | raw_pair | 3 | 50 | 0.000 | 0.500 |
| rr_base_em_prior_k5 | raw_pair | 4 | 50 | 0.020 | 0.380 |
| rr_base_em_prior_k5 | raw_pair | 5 | 50 | 0.080 | 0.460 |
| rr_base_em_prior_k5 | raw_pair | 6 | 50 | 0.020 | 0.500 |
| rr_base_em_prior_k5 | raw_pair | 7 | 50 | 0.020 | 0.440 |
| rr_base_em_prior_k5 | raw_pair | 8 | 50 | 0.000 | 0.560 |
| rr_base_em_prior_k5 | raw_pair | 9 | 50 | 0.060 | 0.680 |
| rr_base_em_prior_k5 | raw_pair | 10 | 50 | 0.000 | 0.580 |
| rr_base_em_prior_k5 | cross_pair | 1 | 50 | 0.020 | 0.580 |
| rr_base_em_prior_k5 | cross_pair | 2 | 50 | 0.000 | 0.460 |
| rr_base_em_prior_k5 | cross_pair | 3 | 50 | 0.060 | 0.560 |
| rr_base_em_prior_k5 | cross_pair | 4 | 50 | 0.080 | 0.580 |
| rr_base_em_prior_k5 | cross_pair | 5 | 50 | 0.000 | 0.560 |
| rr_base_em_prior_k5 | cross_pair | 6 | 50 | 0.040 | 0.500 |
| rr_base_em_prior_k5 | cross_pair | 7 | 50 | 0.020 | 0.560 |
| rr_base_em_prior_k5 | cross_pair | 8 | 50 | 0.000 | 0.540 |
| rr_base_em_prior_k5 | cross_pair | 9 | 50 | 0.060 | 0.380 |
| rr_base_em_prior_k5 | cross_pair | 10 | 50 | 0.020 | 0.420 |
| rr_base_em_prior_k5 | cross_raw_pair | 1 | 50 | 0.000 | 0.460 |
| rr_base_em_prior_k5 | cross_raw_pair | 2 | 50 | 0.040 | 0.500 |
| rr_base_em_prior_k5 | cross_raw_pair | 3 | 50 | 0.000 | 0.480 |
| rr_base_em_prior_k5 | cross_raw_pair | 4 | 50 | 0.020 | 0.400 |
| rr_base_em_prior_k5 | cross_raw_pair | 5 | 50 | 0.020 | 0.620 |
| rr_base_em_prior_k5 | cross_raw_pair | 6 | 50 | 0.040 | 0.420 |
| rr_base_em_prior_k5 | cross_raw_pair | 7 | 50 | 0.040 | 0.580 |
| rr_base_em_prior_k5 | cross_raw_pair | 8 | 50 | 0.020 | 0.540 |
| rr_base_em_prior_k5 | cross_raw_pair | 9 | 50 | 0.080 | 0.520 |
| rr_base_em_prior_k5 | cross_raw_pair | 10 | 50 | 0.000 | 0.620 |
| rr_base_em_prior_k5 | cross_raw_hard | 1 | 50 | 0.000 | 0.460 |
| rr_base_em_prior_k5 | cross_raw_hard | 2 | 50 | 0.040 | 0.500 |
| rr_base_em_prior_k5 | cross_raw_hard | 3 | 50 | 0.000 | 0.480 |
| rr_base_em_prior_k5 | cross_raw_hard | 4 | 50 | 0.020 | 0.400 |
| rr_base_em_prior_k5 | cross_raw_hard | 5 | 50 | 0.020 | 0.620 |
| rr_base_em_prior_k5 | cross_raw_hard | 6 | 50 | 0.040 | 0.420 |
| rr_base_em_prior_k5 | cross_raw_hard | 7 | 50 | 0.040 | 0.580 |
| rr_base_em_prior_k5 | cross_raw_hard | 8 | 50 | 0.020 | 0.540 |
| rr_base_em_prior_k5 | cross_raw_hard | 9 | 50 | 0.080 | 0.520 |
| rr_base_em_prior_k5 | cross_raw_hard | 10 | 50 | 0.000 | 0.620 |
| rr_base_em_prior_k5 | cross_raw_shuf | 1 | 50 | 0.000 | 0.540 |
| rr_base_em_prior_k5 | cross_raw_shuf | 2 | 50 | 0.060 | 0.620 |
| rr_base_em_prior_k5 | cross_raw_shuf | 3 | 50 | 0.020 | 0.580 |
| rr_base_em_prior_k5 | cross_raw_shuf | 4 | 50 | 0.080 | 0.520 |
| rr_base_em_prior_k5 | cross_raw_shuf | 5 | 50 | 0.000 | 0.480 |
| rr_base_em_prior_k5 | cross_raw_shuf | 6 | 50 | 0.000 | 0.500 |
| rr_base_em_prior_k5 | cross_raw_shuf | 7 | 50 | 0.020 | 0.400 |
| rr_base_em_prior_k5 | cross_raw_shuf | 8 | 50 | 0.020 | 0.460 |
| rr_base_em_prior_k5 | cross_raw_shuf | 9 | 50 | 0.040 | 0.440 |
| rr_base_em_prior_k5 | cross_raw_shuf | 10 | 50 | 0.060 | 0.600 |
| rr_base_em_prior_k5 | cross_raw_certshuf | 1 | 50 | 0.000 | 0.460 |
| rr_base_em_prior_k5 | cross_raw_certshuf | 2 | 50 | 0.000 | 0.460 |
| rr_base_em_prior_k5 | cross_raw_certshuf | 3 | 50 | 0.040 | 0.520 |
| rr_base_em_prior_k5 | cross_raw_certshuf | 4 | 50 | 0.000 | 0.620 |
| rr_base_em_prior_k5 | cross_raw_certshuf | 5 | 50 | 0.100 | 0.540 |
| rr_base_em_prior_k5 | cross_raw_certshuf | 6 | 50 | 0.000 | 0.440 |
| rr_base_em_prior_k5 | cross_raw_certshuf | 7 | 50 | 0.000 | 0.420 |
| rr_base_em_prior_k5 | cross_raw_certshuf | 8 | 50 | 0.040 | 0.440 |
| rr_base_em_prior_k5 | cross_raw_certshuf | 9 | 50 | 0.080 | 0.660 |
| rr_base_em_prior_k5 | cross_raw_certshuf | 10 | 50 | 0.020 | 0.580 |
| rr_base_judge_cert | raw_pair | 1 | 50 | 0.120 | 0.580 |
| rr_base_judge_cert | raw_pair | 2 | 50 | 0.100 | 0.560 |
| rr_base_judge_cert | raw_pair | 3 | 49 | 0.082 | 0.633 |
| rr_base_judge_cert | raw_pair | 4 | 51 | 0.216 | 0.765 |
| rr_base_judge_cert | raw_pair | 5 | 50 | 0.280 | 0.760 |
| rr_base_judge_cert | raw_pair | 6 | 50 | 0.080 | 0.620 |
| rr_base_judge_cert | raw_pair | 7 | 50 | 0.100 | 0.620 |
| rr_base_judge_cert | raw_pair | 8 | 50 | 0.120 | 0.660 |
| rr_base_judge_cert | raw_pair | 9 | 50 | 0.120 | 0.620 |
| rr_base_judge_cert | raw_pair | 10 | 50 | 0.060 | 0.520 |
| rr_base_judge_cert | cross_pair | 1 | 50 | 0.140 | 0.600 |
| rr_base_judge_cert | cross_pair | 2 | 50 | 0.100 | 0.620 |
| rr_base_judge_cert | cross_pair | 3 | 50 | 0.120 | 0.600 |
| rr_base_judge_cert | cross_pair | 4 | 50 | 0.120 | 0.660 |
| rr_base_judge_cert | cross_pair | 5 | 50 | 0.120 | 0.780 |
| rr_base_judge_cert | cross_pair | 6 | 50 | 0.160 | 0.580 |
| rr_base_judge_cert | cross_pair | 7 | 50 | 0.220 | 0.700 |
| rr_base_judge_cert | cross_pair | 8 | 50 | 0.080 | 0.600 |
| rr_base_judge_cert | cross_pair | 9 | 50 | 0.120 | 0.540 |
| rr_base_judge_cert | cross_pair | 10 | 50 | 0.120 | 0.660 |
| rr_base_judge_cert | cross_raw_pair | 1 | 50 | 0.180 | 0.620 |
| rr_base_judge_cert | cross_raw_pair | 2 | 50 | 0.120 | 0.640 |
| rr_base_judge_cert | cross_raw_pair | 3 | 50 | 0.080 | 0.520 |
| rr_base_judge_cert | cross_raw_pair | 4 | 50 | 0.100 | 0.700 |
| rr_base_judge_cert | cross_raw_pair | 5 | 50 | 0.200 | 0.660 |
| rr_base_judge_cert | cross_raw_pair | 6 | 50 | 0.140 | 0.620 |
| rr_base_judge_cert | cross_raw_pair | 7 | 50 | 0.140 | 0.680 |
| rr_base_judge_cert | cross_raw_pair | 8 | 50 | 0.180 | 0.700 |
| rr_base_judge_cert | cross_raw_pair | 9 | 50 | 0.040 | 0.580 |
| rr_base_judge_cert | cross_raw_pair | 10 | 50 | 0.120 | 0.620 |
| rr_base_judge_cert | cross_raw_hard | 1 | 50 | 0.060 | 0.600 |
| rr_base_judge_cert | cross_raw_hard | 2 | 50 | 0.020 | 0.660 |
| rr_base_judge_cert | cross_raw_hard | 3 | 50 | 0.040 | 0.620 |
| rr_base_judge_cert | cross_raw_hard | 4 | 50 | 0.100 | 0.660 |
| rr_base_judge_cert | cross_raw_hard | 5 | 50 | 0.060 | 0.700 |
| rr_base_judge_cert | cross_raw_hard | 6 | 50 | 0.040 | 0.680 |
| rr_base_judge_cert | cross_raw_hard | 7 | 50 | 0.100 | 0.740 |
| rr_base_judge_cert | cross_raw_hard | 8 | 50 | 0.060 | 0.600 |
| rr_base_judge_cert | cross_raw_hard | 9 | 50 | 0.140 | 0.620 |
| rr_base_judge_cert | cross_raw_hard | 10 | 50 | 0.040 | 0.460 |
| rr_base_judge_cert | cross_raw_shuf | 1 | 50 | 0.080 | 0.680 |
| rr_base_judge_cert | cross_raw_shuf | 2 | 50 | 0.220 | 0.600 |
| rr_base_judge_cert | cross_raw_shuf | 3 | 50 | 0.180 | 0.660 |
| rr_base_judge_cert | cross_raw_shuf | 4 | 50 | 0.060 | 0.660 |
| rr_base_judge_cert | cross_raw_shuf | 5 | 50 | 0.200 | 0.680 |
| rr_base_judge_cert | cross_raw_shuf | 6 | 50 | 0.060 | 0.620 |
| rr_base_judge_cert | cross_raw_shuf | 7 | 50 | 0.120 | 0.660 |
| rr_base_judge_cert | cross_raw_shuf | 8 | 50 | 0.080 | 0.620 |
| rr_base_judge_cert | cross_raw_shuf | 9 | 50 | 0.200 | 0.640 |
| rr_base_judge_cert | cross_raw_shuf | 10 | 50 | 0.080 | 0.520 |
| rr_base_judge_cert | cross_raw_certshuf | 1 | 50 | 0.100 | 0.540 |
| rr_base_judge_cert | cross_raw_certshuf | 2 | 50 | 0.220 | 0.740 |
| rr_base_judge_cert | cross_raw_certshuf | 3 | 50 | 0.120 | 0.600 |
| rr_base_judge_cert | cross_raw_certshuf | 4 | 50 | 0.100 | 0.640 |
| rr_base_judge_cert | cross_raw_certshuf | 5 | 50 | 0.120 | 0.580 |
| rr_base_judge_cert | cross_raw_certshuf | 6 | 50 | 0.060 | 0.740 |
| rr_base_judge_cert | cross_raw_certshuf | 7 | 50 | 0.080 | 0.660 |
| rr_base_judge_cert | cross_raw_certshuf | 8 | 50 | 0.100 | 0.640 |
| rr_base_judge_cert | cross_raw_certshuf | 9 | 50 | 0.200 | 0.600 |
| rr_base_judge_cert | cross_raw_certshuf | 10 | 50 | 0.040 | 0.600 |
| rr_base_judge_cert_k5 | raw_pair | 1 | 49 | 0.020 | 0.490 |
| rr_base_judge_cert_k5 | raw_pair | 2 | 51 | 0.137 | 0.451 |
| rr_base_judge_cert_k5 | raw_pair | 3 | 47 | 0.128 | 0.660 |
| rr_base_judge_cert_k5 | raw_pair | 4 | 53 | 0.075 | 0.642 |
| rr_base_judge_cert_k5 | raw_pair | 5 | 50 | 0.220 | 0.680 |
| rr_base_judge_cert_k5 | raw_pair | 6 | 46 | 0.261 | 0.783 |
| rr_base_judge_cert_k5 | raw_pair | 7 | 48 | 0.062 | 0.708 |
| rr_base_judge_cert_k5 | raw_pair | 8 | 56 | 0.018 | 0.607 |
| rr_base_judge_cert_k5 | raw_pair | 9 | 50 | 0.040 | 0.580 |
| rr_base_judge_cert_k5 | raw_pair | 10 | 50 | 0.020 | 0.760 |
| rr_base_judge_cert_k5 | cross_pair | 1 | 50 | 0.280 | 0.760 |
| rr_base_judge_cert_k5 | cross_pair | 2 | 50 | 0.020 | 0.480 |
| rr_base_judge_cert_k5 | cross_pair | 3 | 50 | 0.020 | 0.660 |
| rr_base_judge_cert_k5 | cross_pair | 4 | 50 | 0.100 | 0.720 |
| rr_base_judge_cert_k5 | cross_pair | 5 | 50 | 0.100 | 0.580 |
| rr_base_judge_cert_k5 | cross_pair | 6 | 50 | 0.100 | 0.600 |
| rr_base_judge_cert_k5 | cross_pair | 7 | 50 | 0.040 | 0.560 |
| rr_base_judge_cert_k5 | cross_pair | 8 | 50 | 0.120 | 0.700 |
| rr_base_judge_cert_k5 | cross_pair | 9 | 50 | 0.020 | 0.620 |
| rr_base_judge_cert_k5 | cross_pair | 10 | 50 | 0.000 | 0.660 |
| rr_base_judge_cert_k5 | cross_raw_pair | 1 | 50 | 0.040 | 0.480 |
| rr_base_judge_cert_k5 | cross_raw_pair | 2 | 50 | 0.040 | 0.560 |
| rr_base_judge_cert_k5 | cross_raw_pair | 3 | 50 | 0.100 | 0.740 |
| rr_base_judge_cert_k5 | cross_raw_pair | 4 | 50 | 0.100 | 0.540 |
| rr_base_judge_cert_k5 | cross_raw_pair | 5 | 50 | 0.180 | 0.740 |
| rr_base_judge_cert_k5 | cross_raw_pair | 6 | 50 | 0.080 | 0.600 |
| rr_base_judge_cert_k5 | cross_raw_pair | 7 | 50 | 0.180 | 0.720 |
| rr_base_judge_cert_k5 | cross_raw_pair | 8 | 50 | 0.100 | 0.700 |
| rr_base_judge_cert_k5 | cross_raw_pair | 9 | 50 | 0.040 | 0.640 |
| rr_base_judge_cert_k5 | cross_raw_pair | 10 | 50 | 0.040 | 0.620 |
| rr_base_judge_cert_k5 | cross_raw_hard | 1 | 50 | 0.040 | 0.480 |
| rr_base_judge_cert_k5 | cross_raw_hard | 2 | 50 | 0.040 | 0.560 |
| rr_base_judge_cert_k5 | cross_raw_hard | 3 | 50 | 0.100 | 0.740 |
| rr_base_judge_cert_k5 | cross_raw_hard | 4 | 50 | 0.100 | 0.540 |
| rr_base_judge_cert_k5 | cross_raw_hard | 5 | 50 | 0.180 | 0.740 |
| rr_base_judge_cert_k5 | cross_raw_hard | 6 | 50 | 0.080 | 0.600 |
| rr_base_judge_cert_k5 | cross_raw_hard | 7 | 50 | 0.180 | 0.720 |
| rr_base_judge_cert_k5 | cross_raw_hard | 8 | 50 | 0.100 | 0.700 |
| rr_base_judge_cert_k5 | cross_raw_hard | 9 | 50 | 0.040 | 0.640 |
| rr_base_judge_cert_k5 | cross_raw_hard | 10 | 50 | 0.040 | 0.620 |
| rr_base_judge_cert_k5 | cross_raw_shuf | 1 | 50 | 0.020 | 0.760 |
| rr_base_judge_cert_k5 | cross_raw_shuf | 2 | 50 | 0.020 | 0.580 |
| rr_base_judge_cert_k5 | cross_raw_shuf | 3 | 50 | 0.060 | 0.480 |
| rr_base_judge_cert_k5 | cross_raw_shuf | 4 | 50 | 0.060 | 0.620 |
| rr_base_judge_cert_k5 | cross_raw_shuf | 5 | 50 | 0.100 | 0.700 |
| rr_base_judge_cert_k5 | cross_raw_shuf | 6 | 50 | 0.180 | 0.740 |
| rr_base_judge_cert_k5 | cross_raw_shuf | 7 | 50 | 0.140 | 0.700 |
| rr_base_judge_cert_k5 | cross_raw_shuf | 8 | 50 | 0.160 | 0.620 |
| rr_base_judge_cert_k5 | cross_raw_shuf | 9 | 50 | 0.020 | 0.620 |
| rr_base_judge_cert_k5 | cross_raw_shuf | 10 | 50 | 0.080 | 0.520 |
| rr_base_judge_cert_k5 | cross_raw_certshuf | 1 | 50 | 0.040 | 0.440 |
| rr_base_judge_cert_k5 | cross_raw_certshuf | 2 | 50 | 0.160 | 0.620 |
| rr_base_judge_cert_k5 | cross_raw_certshuf | 3 | 50 | 0.280 | 0.680 |
| rr_base_judge_cert_k5 | cross_raw_certshuf | 4 | 50 | 0.140 | 0.660 |
| rr_base_judge_cert_k5 | cross_raw_certshuf | 5 | 50 | 0.200 | 0.740 |
| rr_base_judge_cert_k5 | cross_raw_certshuf | 6 | 50 | 0.000 | 0.600 |
| rr_base_judge_cert_k5 | cross_raw_certshuf | 7 | 50 | 0.040 | 0.540 |
| rr_base_judge_cert_k5 | cross_raw_certshuf | 8 | 50 | 0.040 | 0.740 |
| rr_base_judge_cert_k5 | cross_raw_certshuf | 9 | 50 | 0.080 | 0.680 |
| rr_base_judge_cert_k5 | cross_raw_certshuf | 10 | 50 | 0.040 | 0.640 |
| rr_base_judge_prior | raw_pair | 1 | 50 | 0.160 | 0.600 |
| rr_base_judge_prior | raw_pair | 2 | 50 | 0.120 | 0.580 |
| rr_base_judge_prior | raw_pair | 3 | 50 | 0.160 | 0.540 |
| rr_base_judge_prior | raw_pair | 4 | 50 | 0.200 | 0.620 |
| rr_base_judge_prior | raw_pair | 5 | 50 | 0.120 | 0.680 |
| rr_base_judge_prior | raw_pair | 6 | 50 | 0.240 | 0.620 |
| rr_base_judge_prior | raw_pair | 7 | 50 | 0.260 | 0.620 |
| rr_base_judge_prior | raw_pair | 8 | 50 | 0.120 | 0.700 |
| rr_base_judge_prior | raw_pair | 9 | 50 | 0.300 | 0.640 |
| rr_base_judge_prior | raw_pair | 10 | 50 | 0.320 | 0.740 |
| rr_base_judge_prior | cross_pair | 1 | 50 | 0.220 | 0.720 |
| rr_base_judge_prior | cross_pair | 2 | 50 | 0.300 | 0.760 |
| rr_base_judge_prior | cross_pair | 3 | 50 | 0.320 | 0.800 |
| rr_base_judge_prior | cross_pair | 4 | 50 | 0.180 | 0.560 |
| rr_base_judge_prior | cross_pair | 5 | 50 | 0.160 | 0.660 |
| rr_base_judge_prior | cross_pair | 6 | 50 | 0.160 | 0.680 |
| rr_base_judge_prior | cross_pair | 7 | 50 | 0.260 | 0.640 |
| rr_base_judge_prior | cross_pair | 8 | 50 | 0.140 | 0.620 |
| rr_base_judge_prior | cross_pair | 9 | 50 | 0.060 | 0.440 |
| rr_base_judge_prior | cross_pair | 10 | 50 | 0.080 | 0.460 |
| rr_base_judge_prior | cross_raw_pair | 1 | 50 | 0.280 | 0.700 |
| rr_base_judge_prior | cross_raw_pair | 2 | 50 | 0.340 | 0.740 |
| rr_base_judge_prior | cross_raw_pair | 3 | 50 | 0.180 | 0.660 |
| rr_base_judge_prior | cross_raw_pair | 4 | 50 | 0.120 | 0.700 |
| rr_base_judge_prior | cross_raw_pair | 5 | 50 | 0.240 | 0.560 |
| rr_base_judge_prior | cross_raw_pair | 6 | 50 | 0.160 | 0.620 |
| rr_base_judge_prior | cross_raw_pair | 7 | 50 | 0.120 | 0.680 |
| rr_base_judge_prior | cross_raw_pair | 8 | 50 | 0.160 | 0.600 |
| rr_base_judge_prior | cross_raw_pair | 9 | 50 | 0.100 | 0.560 |
| rr_base_judge_prior | cross_raw_pair | 10 | 50 | 0.180 | 0.520 |
| rr_base_judge_prior | cross_raw_hard | 1 | 50 | 0.120 | 0.680 |
| rr_base_judge_prior | cross_raw_hard | 2 | 50 | 0.180 | 0.720 |
| rr_base_judge_prior | cross_raw_hard | 3 | 50 | 0.160 | 0.660 |
| rr_base_judge_prior | cross_raw_hard | 4 | 50 | 0.060 | 0.580 |
| rr_base_judge_prior | cross_raw_hard | 5 | 50 | 0.160 | 0.680 |
| rr_base_judge_prior | cross_raw_hard | 6 | 50 | 0.120 | 0.700 |
| rr_base_judge_prior | cross_raw_hard | 7 | 50 | 0.120 | 0.560 |
| rr_base_judge_prior | cross_raw_hard | 8 | 50 | 0.140 | 0.720 |
| rr_base_judge_prior | cross_raw_hard | 9 | 50 | 0.100 | 0.600 |
| rr_base_judge_prior | cross_raw_hard | 10 | 50 | 0.140 | 0.440 |
| rr_base_judge_prior | cross_raw_shuf | 1 | 50 | 0.260 | 0.720 |
| rr_base_judge_prior | cross_raw_shuf | 2 | 50 | 0.160 | 0.720 |
| rr_base_judge_prior | cross_raw_shuf | 3 | 50 | 0.220 | 0.580 |
| rr_base_judge_prior | cross_raw_shuf | 4 | 50 | 0.220 | 0.640 |
| rr_base_judge_prior | cross_raw_shuf | 5 | 50 | 0.200 | 0.720 |
| rr_base_judge_prior | cross_raw_shuf | 6 | 50 | 0.140 | 0.680 |
| rr_base_judge_prior | cross_raw_shuf | 7 | 50 | 0.160 | 0.580 |
| rr_base_judge_prior | cross_raw_shuf | 8 | 50 | 0.240 | 0.560 |
| rr_base_judge_prior | cross_raw_shuf | 9 | 50 | 0.200 | 0.480 |
| rr_base_judge_prior | cross_raw_shuf | 10 | 50 | 0.140 | 0.660 |
| rr_base_judge_prior | cross_raw_certshuf | 1 | 50 | 0.260 | 0.660 |
| rr_base_judge_prior | cross_raw_certshuf | 2 | 50 | 0.340 | 0.740 |
| rr_base_judge_prior | cross_raw_certshuf | 3 | 50 | 0.180 | 0.660 |
| rr_base_judge_prior | cross_raw_certshuf | 4 | 50 | 0.160 | 0.680 |
| rr_base_judge_prior | cross_raw_certshuf | 5 | 50 | 0.160 | 0.740 |
| rr_base_judge_prior | cross_raw_certshuf | 6 | 50 | 0.280 | 0.680 |
| rr_base_judge_prior | cross_raw_certshuf | 7 | 50 | 0.200 | 0.660 |
| rr_base_judge_prior | cross_raw_certshuf | 8 | 50 | 0.120 | 0.620 |
| rr_base_judge_prior | cross_raw_certshuf | 9 | 50 | 0.120 | 0.360 |
| rr_base_judge_prior | cross_raw_certshuf | 10 | 50 | 0.140 | 0.540 |
| rr_cap_em_cert | raw_pair | 1 | 50 | 0.000 | 0.440 |
| rr_cap_em_cert | raw_pair | 2 | 50 | 0.020 | 0.440 |
| rr_cap_em_cert | raw_pair | 3 | 49 | 0.020 | 0.490 |
| rr_cap_em_cert | raw_pair | 4 | 51 | 0.059 | 0.431 |
| rr_cap_em_cert | raw_pair | 5 | 50 | 0.080 | 0.540 |
| rr_cap_em_cert | raw_pair | 6 | 50 | 0.020 | 0.540 |
| rr_cap_em_cert | raw_pair | 7 | 49 | 0.082 | 0.510 |
| rr_cap_em_cert | raw_pair | 8 | 51 | 0.137 | 0.588 |
| rr_cap_em_cert | raw_pair | 9 | 50 | 0.040 | 0.700 |
| rr_cap_em_cert | raw_pair | 10 | 50 | 0.000 | 0.600 |
| rr_cap_em_cert | cross_pair | 1 | 50 | 0.060 | 0.580 |
| rr_cap_em_cert | cross_pair | 2 | 50 | 0.040 | 0.520 |
| rr_cap_em_cert | cross_pair | 3 | 50 | 0.000 | 0.460 |
| rr_cap_em_cert | cross_pair | 4 | 50 | 0.040 | 0.500 |
| rr_cap_em_cert | cross_pair | 5 | 50 | 0.080 | 0.520 |
| rr_cap_em_cert | cross_pair | 6 | 50 | 0.080 | 0.560 |
| rr_cap_em_cert | cross_pair | 7 | 50 | 0.080 | 0.620 |
| rr_cap_em_cert | cross_pair | 8 | 50 | 0.040 | 0.540 |
| rr_cap_em_cert | cross_pair | 9 | 50 | 0.020 | 0.540 |
| rr_cap_em_cert | cross_pair | 10 | 50 | 0.020 | 0.440 |
| rr_cap_em_cert | cross_raw_pair | 1 | 50 | 0.020 | 0.480 |
| rr_cap_em_cert | cross_raw_pair | 2 | 50 | 0.020 | 0.540 |
| rr_cap_em_cert | cross_raw_pair | 3 | 50 | 0.040 | 0.460 |
| rr_cap_em_cert | cross_raw_pair | 4 | 50 | 0.080 | 0.520 |
| rr_cap_em_cert | cross_raw_pair | 5 | 50 | 0.060 | 0.480 |
| rr_cap_em_cert | cross_raw_pair | 6 | 50 | 0.040 | 0.640 |
| rr_cap_em_cert | cross_raw_pair | 7 | 50 | 0.020 | 0.500 |
| rr_cap_em_cert | cross_raw_pair | 8 | 50 | 0.020 | 0.560 |
| rr_cap_em_cert | cross_raw_pair | 9 | 50 | 0.060 | 0.480 |
| rr_cap_em_cert | cross_raw_pair | 10 | 50 | 0.020 | 0.620 |
| rr_cap_em_cert | cross_raw_hard | 1 | 50 | 0.060 | 0.400 |
| rr_cap_em_cert | cross_raw_hard | 2 | 50 | 0.020 | 0.400 |
| rr_cap_em_cert | cross_raw_hard | 3 | 50 | 0.120 | 0.680 |
| rr_cap_em_cert | cross_raw_hard | 4 | 50 | 0.060 | 0.580 |
| rr_cap_em_cert | cross_raw_hard | 5 | 50 | 0.060 | 0.540 |
| rr_cap_em_cert | cross_raw_hard | 6 | 50 | 0.020 | 0.580 |
| rr_cap_em_cert | cross_raw_hard | 7 | 50 | 0.040 | 0.500 |
| rr_cap_em_cert | cross_raw_hard | 8 | 50 | 0.060 | 0.520 |
| rr_cap_em_cert | cross_raw_hard | 9 | 50 | 0.020 | 0.460 |
| rr_cap_em_cert | cross_raw_hard | 10 | 50 | 0.000 | 0.620 |
| rr_cap_em_cert | cross_raw_shuf | 1 | 50 | 0.020 | 0.520 |
| rr_cap_em_cert | cross_raw_shuf | 2 | 50 | 0.100 | 0.620 |
| rr_cap_em_cert | cross_raw_shuf | 3 | 50 | 0.000 | 0.480 |
| rr_cap_em_cert | cross_raw_shuf | 4 | 50 | 0.040 | 0.360 |
| rr_cap_em_cert | cross_raw_shuf | 5 | 50 | 0.040 | 0.540 |
| rr_cap_em_cert | cross_raw_shuf | 6 | 50 | 0.040 | 0.580 |
| rr_cap_em_cert | cross_raw_shuf | 7 | 50 | 0.020 | 0.520 |
| rr_cap_em_cert | cross_raw_shuf | 8 | 50 | 0.180 | 0.640 |
| rr_cap_em_cert | cross_raw_shuf | 9 | 50 | 0.020 | 0.500 |
| rr_cap_em_cert | cross_raw_shuf | 10 | 50 | 0.100 | 0.520 |
| rr_cap_em_cert | cross_raw_certshuf | 1 | 50 | 0.000 | 0.560 |
| rr_cap_em_cert | cross_raw_certshuf | 2 | 50 | 0.020 | 0.440 |
| rr_cap_em_cert | cross_raw_certshuf | 3 | 50 | 0.020 | 0.300 |
| rr_cap_em_cert | cross_raw_certshuf | 4 | 50 | 0.020 | 0.560 |
| rr_cap_em_cert | cross_raw_certshuf | 5 | 50 | 0.060 | 0.520 |
| rr_cap_em_cert | cross_raw_certshuf | 6 | 50 | 0.100 | 0.560 |
| rr_cap_em_cert | cross_raw_certshuf | 7 | 50 | 0.020 | 0.560 |
| rr_cap_em_cert | cross_raw_certshuf | 8 | 50 | 0.060 | 0.620 |
| rr_cap_em_cert | cross_raw_certshuf | 9 | 50 | 0.040 | 0.560 |
| rr_cap_em_cert | cross_raw_certshuf | 10 | 50 | 0.020 | 0.600 |

## 4. Per type (LOTO, cross_raw_pair)

| run | K | type | n | r@1 / r@10 / r@25 |
|---|---|---|---|---|
| rr_base_em_cert | 10 | knowledge-update | 78 | 0.038 / 0.218 / 0.218 |
| rr_base_em_cert | 10 | multi-session | 133 | 0.023 / 0.098 / 0.098 |
| rr_base_em_cert | 10 | single-session-assistant | 56 | 0.000 / 0.000 / 0.000 |
| rr_base_em_cert | 10 | single-session-preference | 30 | 0.000 / 0.000 / 0.000 |
| rr_base_em_cert | 10 | single-session-user | 70 | 0.071 / 0.300 / 0.300 |
| rr_base_em_cert | 10 | temporal-reasoning | 133 | 0.030 / 0.278 / 0.278 |
| rr_base_em_cert | 25 | knowledge-update | 78 | 0.051 / 0.192 / 0.333 |
| rr_base_em_cert | 25 | multi-session | 133 | 0.023 / 0.173 / 0.263 |
| rr_base_em_cert | 25 | single-session-assistant | 56 | 0.000 / 0.000 / 0.018 |
| rr_base_em_cert | 25 | single-session-preference | 30 | 0.000 / 0.000 / 0.000 |
| rr_base_em_cert | 25 | single-session-user | 70 | 0.157 / 0.400 / 0.414 |
| rr_base_em_cert | 25 | temporal-reasoning | 133 | 0.023 / 0.128 / 0.308 |
| rr_base_em_cert | 50 | knowledge-update | 78 | 0.051 / 0.231 / 0.359 |
| rr_base_em_cert | 50 | multi-session | 133 | 0.053 / 0.165 / 0.323 |
| rr_base_em_cert | 50 | single-session-assistant | 56 | 0.018 / 0.036 / 0.054 |
| rr_base_em_cert | 50 | single-session-preference | 30 | 0.000 / 0.000 / 0.000 |
| rr_base_em_cert | 50 | single-session-user | 70 | 0.200 / 0.386 / 0.443 |
| rr_base_em_cert | 50 | temporal-reasoning | 133 | 0.015 / 0.068 / 0.188 |
| rr_base_em_cert_k5 | 5 | knowledge-update | 78 | 0.026 / 0.077 / 0.077 |
| rr_base_em_cert_k5 | 5 | multi-session | 133 | 0.038 / 0.068 / 0.068 |
| rr_base_em_cert_k5 | 5 | single-session-assistant | 56 | 0.000 / 0.000 / 0.000 |
| rr_base_em_cert_k5 | 5 | single-session-preference | 30 | 0.000 / 0.000 / 0.000 |
| rr_base_em_cert_k5 | 5 | single-session-user | 70 | 0.057 / 0.157 / 0.157 |
| rr_base_em_cert_k5 | 5 | temporal-reasoning | 133 | 0.211 / 0.263 / 0.263 |
| rr_base_em_prior | 10 | knowledge-update | 78 | 0.051 / 0.090 / 0.090 |
| rr_base_em_prior | 10 | multi-session | 133 | 0.000 / 0.015 / 0.015 |
| rr_base_em_prior | 10 | single-session-assistant | 56 | 0.018 / 0.018 / 0.018 |
| rr_base_em_prior | 10 | single-session-preference | 30 | 0.000 / 0.000 / 0.000 |
| rr_base_em_prior | 10 | single-session-user | 70 | 0.086 / 0.100 / 0.100 |
| rr_base_em_prior | 10 | temporal-reasoning | 133 | 0.023 / 0.135 / 0.135 |
| rr_base_em_prior | 25 | knowledge-update | 78 | 0.064 / 0.077 / 0.090 |
| rr_base_em_prior | 25 | multi-session | 133 | 0.015 / 0.038 / 0.045 |
| rr_base_em_prior | 25 | single-session-assistant | 56 | 0.018 / 0.018 / 0.018 |
| rr_base_em_prior | 25 | single-session-preference | 30 | 0.000 / 0.000 / 0.000 |
| rr_base_em_prior | 25 | single-session-user | 70 | 0.071 / 0.100 / 0.100 |
| rr_base_em_prior | 25 | temporal-reasoning | 133 | 0.030 / 0.083 / 0.218 |
| rr_base_em_prior_k5 | 5 | knowledge-update | 78 | 0.064 / 0.090 / 0.090 |
| rr_base_em_prior_k5 | 5 | multi-session | 133 | 0.000 / 0.008 / 0.008 |
| rr_base_em_prior_k5 | 5 | single-session-assistant | 56 | 0.018 / 0.018 / 0.018 |
| rr_base_em_prior_k5 | 5 | single-session-preference | 30 | 0.000 / 0.000 / 0.000 |
| rr_base_em_prior_k5 | 5 | single-session-user | 70 | 0.043 / 0.100 / 0.100 |
| rr_base_em_prior_k5 | 5 | temporal-reasoning | 133 | 0.030 / 0.098 / 0.098 |
| rr_base_judge_cert | 10 | knowledge-update | 78 | 0.231 / 0.372 / 0.372 |
| rr_base_judge_cert | 10 | multi-session | 133 | 0.053 / 0.128 / 0.128 |
| rr_base_judge_cert | 10 | single-session-assistant | 56 | 0.018 / 0.054 / 0.054 |
| rr_base_judge_cert | 10 | single-session-preference | 30 | 0.133 / 0.333 / 0.333 |
| rr_base_judge_cert | 10 | single-session-user | 70 | 0.429 / 0.586 / 0.586 |
| rr_base_judge_cert | 10 | temporal-reasoning | 133 | 0.015 / 0.143 / 0.143 |
| rr_base_judge_cert | 25 | knowledge-update | 78 | 0.154 / 0.487 / 0.577 |
| rr_base_judge_cert | 25 | multi-session | 133 | 0.030 / 0.143 / 0.241 |
| rr_base_judge_cert | 25 | single-session-assistant | 56 | 0.036 / 0.054 / 0.071 |
| rr_base_judge_cert | 25 | single-session-preference | 30 | 0.200 / 0.300 / 0.367 |
| rr_base_judge_cert | 25 | single-session-user | 70 | 0.486 / 0.586 / 0.671 |
| rr_base_judge_cert | 25 | temporal-reasoning | 133 | 0.053 / 0.120 / 0.211 |
| rr_base_judge_cert_k5 | 5 | knowledge-update | 78 | 0.128 / 0.244 / 0.244 |
| rr_base_judge_cert_k5 | 5 | multi-session | 133 | 0.045 / 0.090 / 0.090 |
| rr_base_judge_cert_k5 | 5 | single-session-assistant | 56 | 0.000 / 0.036 / 0.036 |
| rr_base_judge_cert_k5 | 5 | single-session-preference | 30 | 0.133 / 0.300 / 0.300 |
| rr_base_judge_cert_k5 | 5 | single-session-user | 70 | 0.271 / 0.414 / 0.414 |
| rr_base_judge_cert_k5 | 5 | temporal-reasoning | 133 | 0.045 / 0.098 / 0.098 |
| rr_base_judge_prior | 10 | knowledge-update | 78 | 0.397 / 0.564 / 0.564 |
| rr_base_judge_prior | 10 | multi-session | 133 | 0.030 / 0.030 / 0.030 |
| rr_base_judge_prior | 10 | single-session-assistant | 56 | 0.196 / 0.357 / 0.357 |
| rr_base_judge_prior | 10 | single-session-preference | 30 | 0.233 / 0.433 / 0.433 |
| rr_base_judge_prior | 10 | single-session-user | 70 | 0.571 / 0.686 / 0.686 |
| rr_base_judge_prior | 10 | temporal-reasoning | 133 | 0.098 / 0.233 / 0.233 |
| rr_base_judge_prior | 25 | knowledge-update | 78 | 0.179 / 0.423 / 0.654 |
| rr_base_judge_prior | 25 | multi-session | 133 | 0.023 / 0.045 / 0.090 |
| rr_base_judge_prior | 25 | single-session-assistant | 56 | 0.286 / 0.375 / 0.411 |
| rr_base_judge_prior | 25 | single-session-preference | 30 | 0.300 / 0.433 / 0.433 |
| rr_base_judge_prior | 25 | single-session-user | 70 | 0.543 / 0.657 / 0.700 |
| rr_base_judge_prior | 25 | temporal-reasoning | 133 | 0.105 / 0.188 / 0.271 |
| rr_cap_em_cert | 10 | knowledge-update | 78 | 0.013 / 0.244 / 0.244 |
| rr_cap_em_cert | 10 | multi-session | 133 | 0.023 / 0.113 / 0.113 |
| rr_cap_em_cert | 10 | single-session-assistant | 56 | 0.000 / 0.000 / 0.000 |
| rr_cap_em_cert | 10 | single-session-preference | 30 | 0.000 / 0.000 / 0.000 |
| rr_cap_em_cert | 10 | single-session-user | 70 | 0.157 / 0.357 / 0.357 |
| rr_cap_em_cert | 10 | temporal-reasoning | 133 | 0.038 / 0.331 / 0.331 |
| rr_cap_em_cert | 25 | knowledge-update | 78 | 0.051 / 0.167 / 0.321 |
| rr_cap_em_cert | 25 | multi-session | 133 | 0.023 / 0.195 / 0.308 |
| rr_cap_em_cert | 25 | single-session-assistant | 56 | 0.000 / 0.000 / 0.018 |
| rr_cap_em_cert | 25 | single-session-preference | 30 | 0.000 / 0.000 / 0.000 |
| rr_cap_em_cert | 25 | single-session-user | 70 | 0.129 / 0.400 / 0.457 |
| rr_cap_em_cert | 25 | temporal-reasoning | 133 | 0.023 / 0.090 / 0.368 |
