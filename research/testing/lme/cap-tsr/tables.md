### Pool

| pool | n | mean cands | recall em | r@10 em | r@25 em | recall judge | r@25 judge |
|---|---|---|---|---|---|---|---|
| base | 500 | 1843.7 | 0.514 | 0.070 | 0.100 | 0.634 | 0.368 |
| cap | 500 | 1845.5 | 0.528 | 0.070 | 0.100 | 0.644 | 0.368 |

### Pool per type

| type | n | base recall | base r@25 em | cap recall | cap r@25 em | base judge | cap judge |
|---|---|---|---|---|---|---|---|
| knowledge-update | 78 | 0.577 | 0.090 | 0.577 | 0.090 | 0.846 | 0.859 |
| multi-session | 133 | 0.564 | 0.045 | 0.571 | 0.045 | 0.602 | 0.609 |
| single-session-assistant | 56 | 0.554 | 0.018 | 0.554 | 0.018 | 0.643 | 0.643 |
| single-session-preference | 30 | 0.000 | 0.000 | 0.000 | 0.000 | 0.633 | 0.633 |
| single-session-user | 70 | 0.600 | 0.100 | 0.600 | 0.100 | 0.843 | 0.886 |
| temporal-reasoning | 133 | 0.481 | 0.218 | 0.526 | 0.218 | 0.429 | 0.429 |

### TSR

| run | variant | r@1 | r@5 | r@10 | r@25 | MRR | any |
|---|---|---|---|---|---|---|---|
| base/em | prior | 0.032 | 0.058 | 0.070 | 0.100 | 0.048 | 0.514 |
| base/em | LOTO all | 0.016 | 0.066 | 0.124 | 0.216 | 0.050 | 0.514 |
| base/em | LOTO no_cert | 0.020 | 0.058 | 0.102 | 0.188 | 0.046 | 0.514 |
| base/em | LOTO lexical_only | 0.018 | 0.076 | 0.134 | 0.244 | 0.054 | 0.514 |
| base/em | LOTO cert_only | 0.066 | 0.134 | 0.190 | 0.268 | 0.106 | 0.514 |
| base/em | LOTO no_recompute | 0.012 | 0.088 | 0.150 | 0.212 | 0.052 | 0.514 |
| base/em | LOTO no_authority | 0.014 | 0.068 | 0.114 | 0.212 | 0.050 | 0.514 |
| base/em | LOTO no_agreement | 0.010 | 0.070 | 0.126 | 0.220 | 0.047 | 0.514 |
| base/em | LOTO no_op_demand | 0.008 | 0.056 | 0.112 | 0.208 | 0.043 | 0.514 |
| base/em | heldout all | 0.031 | 0.123 | 0.213 | 0.314 | 0.083 | 0.514 |
| base/em | heldout no_cert | 0.018 | 0.086 | 0.174 | 0.261 | 0.062 | 0.514 |
| base/em | heldout lexical_only | 0.023 | 0.114 | 0.175 | 0.279 | 0.068 | 0.514 |
| base/em | heldout cert_only | 0.079 | 0.157 | 0.217 | 0.310 | 0.123 | 0.514 |
| base/em | heldout no_recompute | 0.029 | 0.133 | 0.205 | 0.298 | 0.082 | 0.514 |
| base/em | heldout no_authority | 0.040 | 0.143 | 0.197 | 0.291 | 0.092 | 0.514 |
| base/em | heldout no_agreement | 0.021 | 0.110 | 0.194 | 0.296 | 0.070 | 0.514 |
| base/em | heldout no_op_demand | 0.023 | 0.106 | 0.190 | 0.311 | 0.072 | 0.514 |
| base/em | shuffled labels | 0.012 | 0.078 | 0.138 | 0.208 | 0.045 | 0.514 |
| base/judge | prior | 0.202 | 0.296 | 0.320 | 0.368 | 0.249 | 0.634 |
| base/judge | LOTO all | 0.020 | 0.066 | 0.258 | 0.376 | 0.071 | 0.634 |
| base/judge | LOTO no_cert | 0.044 | 0.104 | 0.250 | 0.362 | 0.097 | 0.634 |
| base/judge | LOTO lexical_only | 0.136 | 0.246 | 0.356 | 0.444 | 0.197 | 0.634 |
| base/judge | LOTO cert_only | 0.054 | 0.136 | 0.194 | 0.290 | 0.100 | 0.634 |
| base/judge | LOTO no_recompute | 0.026 | 0.090 | 0.260 | 0.364 | 0.081 | 0.634 |
| base/judge | LOTO no_authority | 0.048 | 0.096 | 0.286 | 0.414 | 0.103 | 0.634 |
| base/judge | LOTO no_agreement | 0.026 | 0.072 | 0.276 | 0.384 | 0.081 | 0.634 |
| base/judge | LOTO no_op_demand | 0.016 | 0.062 | 0.228 | 0.330 | 0.066 | 0.634 |
| base/judge | heldout all | 0.054 | 0.123 | 0.312 | 0.437 | 0.116 | 0.634 |
| base/judge | heldout no_cert | 0.066 | 0.134 | 0.270 | 0.394 | 0.117 | 0.634 |
| base/judge | heldout lexical_only | 0.155 | 0.292 | 0.383 | 0.458 | 0.220 | 0.634 |
| base/judge | heldout cert_only | 0.059 | 0.150 | 0.205 | 0.322 | 0.109 | 0.634 |
| base/judge | heldout no_recompute | 0.051 | 0.119 | 0.295 | 0.421 | 0.111 | 0.634 |
| base/judge | heldout no_authority | 0.062 | 0.130 | 0.314 | 0.437 | 0.122 | 0.634 |
| base/judge | heldout no_agreement | 0.080 | 0.155 | 0.330 | 0.443 | 0.140 | 0.634 |
| base/judge | heldout no_op_demand | 0.038 | 0.113 | 0.257 | 0.398 | 0.095 | 0.634 |
| base/judge | shuffled labels | 0.110 | 0.188 | 0.268 | 0.386 | 0.156 | 0.634 |
| cap/em | prior | 0.032 | 0.058 | 0.070 | 0.100 | 0.048 | 0.528 |
| cap/em | LOTO all | 0.010 | 0.056 | 0.134 | 0.222 | 0.044 | 0.528 |
| cap/em | LOTO no_cert | 0.004 | 0.050 | 0.106 | 0.190 | 0.035 | 0.528 |
| cap/em | LOTO lexical_only | 0.018 | 0.076 | 0.132 | 0.226 | 0.053 | 0.528 |
| cap/em | LOTO cert_only | 0.052 | 0.136 | 0.192 | 0.296 | 0.097 | 0.528 |
| cap/em | LOTO no_recompute | 0.006 | 0.074 | 0.128 | 0.216 | 0.043 | 0.528 |
| cap/em | LOTO no_authority | 0.006 | 0.068 | 0.110 | 0.210 | 0.039 | 0.528 |
| cap/em | LOTO no_agreement | 0.010 | 0.072 | 0.138 | 0.218 | 0.047 | 0.528 |
| cap/em | LOTO no_op_demand | 0.002 | 0.064 | 0.106 | 0.200 | 0.037 | 0.528 |
| cap/em | heldout all | 0.025 | 0.128 | 0.213 | 0.319 | 0.078 | 0.528 |
| cap/em | heldout no_cert | 0.012 | 0.098 | 0.164 | 0.259 | 0.061 | 0.528 |
| cap/em | heldout lexical_only | 0.030 | 0.114 | 0.174 | 0.280 | 0.075 | 0.528 |
| cap/em | heldout cert_only | 0.076 | 0.168 | 0.227 | 0.316 | 0.124 | 0.528 |
| cap/em | heldout no_recompute | 0.022 | 0.108 | 0.206 | 0.304 | 0.069 | 0.528 |
| cap/em | heldout no_authority | 0.025 | 0.131 | 0.202 | 0.303 | 0.080 | 0.528 |
| cap/em | heldout no_agreement | 0.014 | 0.098 | 0.195 | 0.315 | 0.064 | 0.528 |
| cap/em | heldout no_op_demand | 0.012 | 0.093 | 0.192 | 0.306 | 0.059 | 0.528 |
| cap/em | shuffled labels | 0.016 | 0.042 | 0.074 | 0.178 | 0.039 | 0.528 |
| cap/judge | prior | 0.202 | 0.296 | 0.320 | 0.368 | 0.249 | 0.644 |
| cap/judge | LOTO all | 0.026 | 0.100 | 0.270 | 0.384 | 0.086 | 0.644 |
| cap/judge | LOTO no_cert | 0.036 | 0.116 | 0.246 | 0.360 | 0.093 | 0.644 |
| cap/judge | LOTO lexical_only | 0.134 | 0.256 | 0.352 | 0.446 | 0.197 | 0.644 |
| cap/judge | LOTO cert_only | 0.048 | 0.136 | 0.210 | 0.304 | 0.101 | 0.644 |
| cap/judge | LOTO no_recompute | 0.032 | 0.104 | 0.262 | 0.382 | 0.090 | 0.644 |
| cap/judge | LOTO no_authority | 0.030 | 0.118 | 0.296 | 0.424 | 0.097 | 0.644 |
| cap/judge | LOTO no_agreement | 0.026 | 0.098 | 0.272 | 0.376 | 0.088 | 0.644 |
| cap/judge | LOTO no_op_demand | 0.026 | 0.070 | 0.208 | 0.360 | 0.074 | 0.644 |
| cap/judge | heldout all | 0.043 | 0.148 | 0.311 | 0.449 | 0.113 | 0.644 |
| cap/judge | heldout no_cert | 0.040 | 0.108 | 0.270 | 0.385 | 0.093 | 0.644 |
| cap/judge | heldout lexical_only | 0.154 | 0.292 | 0.384 | 0.460 | 0.219 | 0.644 |
| cap/judge | heldout cert_only | 0.066 | 0.168 | 0.225 | 0.330 | 0.119 | 0.644 |
| cap/judge | heldout no_recompute | 0.058 | 0.161 | 0.320 | 0.450 | 0.127 | 0.644 |
| cap/judge | heldout no_authority | 0.055 | 0.158 | 0.322 | 0.455 | 0.125 | 0.644 |
| cap/judge | heldout no_agreement | 0.043 | 0.150 | 0.319 | 0.454 | 0.117 | 0.644 |
| cap/judge | heldout no_op_demand | 0.029 | 0.111 | 0.255 | 0.409 | 0.089 | 0.644 |
| cap/judge | shuffled labels | 0.136 | 0.212 | 0.260 | 0.320 | 0.176 | 0.644 |
| base/em certshuf | prior | 0.032 | 0.058 | 0.070 | 0.100 | 0.048 | 0.514 |
| base/em certshuf | LOTO cert_shuffled | 0.026 | 0.068 | 0.116 | 0.184 | 0.055 | 0.514 |
| base/em certshuf | LOTO all | 0.018 | 0.074 | 0.132 | 0.218 | 0.053 | 0.514 |
| base/em certshuf | LOTO cert_only | 0.064 | 0.138 | 0.192 | 0.284 | 0.106 | 0.514 |
| base/em certshuf | heldout cert_shuffled | 0.025 | 0.107 | 0.200 | 0.305 | 0.072 | 0.514 |
| base/em certshuf | heldout all | 0.026 | 0.102 | 0.197 | 0.307 | 0.071 | 0.514 |
| base/em certshuf | heldout cert_only | 0.078 | 0.156 | 0.209 | 0.304 | 0.122 | 0.514 |
| base/em certshuf | shuffled labels | 0.006 | 0.022 | 0.056 | 0.106 | 0.021 | 0.514 |
| cap/em certshuf | prior | 0.032 | 0.058 | 0.070 | 0.100 | 0.048 | 0.528 |
| cap/em certshuf | LOTO cert_shuffled | 0.016 | 0.068 | 0.108 | 0.176 | 0.045 | 0.528 |
| cap/em certshuf | LOTO all | 0.010 | 0.074 | 0.134 | 0.224 | 0.046 | 0.528 |
| cap/em certshuf | LOTO cert_only | 0.066 | 0.154 | 0.208 | 0.296 | 0.112 | 0.528 |
| cap/em certshuf | heldout cert_shuffled | 0.020 | 0.117 | 0.214 | 0.315 | 0.077 | 0.528 |
| cap/em certshuf | heldout all | 0.022 | 0.116 | 0.206 | 0.324 | 0.074 | 0.528 |
| cap/em certshuf | heldout cert_only | 0.061 | 0.155 | 0.220 | 0.304 | 0.111 | 0.528 |
| cap/em certshuf | shuffled labels | 0.010 | 0.050 | 0.076 | 0.138 | 0.032 | 0.528 |
| base/em pairwise | prior | 0.032 | 0.058 | 0.070 | 0.100 | 0.048 | 0.514 |
| base/em pairwise | LOTO all | 0.038 | 0.076 | 0.118 | 0.198 | 0.064 | 0.514 |
| base/em pairwise | LOTO cert_only | 0.052 | 0.090 | 0.130 | 0.214 | 0.078 | 0.514 |
| base/em pairwise | heldout all | 0.041 | 0.088 | 0.144 | 0.234 | 0.072 | 0.514 |
| base/em pairwise | heldout cert_only | 0.057 | 0.102 | 0.137 | 0.230 | 0.087 | 0.514 |
| base/em pairwise | shuffled labels | 0.000 | 0.016 | 0.040 | 0.092 | 0.014 | 0.514 |
| cap/em pairwise | prior | 0.032 | 0.058 | 0.070 | 0.100 | 0.048 | 0.528 |
| cap/em pairwise | LOTO all | 0.032 | 0.066 | 0.114 | 0.200 | 0.058 | 0.528 |
| cap/em pairwise | LOTO cert_only | 0.056 | 0.098 | 0.138 | 0.222 | 0.084 | 0.528 |
| cap/em pairwise | heldout all | 0.040 | 0.086 | 0.145 | 0.240 | 0.071 | 0.528 |
| cap/em pairwise | heldout cert_only | 0.061 | 0.104 | 0.142 | 0.234 | 0.092 | 0.528 |
| cap/em pairwise | shuffled labels | 0.004 | 0.030 | 0.046 | 0.074 | 0.018 | 0.528 |

### TSR per type (LOTO, all features)

| run | type | n | r@10 | r@25 | MRR |
|---|---|---|---|---|---|
| base/em | knowledge-update | 78 | 0.090 | 0.295 | 0.036 |
| base/em | multi-session | 133 | 0.150 | 0.323 | 0.065 |
| base/em | single-session-assistant | 56 | 0.018 | 0.054 | 0.026 |
| base/em | single-session-preference | 30 | 0.000 | 0.000 | 0.000 |
| base/em | single-session-user | 70 | 0.357 | 0.400 | 0.122 |
| base/em | temporal-reasoning | 133 | 0.068 | 0.083 | 0.027 |
| base/judge | knowledge-update | 78 | 0.295 | 0.436 | 0.070 |
| base/judge | multi-session | 133 | 0.128 | 0.256 | 0.048 |
| base/judge | single-session-assistant | 56 | 0.179 | 0.286 | 0.050 |
| base/judge | single-session-preference | 30 | 0.400 | 0.533 | 0.072 |
| base/judge | single-session-user | 70 | 0.557 | 0.757 | 0.114 |
| base/judge | temporal-reasoning | 133 | 0.211 | 0.263 | 0.080 |
| cap/em | knowledge-update | 78 | 0.128 | 0.282 | 0.039 |
| cap/em | multi-session | 133 | 0.143 | 0.308 | 0.048 |
| cap/em | single-session-assistant | 56 | 0.018 | 0.036 | 0.026 |
| cap/em | single-session-preference | 30 | 0.000 | 0.000 | 0.000 |
| cap/em | single-session-user | 70 | 0.343 | 0.414 | 0.095 |
| cap/em | temporal-reasoning | 133 | 0.098 | 0.128 | 0.035 |
| cap/judge | knowledge-update | 78 | 0.346 | 0.462 | 0.119 |
| cap/judge | multi-session | 133 | 0.128 | 0.218 | 0.060 |
| cap/judge | single-session-assistant | 56 | 0.143 | 0.339 | 0.052 |
| cap/judge | single-session-preference | 30 | 0.400 | 0.533 | 0.100 |
| cap/judge | single-session-user | 70 | 0.600 | 0.800 | 0.132 |
| cap/judge | temporal-reasoning | 133 | 0.218 | 0.271 | 0.079 |
| base/em certshuf | knowledge-update | 78 | 0.192 | 0.321 | 0.088 |
| base/em certshuf | multi-session | 133 | 0.135 | 0.308 | 0.060 |
| base/em certshuf | single-session-assistant | 56 | 0.018 | 0.054 | 0.027 |
| base/em certshuf | single-session-preference | 30 | 0.000 | 0.000 | 0.000 |
| base/em certshuf | single-session-user | 70 | 0.343 | 0.414 | 0.101 |
| base/em certshuf | temporal-reasoning | 133 | 0.060 | 0.083 | 0.025 |
| cap/em certshuf | knowledge-update | 78 | 0.167 | 0.295 | 0.061 |
| cap/em certshuf | multi-session | 133 | 0.150 | 0.346 | 0.052 |
| cap/em certshuf | single-session-assistant | 56 | 0.018 | 0.054 | 0.027 |
| cap/em certshuf | single-session-preference | 30 | 0.000 | 0.000 | 0.000 |
| cap/em certshuf | single-session-user | 70 | 0.329 | 0.414 | 0.092 |
| cap/em certshuf | temporal-reasoning | 133 | 0.075 | 0.083 | 0.025 |
| base/em pairwise | knowledge-update | 78 | 0.231 | 0.295 | 0.096 |
| base/em pairwise | multi-session | 133 | 0.113 | 0.271 | 0.054 |
| base/em pairwise | single-session-assistant | 56 | 0.018 | 0.054 | 0.025 |
| base/em pairwise | single-session-preference | 30 | 0.000 | 0.000 | 0.000 |
| base/em pairwise | single-session-user | 70 | 0.257 | 0.371 | 0.162 |
| base/em pairwise | temporal-reasoning | 133 | 0.053 | 0.083 | 0.035 |
| cap/em pairwise | knowledge-update | 78 | 0.218 | 0.321 | 0.095 |
| cap/em pairwise | multi-session | 133 | 0.113 | 0.263 | 0.054 |
| cap/em pairwise | single-session-assistant | 56 | 0.018 | 0.054 | 0.024 |
| cap/em pairwise | single-session-preference | 30 | 0.000 | 0.000 | 0.000 |
| cap/em pairwise | single-session-user | 70 | 0.271 | 0.371 | 0.135 |
| cap/em pairwise | temporal-reasoning | 133 | 0.038 | 0.083 | 0.027 |

### Permutation importance (r@10 drop)

| run | feature | r@10 drop |
|---|---|---|
| base/em | authority | +0.0460 |
| base/em | op_demand | +0.0440 |
| base/em | agreement | +0.0280 |
| base/em | form_match | +0.0220 |
| base/em | length | +0.0200 |
| base/em | prior | +0.0180 |
| base/em | sess_spread | +0.0140 |
| base/em | view_numeric | +0.0140 |
| base/em | view_temporal | -0.0280 |
| base/em | terms_norm | -0.0140 |
| base/em | recency | -0.0100 |

### Calibration (top score deciles)

| run | decile | n | top-1 precision | base rate | ratio |
|---|---|---|---|---|---|
| base/em | 8 | 23 | 0.087 | 0.609 | 0.14 |
| base/em | 9 | 75 | 0.000 | 0.600 | 0.00 |
| base/em | 10 | 56 | 0.000 | 0.536 | 0.00 |

### CAP per type

| type | n | base em | cap em | cap-only em | base judge | cap judge | cap-only judge |
|---|---|---|---|---|---|---|---|
| single-session-user | 70 | 0.600 | 0.600 | 0.000 | 0.843 | 0.886 | 0.043 |
| multi-session | 133 | 0.564 | 0.571 | 0.008 | 0.602 | 0.609 | 0.008 |
| knowledge-update | 78 | 0.577 | 0.577 | 0.000 | 0.846 | 0.859 | 0.013 |
| single-session-preference | 30 | 0.000 | 0.000 | 0.000 | 0.633 | 0.633 | 0.000 |
| temporal-reasoning | 133 | 0.481 | 0.526 | 0.045 | 0.429 | 0.429 | 0.000 |
| single-session-assistant | 56 | 0.554 | 0.554 | 0.000 | 0.643 | 0.643 | 0.000 |

### CAP certificate health

program candidates: 77, positive em 9, judge 21
recompute ok: 1.000; mean view agreement: 2.05
CAP-only emission ops: interval_extent_days 4, interval_extent_weeks 2, latest_diff_money 1
residual kinds: mixed_authority 47, date_from_session 14, cross_session 11, no_support 5, mixed_unit 1
