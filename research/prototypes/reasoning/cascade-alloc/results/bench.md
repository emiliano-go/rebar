B1 allocation policy vs exact DP (300 random instances, m=2-5, n=4-10, budget 1-6, heterogeneous costs)
  policy          mean_gap   mean_ratio(opt>0.1)  exact/300
  greedy_density    0.0470              0.8697   212
  greedy_gain       0.0563              0.8928   220
  uniform           0.4681             -0.0846    80
  best_single       0.6062             -0.4010    72
B2a unit costs, separable (Lean theorem greedy_optimal_unit): mean 1.000000 min 1.000000 exact 300/300
B2b unit costs, general: mean ratio 0.9941 min 0.0952; no allocatable certificate (optimal bound < 0) in 72/300 instances
B3 stop rule (submodularity): extensions checked 18160, Lagrangian violations 0
B4 union-bound slack (exact - certified), by m, non-vacuous trials only:
  m=1 mean 0.0000 worst 0.0000 non-vacuous 100/100
  m=2 mean 0.0576 worst 0.2281 non-vacuous 83/100
  m=3 mean 0.0852 worst 0.2499 non-vacuous 58/100
  m=4 mean 0.1377 worst 0.2921 non-vacuous 38/100
  m=5 mean 0.1451 worst 0.2986 non-vacuous 26/100
  m=6 mean 0.1810 worst 0.2904 non-vacuous 16/100
B5 saved LME rows (120 labelled cases, target = EM correctness)
  first=local judge: a,b,c,d = 13,1,30,0  admit=true  OR=0.000  P(admit)=0.648
  first=indep judge: a,b,c,d = 13,16,30,0  admit=true  OR=0.000  P(admit)=1.000
  ad-bc local = -30  (positive dependence => LP underestimates)
  ad-bc indep = -480
