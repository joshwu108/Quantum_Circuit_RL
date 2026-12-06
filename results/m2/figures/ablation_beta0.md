| cell          | method    |   eval_success_rate |   train_success_rate |   q0_max_final |   mean_is_weight |
|:--------------|:----------|--------------------:|---------------------:|---------------:|-----------------:|
| lr0.001_ep50  | uniform   |               0.580 |                0.087 |         33.593 |            1.000 |
| lr0.001_ep50  | per_beta0 |               0.630 |                0.084 |         46.579 |            1.000 |
| lr0.001_ep50  | per       |               0.570 |                0.080 |         31.052 |            0.004 |
| lr0.001_ep100 | uniform   |               0.950 |                0.188 |         80.695 |            1.000 |
| lr0.001_ep100 | per_beta0 |               0.930 |                0.187 |         82.089 |            1.000 |
| lr0.001_ep100 | per       |               0.900 |                0.182 |         72.002 |            0.001 |
| lr0.1_ep100   | uniform   |               0.100 |                0.078 |          7.456 |            1.000 |
| lr0.1_ep100   | per_beta0 |               0.440 |                0.111 |         33.649 |            1.000 |
| lr0.1_ep100   | per       |               0.570 |                0.129 |         27.546 |            0.001 |

| cell          | control   | metric                | label                                          |   per_beta0_mean |   control_mean |   diff |   ci_lo |   ci_hi |   n_pairs |   p_mcnemar |
|:--------------|:----------|:----------------------|:-----------------------------------------------|-----------------:|---------------:|-------:|--------:|--------:|----------:|------------:|
| lr0.001_ep50  | uniform   | eval_success          | Greedy eval success (fraction)                 |            0.630 |          0.580 |  0.050 |  -0.020 |   0.130 |       100 |       0.302 |
| lr0.001_ep50  | uniform   | train_success_rate    | Training success rate                          |            0.084 |          0.087 | -0.003 |  -0.011 |   0.004 |       100 |     nan     |
| lr0.001_ep50  | uniform   | first_success_episode | Episodes to first success (censored at budget) |           23.340 |         23.130 |  0.210 |  -1.590 |   1.980 |       100 |     nan     |
| lr0.001_ep50  | uniform   | q0_max_final          | max_a Q(S0,a), last 10 episodes (optimum 95)   |           46.579 |         33.593 | 12.986 |   8.016 |  18.319 |       100 |     nan     |
| lr0.001_ep50  | per       | eval_success          | Greedy eval success (fraction)                 |            0.630 |          0.570 |  0.060 |  -0.020 |   0.140 |       100 |       0.238 |
| lr0.001_ep50  | per       | train_success_rate    | Training success rate                          |            0.084 |          0.080 |  0.004 |  -0.003 |   0.012 |       100 |     nan     |
| lr0.001_ep50  | per       | first_success_episode | Episodes to first success (censored at budget) |           23.340 |         24.200 | -0.860 |  -2.690 |   1.020 |       100 |     nan     |
| lr0.001_ep50  | per       | q0_max_final          | max_a Q(S0,a), last 10 episodes (optimum 95)   |           46.579 |         31.052 | 15.527 |   9.961 |  21.138 |       100 |     nan     |
| lr0.001_ep100 | uniform   | eval_success          | Greedy eval success (fraction)                 |            0.930 |          0.950 | -0.020 |  -0.070 |   0.030 |       100 |       0.688 |
| lr0.001_ep100 | uniform   | train_success_rate    | Training success rate                          |            0.187 |          0.188 | -0.001 |  -0.013 |   0.009 |       100 |     nan     |
| lr0.001_ep100 | uniform   | first_success_episode | Episodes to first success (censored at budget) |           27.470 |         26.570 |  0.900 |  -2.380 |   4.330 |       100 |     nan     |
| lr0.001_ep100 | uniform   | q0_max_final          | max_a Q(S0,a), last 10 episodes (optimum 95)   |           82.089 |         80.695 |  1.394 |  -4.151 |   7.015 |       100 |     nan     |
| lr0.001_ep100 | per       | eval_success          | Greedy eval success (fraction)                 |            0.930 |          0.900 |  0.030 |  -0.030 |   0.090 |       100 |       0.508 |
| lr0.001_ep100 | per       | train_success_rate    | Training success rate                          |            0.187 |          0.182 |  0.005 |  -0.009 |   0.019 |       100 |     nan     |
| lr0.001_ep100 | per       | first_success_episode | Episodes to first success (censored at budget) |           27.470 |         28.190 | -0.720 |  -5.070 |   3.720 |       100 |     nan     |
| lr0.001_ep100 | per       | q0_max_final          | max_a Q(S0,a), last 10 episodes (optimum 95)   |           82.089 |         72.002 | 10.087 |   3.937 |  16.034 |       100 |     nan     |
| lr0.1_ep100   | uniform   | eval_success          | Greedy eval success (fraction)                 |            0.440 |          0.100 |  0.340 |   0.230 |   0.450 |       100 |       0.000 |
| lr0.1_ep100   | uniform   | train_success_rate    | Training success rate                          |            0.111 |          0.078 |  0.033 |   0.018 |   0.050 |       100 |     nan     |
| lr0.1_ep100   | uniform   | first_success_episode | Episodes to first success (censored at budget) |           26.530 |         25.570 |  0.960 |  -2.980 |   5.100 |       100 |     nan     |
| lr0.1_ep100   | uniform   | q0_max_final          | max_a Q(S0,a), last 10 episodes (optimum 95)   |           33.649 |          7.456 | 26.194 |  20.873 |  31.833 |       100 |     nan     |
| lr0.1_ep100   | per       | eval_success          | Greedy eval success (fraction)                 |            0.440 |          0.570 | -0.130 |  -0.270 |   0.010 |       100 |       0.092 |
| lr0.1_ep100   | per       | train_success_rate    | Training success rate                          |            0.111 |          0.129 | -0.017 |  -0.036 |   0.002 |       100 |     nan     |
| lr0.1_ep100   | per       | first_success_episode | Episodes to first success (censored at budget) |           26.530 |         27.610 | -1.080 |  -6.060 |   3.830 |       100 |     nan     |
| lr0.1_ep100   | per       | q0_max_final          | max_a Q(S0,a), last 10 episodes (optimum 95)   |           33.649 |         27.546 |  6.103 |  -3.028 |  14.433 |       100 |     nan     |