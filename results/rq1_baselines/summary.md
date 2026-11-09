## rq1_baselines

Runs per variant: 30. Score = mean reward of the best-validated individual on 100 fresh terrains.

| Variant | Runs | Mean ± std | Median | Min | Max | Success rate | Episodes to solve | Mean time |
|---|---|---|---|---|---|---|---|---|
| Genetic Algorithm | 30 | 156.9 ± 117.2 | 211.2 | -61.0 | 272.8 | 53% | 8519 | 376 s |
| Hill Climbing | 30 | -14.6 ± 93.6 | -31.1 | -158.3 | 178.1 | 0% | – | 254 s |
| Random Search | 30 | -64.7 ± 30.0 | -65.9 | -129.1 | 27.3 | 0% | – | 169 s |

Kruskal–Wallis across variants: H = 44.89, p = 1.789e-10.

Pairwise Mann–Whitney U (two-sided, Holm-corrected):

| A | B | U | p (Holm) | Cliff's δ | Verdict |
|---|---|---|---|---|---|
| Genetic Algorithm | Hill Climbing | 781 | 0.0000 | +0.74 | Genetic Algorithm better (large) |
| Genetic Algorithm | Random Search | 876 | 0.0000 | +0.95 | Genetic Algorithm better (large) |
| Hill Climbing | Random Search | 575 | 0.0657 | +0.28 | no significant difference |
