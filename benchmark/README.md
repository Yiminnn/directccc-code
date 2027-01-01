# Simulation benchmarks

Run `python benchmark/summarize.py > summary.csv` from the repository root. The script reads the archived replicate metrics in `replicates.csv` and summarizes the neutral ranking rule. It does not refit the comparators or require tissue files.

## Input columns

| Column | Meaning |
|---|---|
| set | Simulation design, listed below |
| rep | Replicate identifier within the design |
| beta | Injected effect strength, with zero denoting the null |
| method | Scoring method. PM is DirectCCC with projected exposure and model variance. OM is the original offset score. The local regression comparator is local_glm. |
| rule | Under neutral ranking, missing signed scores receive zero and missing unsigned scores rank last. The frozen rule ranks unscored candidates last and retains original zero scores. |
| ap | Average precision for the injected associations |
| dir_acc | Fraction of injected associations ranked above the reverse direction, with half credit for ties |
| prevalence | Fraction of eligible candidates with an injection |
| scored | Fraction with finite scores after applying the ranking rule |
| n_injected | Number of injected associations |
| universe | Number of eligible directed candidates |

## Designs

| Set | Design |
|---|---|
| c_pois_ovarian | Poisson contact simulation on ovarian geometry |
| c_nb_ovarian and c_nb_breast | Negative binomial simulations on ovarian and breast geometry |
| e_pois_breast and e_pois_breastfine | Poisson simulations on breast geometry with two cell label resolutions |
| two_sided | Two-sided ranking sensitivity analysis |

## Summary

The AP columns average replicates separately for each effect strength. Direction accuracy is evaluated at beta = 1. For each comparison, the script subtracts the comparator AP from the projected DirectCCC AP at each positive beta and averages those differences within complete replicate pairs. The interval endpoints are the 2.5th and 97.5th percentiles of 10,000 whole-replicate bootstrap means using NumPy seed 0. Counts refer to available replicates for each estimate. Comparisons of PM with itself give zero by construction.
