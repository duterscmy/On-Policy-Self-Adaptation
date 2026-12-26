# Bernoulli OPD fixed probe — seed 5678

## Independently generated behavior

| checkpoint | accuracy | mean tokens | truncated | chosen p | EOS p (last 128) |
|---|---:|---:|---:|---:|---:|
| base | 0.125000 | 5137.400000 | 7 | 0.942864 | 0.007149 |
| step39 | 0.366667 | 20867.316667 | 39 | 0.853483 | 0.005144 |
| step199 | 0.333333 | 9810.083333 | 1 | 0.829433 | 0.007361 |

## Step-39 fixed trajectories rescored by every checkpoint

| scorer | chosen log p | chosen p | teacher − student log p | EOS q1 | EOS q4 | EOS last 128 |
|---|---:|---:|---:|---:|---:|---:|
| base | -0.222844 | 0.875673 | -0.287361 | 0.000000 | 0.000454 | 0.005978 |
| step39 | -0.229100 | 0.853483 | -0.281105 | 0.000000 | 0.000369 | 0.005144 |
| step199 | -0.256162 | 0.850415 | -0.254043 | 0.000000 | 0.000364 | 0.005036 |

Full marker-frequency and marker-token statistics are in `summary.json`.
