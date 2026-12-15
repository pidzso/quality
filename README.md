# Quality Inference in Federated Learning with Secure Aggregation

Code for the quality inference experiments: with secure aggregation the server sees only the aggregated update of each round, yet by comparing rounds it can infer the relative quality of the individual participants' data and spot misbehaving ones. The federated training simulates honest, noisy, free-riding and attacking participants under several aggregation rules; the analysis scripts score and rank the participants from the per-round results.

The federated learning part builds on [Federated-Learning-PyTorch](https://github.com/AshwinRJ/Federated-Learning-PyTorch) by Ashwin R Jadhav (MIT licence).

## Contents

| Path | What it is |
|---|---|
| `federated_main.py` | Runs one federated training and saves the per-round results under `../save/`, one level above the folder it is run from. |
| `options.py` | All command-line options and their defaults. |
| `models.py`, `update.py`, `sampling.py`, `utils.py` | Models (MLP, CNN), local training, data split among the participants, dataset loading and aggregation helpers. |
| `q_inf.py` | Quality inference from the saved results: grouping of participants, per-round scoring, detection of deviating participants, statistical tests. |
| `test.py` | Analysis and figures: accuracy, weight and score changes, orderings and distances between participants. |

## Requirements

Python 3 with the packages in `requirements.txt` (`pip install -r requirements.txt`). MNIST and CIFAR-10 are downloaded by torchvision on first use, into `../data/`.

## Running

```
python federated_main.py --dataset mnist --model cnn --num_users 5 --epochs 10 --noise_type linear --noise_size 0.5 --aggregate avg
```

The main options (see `options.py` for the rest):

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | `mnist` | `mnist` or `cifar` |
| `--model` | `mlp` | `mlp` or `cnn` |
| `--num_users` | 5 | number of participants |
| `--frac` | 1 | fraction of participants selected per round |
| `--epochs` | 10 | number of training rounds |
| `--noise_type` | `no` | `no`, `linear`, a number of noisy participants, `freeride` or `attack` |
| `--noise_size` | 0 | noise level; for `freeride` and `attack`, the number of cheating participants |
| `--aggregate` | `avg` | `avg` or `tm` (trimmed mean) |
| `--robustness` | 0 | number of attackers the robust aggregation resists |
| `--r_check` | 2 | round in which the contributions are measured |
| `--anon_set` | 1 | size of the groups tested together |

## Related publications

- Balázs Pejó, Gergely Biczók: "Quality Inference in Federated Learning with Secure Aggregation", IEEE Transactions on Big Data, 2023.
- Balázs Pejó, Gergely Biczók, Gergely Ács: "Measuring Contributions in Privacy-Preserving Federated Learning", ERCIM News 126, 2021.

## Licence

MIT, see `LICENSE`.
