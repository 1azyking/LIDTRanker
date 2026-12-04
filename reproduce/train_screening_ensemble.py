"""Train the manuscript's 100-member screening model from the frozen pair table."""
import argparse
from pathlib import Path

from lidtranker.train import train_ensemble
from lidtranker.utils import setup_logger

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
model_path = args.output / "models"
model_path.mkdir()
setup_logger(str(args.output / "train.log"))
data = args.archive / "datasets" / "sulfide"
train_ensemble(
    str(data / "pairs_strong.csv"), str(data / "eg_mp.csv"),
    test_size=0.1, valid_size=0.1, num_models=100, random_seed=42,
    hidden_dims=[64], dropout=0.469352385661668, noise_std=0.00513631553405453,
    lr=0.000794769694300506, max_lr=0.000794769694300506 * 2.67735506364558,
    weight_decay=1.05896015173966e-06, grad_clip=2.63764394624505,
    margin=0.23319468163917, model_path=str(model_path),
    use_weight_norm=True, use_onecycle=True, weight_type="confidence",
    threshold=0.8, scaler=None,
    test_mat_ids=[1, 2, 6, 18, 22, 26, 29, 33, 35, 55, 56, 67, 75, 89, 126, 131, 144, 146, 185, 187],
    independent_test=True, drop_tie=True,
)
