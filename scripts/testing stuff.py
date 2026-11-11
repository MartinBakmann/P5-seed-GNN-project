import torch
from envs.consts import RESULTS_ROOT

dictionary = torch.load(RESULTS_ROOT / "baseline/results_2026-11-05.pt")
print(f"{dictionary["hyperparameters"]}\n")
print(dictionary["results"][0]["model"])

