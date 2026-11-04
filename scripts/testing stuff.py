import torch
from envs.consts import RESULTS_ROOT

dictionary = torch.load(RESULTS_ROOT / "baseline/results_2026-10-28.pt")
print("All results:")
print(dictionary)

print("\nConfusion Matrix for the first seed:")
# in the list of results look at index 0 and get that run's confusion matrix
print(dictionary["results"][0]["confusion_matrix"])
