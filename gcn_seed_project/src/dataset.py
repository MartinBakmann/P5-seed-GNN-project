from torch_geometric.datasets import Planetoid
from .config import DATASET_NAME

def load_cora(root):
    Dataset = Planetoid(root, DATASET_NAME)
    Data = Dataset[0]
    return Dataset, Data