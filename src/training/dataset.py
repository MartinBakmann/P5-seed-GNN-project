from torch_geometric.datasets import Planetoid

# maybe make static class interface with a lookup table, so we can just call loader.load(name), instead of a specific function?
def load_planetoid(root, dataset):
    Dataset = Planetoid(root, dataset)
    Data = Dataset[0]
    return Dataset, Data
