import torch
import torch.nn as nn

from torch_geometric.nn import GCNConv

class GCN(nn.Module):

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        dropout
    ):
        super().__init__()

        self.first_GCNConv = GCNConv(in_channels, hidden_channels)
        self.dropout = nn.Dropout(dropout)
        self.second_GCNConv = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.first_GCNConv(x, edge_index)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.second_GCNConv(x, edge_index)
        return x
