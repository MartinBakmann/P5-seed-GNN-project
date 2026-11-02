import torch
import torch.nn as nn

from torch_geometric.nn import GCNConv

class GCN(nn.Module):

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float,
        layers: int,
    ):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        layers_list = []

        layers_list.append(GCNConv(in_channels, hidden_channels))
        for layer in range(layers - 2):
            layers_list.append(GCNConv(hidden_channels, hidden_channels))
        layers_list.append(GCNConv(hidden_channels, out_channels))

        self.layers = nn.ModuleList(layers_list)

        # Old:
        # self.first_GCNConv = GCNConv(in_channels, hidden_channels)
        # self.dropout = nn.Dropout(dropout)
        # self.second_GCNConv = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        for i in range(len(self.layers) - 1):
            x = self.layers[i](x, edge_index)
            x = torch.relu(x)
            x = self.dropout(x)

        x = self.layers[-1](x, edge_index)

        # Old:
        # x = self.first_GCNConv(x, edge_index)
        # x = torch.relu(x)
        # x = self.dropout(x)
        # x = self.second_GCNConv(x, edge_index)
        return x
