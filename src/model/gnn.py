import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, TransformerConv, GATConv


class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads=-1):
        super(GCN, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()
        self.dropout = dropout

        if num_layers <= 1:
            self.convs.append(GCNConv(in_channels, out_channels))
        else:
            self.convs.append(GCNConv(in_channels, hidden_channels))
            self.norms.append(torch.nn.LayerNorm(hidden_channels))
            for _ in range(num_layers - 2):
                self.convs.append(GCNConv(hidden_channels, hidden_channels))
                self.norms.append(torch.nn.LayerNorm(hidden_channels))
            self.convs.append(GCNConv(hidden_channels, out_channels))

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for norm in self.norms:
            norm.reset_parameters()

    def forward(self, x, adj_t, edge_attr):
        for i, conv in enumerate(self.convs[:-1]):
            h = conv(x, adj_t)
            h = self.norms[i](h)
            h = F.gelu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = x + h if x.shape == h.shape else h
        x = self.convs[-1](x, adj_t)
        return x, edge_attr


class GraphTransformer(torch.nn.Module):
    """
    Edge-aware Graph Transformer with LayerNorm and Residual Connections.
    Uses LayerNorm instead of BatchNorm1d so single-node graphs and small batch sizes
    remain completely stable without training crashes or noisy batch statistics.
    """
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads=4):
        super(GraphTransformer, self).__init__()
        num_heads = max(1, num_heads)
        if hidden_channels % num_heads != 0 or out_channels % num_heads != 0:
            raise ValueError(
                f"hidden_channels ({hidden_channels}) and out_channels ({out_channels}) "
                f"must be divisible by num_heads ({num_heads})."
            )

        self.convs = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()
        self.dropout = dropout

        if num_layers <= 1:
            self.convs.append(
                TransformerConv(
                    in_channels=in_channels,
                    out_channels=out_channels // num_heads,
                    heads=num_heads,
                    edge_dim=in_channels,
                    dropout=dropout,
                )
            )
        else:
            self.convs.append(
                TransformerConv(
                    in_channels=in_channels,
                    out_channels=hidden_channels // num_heads,
                    heads=num_heads,
                    edge_dim=in_channels,
                    dropout=dropout,
                )
            )
            self.norms.append(torch.nn.LayerNorm(hidden_channels))
            for _ in range(num_layers - 2):
                self.convs.append(
                    TransformerConv(
                        in_channels=hidden_channels,
                        out_channels=hidden_channels // num_heads,
                        heads=num_heads,
                        edge_dim=in_channels,
                        dropout=dropout,
                    )
                )
                self.norms.append(torch.nn.LayerNorm(hidden_channels))
            self.convs.append(
                TransformerConv(
                    in_channels=hidden_channels,
                    out_channels=out_channels // num_heads,
                    heads=num_heads,
                    edge_dim=in_channels,
                    dropout=dropout,
                )
            )

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for norm in self.norms:
            norm.reset_parameters()

    def forward(self, x, adj_t, edge_attr):
        for i, conv in enumerate(self.convs[:-1]):
            h = conv(x, edge_index=adj_t, edge_attr=edge_attr)
            h = self.norms[i](h)
            h = F.gelu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = x + h if x.shape == h.shape else h
        h_last = self.convs[-1](x, edge_index=adj_t, edge_attr=edge_attr)
        x = x + h_last if x.shape == h_last.shape else h_last
        return x, edge_attr


class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, num_heads=4):
        super(GAT, self).__init__()
        num_heads = max(1, num_heads)
        self.convs = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()
        self.dropout = dropout

        if num_layers <= 1:
            self.convs.append(
                GATConv(in_channels, out_channels, heads=num_heads, concat=False, edge_dim=in_channels, dropout=dropout)
            )
        else:
            self.convs.append(
                GATConv(in_channels, hidden_channels, heads=num_heads, concat=False, edge_dim=in_channels, dropout=dropout)
            )
            self.norms.append(torch.nn.LayerNorm(hidden_channels))
            for _ in range(num_layers - 2):
                self.convs.append(
                    GATConv(hidden_channels, hidden_channels, heads=num_heads, concat=False, edge_dim=in_channels, dropout=dropout)
                )
                self.norms.append(torch.nn.LayerNorm(hidden_channels))
            self.convs.append(
                GATConv(hidden_channels, out_channels, heads=num_heads, concat=False, edge_dim=in_channels, dropout=dropout)
            )

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for norm in self.norms:
            norm.reset_parameters()

    def forward(self, x, edge_index, edge_attr):
        for i, conv in enumerate(self.convs[:-1]):
            h = conv(x, edge_index=edge_index, edge_attr=edge_attr)
            h = self.norms[i](h)
            h = F.gelu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = x + h if x.shape == h.shape else h
        x = self.convs[-1](x, edge_index=edge_index, edge_attr=edge_attr)
        return x, edge_attr


load_gnn_model = {
    'gcn': GCN,
    'gat': GAT,
    'gt': GraphTransformer,
}
