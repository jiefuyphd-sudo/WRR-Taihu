import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import os


class TemporalConvLayer(nn.Module):
    """Temporal Convolutional Layer"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1, dropout=0.2):
        super(TemporalConvLayer, self).__init__()

        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(1, kernel_size),
            stride=(1, stride),
            dilation=(1, dilation),
            padding=(0, (kernel_size - 1) * dilation // 2)
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, nodes, features, time_steps)
        x = x.permute(0, 2, 1, 3)  # (batch, features, nodes, time_steps)
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = x.permute(0, 2, 1, 3)  # (batch, nodes, features, time_steps)
        return x


class SpatialConvLayer(nn.Module):
    """Spatial Convolutional Layer"""

    def __init__(self, in_channels, out_channels, dropout=0.2):
        super(SpatialConvLayer, self).__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        # x: (batch, nodes, features, time_steps)
        # adj: (nodes, nodes)
        batch_size, num_nodes, num_features, time_steps = x.shape

        # Reshape to (batch * time_steps, nodes, features)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.view(batch_size * time_steps, num_nodes, num_features)

        # Support batched adjacency matrix multiplication
        if adj.dim() == 2:
            adj_expanded = adj.unsqueeze(0).expand(x.shape[0], -1, -1)
        elif adj.dim() == 3:
            # Extract single adjacency matrix if batch dimension is present
            adj_single = adj[0]
            adj_expanded = adj_single.unsqueeze(0).expand(x.shape[0], -1, -1)
        else:
            raise ValueError(f'Unexpected adj shape: {adj.shape}')

        x = torch.bmm(adj_expanded, x)  # (batch * time_steps, nodes, features)

        # Reshape back to (batch, time_steps, nodes, num_features)
        x = x.view(batch_size, time_steps, num_nodes, num_features)
        x = x.permute(0, 2, 3, 1).contiguous()  # (batch, nodes, features, time_steps)

        # Adjust shape before 1x1 convolution
        x = x.permute(0, 2, 1, 3)
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = x.permute(0, 2, 1, 3)  # (batch, nodes, features, time_steps)
        return x


class STGCNBlock(nn.Module):
    """STGCN Block"""

    def __init__(self, in_channels, out_channels, kernel_size=3, dropout=0.2):
        super(STGCNBlock, self).__init__()

        self.temporal_conv1 = TemporalConvLayer(in_channels, out_channels, kernel_size, dropout=dropout)
        self.spatial_conv = SpatialConvLayer(out_channels, out_channels, dropout=dropout)
        self.temporal_conv2 = TemporalConvLayer(out_channels, out_channels, kernel_size, dropout=dropout)
        self.residual = nn.Conv2d(in_channels, out_channels,
                                  kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, adj):
        x_t = self.temporal_conv1(x)
        x_s = self.spatial_conv(x_t, adj)
        x_out = self.temporal_conv2(x_s)

        # Residual connection
        if isinstance(self.residual, nn.Identity):
            x_res = x
        else:
            x_res = x.permute(0, 2, 1, 3)
            x_res = self.residual(x_res)
            x_res = x_res.permute(0, 2, 1, 3)

        x_out = x_out + x_res
        return x_out


class STGCNGenerator(nn.Module):
    """Enhanced STGCN Generator"""

    def __init__(self, num_nodes, num_features, hidden_dim=128, latent_dim=200,
                 sequence_length=12, num_layers=4, dropout=0.2, prediction_horizon=1):
        super(STGCNGenerator, self).__init__()
        self.num_nodes = num_nodes
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon

        self.noise_projection = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        )

        self.condition_embedding = nn.Sequential(
            nn.Conv2d(self.num_features, self.hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=1)
        )

        self.stgcn_layers = nn.ModuleList()

        # Dynamically generate layer_dims to match num_layers
        layer_dims = []
        for i in range(num_layers):
            if i == 0:
                layer_dims.append(hidden_dim)
            elif i == num_layers - 1:
                layer_dims.append(num_features)
            else:
                layer_dims.append(hidden_dim)

        for i in range(num_layers):
            if i == 0:
                self.stgcn_layers.append(STGCNBlock(hidden_dim, layer_dims[i], dropout=dropout))
            else:
                self.stgcn_layers.append(STGCNBlock(layer_dims[i - 1], layer_dims[i], dropout=dropout))

        # Residual connections handling varying channel dimensions
        self.residual_layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                self.residual_layers.append(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1))
            elif i < num_layers - 1:
                self.residual_layers.append(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1))
            else:
                self.residual_layers.append(nn.Identity())

        self.output_conv = nn.Sequential(
            nn.Conv2d(num_features, num_features * 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(num_features * 2, num_features, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(num_features, num_features, kernel_size=(1, self.sequence_length))
        )

        # No activation function to keep output closer to real data
        self.output_activation = nn.Identity()

    def forward(self, noise, condition, adj):
        batch_size = noise.size(0)

        noise_embed = self.noise_projection(noise)
        noise_embed = noise_embed.unsqueeze(-1).unsqueeze(-1)
        noise_embed = noise_embed.expand(-1, -1, self.num_nodes, self.sequence_length)
        noise_embed = noise_embed.permute(0, 2, 1, 3)

        condition = condition.permute(0, 2, 1, 3)
        condition = torch.clamp(condition, -5, 5)
        condition_embed = self.condition_embedding(condition)
        condition_embed = condition_embed.permute(0, 2, 1, 3)

        # Fuse noise and condition
        x = noise_embed + condition_embed

        for i, stgcn_layer in enumerate(self.stgcn_layers):
            if i < len(self.stgcn_layers) - 1:
                residual = x
                if not isinstance(self.residual_layers[i], nn.Identity):
                    residual = residual.permute(0, 2, 1, 3)
                    residual = self.residual_layers[i](residual)
                    residual = residual.permute(0, 2, 1, 3)

            x = stgcn_layer(x, adj)

            if i < len(self.stgcn_layers) - 1:
                x = x + residual

        x = x.permute(0, 2, 1, 3)
        x = self.output_conv(x)
        x = x.permute(0, 2, 1, 3)
        x = self.output_activation(x)
        return x


class STGCNDiscriminator(nn.Module):
    """Enhanced STGCN Discriminator"""

    def __init__(self, num_nodes, num_features, hidden_dim=128, sequence_length=12,
                 num_layers=4, dropout=0.2, prediction_horizon=1):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.condition_embedding = nn.Sequential(
            nn.Conv2d(num_features, hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        )

        self.stgcn_layers = nn.ModuleList()
        layer_dims = []
        for i in range(num_layers):
            if i == 0:
                layer_dims.append(hidden_dim)
            else:
                layer_dims.append(hidden_dim)

        for i in range(num_layers):
            if i == 0:
                self.stgcn_layers.append(STGCNBlock(num_features, layer_dims[i], dropout=dropout))
            else:
                self.stgcn_layers.append(STGCNBlock(layer_dims[i - 1], layer_dims[i], dropout=dropout))

        self.residual_layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                self.residual_layers.append(nn.Conv2d(num_features, hidden_dim, kernel_size=1))
            elif i < num_layers - 1:
                self.residual_layers.append(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1))
            else:
                self.residual_layers.append(nn.Identity())

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x, condition, adj):
        batch_size = x.size(0)

        condition = condition.permute(0, 2, 1, 3)
        condition = torch.clamp(condition, -5, 5)
        condition_embed = self.condition_embedding(condition)
        condition_embed = condition_embed.permute(0, 2, 1, 3)

        for i, stgcn_layer in enumerate(self.stgcn_layers):
            if i < len(self.stgcn_layers) - 1:
                residual = x
                if not isinstance(self.residual_layers[i], nn.Identity):
                    residual = residual.permute(0, 2, 1, 3)
                    residual = self.residual_layers[i](residual)
                    residual = residual.permute(0, 2, 1, 3)

            x = stgcn_layer(x, adj)

            if i < len(self.stgcn_layers) - 1:
                x = x + residual

        # Add condition information
        x = x + condition_embed

        x = x.permute(0, 2, 1, 3)
        x = self.global_pool(x)
        x = x.squeeze(-1).squeeze(-1)
        x = self.classifier(x)
        # Return raw logits; BCEWithLogitsLoss applies the sigmoid internally,
        # and the gradient penalty operates on the unbounded critic output.
        return x


def create_models(num_nodes, num_features, config):
    prediction_horizon = config.get('prediction_horizon', 1)

    generator = STGCNGenerator(
        num_nodes=num_nodes,
        num_features=num_features,
        hidden_dim=config.get('hidden_dim', 128),
        latent_dim=config.get('latent_dim', 200),
        sequence_length=config.get('sequence_length', 12),
        num_layers=config.get('num_layers', 4),
        dropout=config.get('dropout', 0.2),
        prediction_horizon=prediction_horizon
    )

    discriminator = STGCNDiscriminator(
        num_nodes=num_nodes,
        num_features=num_features,
        hidden_dim=config.get('hidden_dim', 128),
        sequence_length=config.get('sequence_length', 12),
        num_layers=config.get('num_layers', 4),
        dropout=config.get('dropout', 0.2),
        prediction_horizon=prediction_horizon
    )

    print("Models created successfully.")

    return generator, discriminator