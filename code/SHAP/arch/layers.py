import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


class Align(nn.Module):
    """
    Channel alignment layer for residual connections to match input and output channels.
    Uses a 1x1 convolution instead of zero-padding for better learnability.
    """

    def __init__(self, c_in, c_out):
        super(Align, self).__init__()
        self.c_in = c_in
        self.c_out = c_out
        if c_in != c_out:
            self.align_conv = nn.Conv2d(c_in, c_out, kernel_size=1)
        else:
            self.align_conv = None

    def forward(self, x):
        if self.align_conv is not None:
            return self.align_conv(x)
        return x


class CausalConv2d(nn.Conv2d):
    """
    Causal convolution layer ensuring the model only observes past steps, not future ones.
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, enable_padding=False, dilation=1, groups=1,
                 bias=True):
        kernel_size = nn.modules.utils._pair(kernel_size)
        stride = nn.modules.utils._pair(stride)
        dilation = nn.modules.utils._pair(dilation)

        if enable_padding:
            self.__padding = [int((kernel_size[i] - 1) * dilation[i]) for i in range(len(kernel_size))]
        else:
            self.__padding = 0

        self.left_padding = nn.modules.utils._pair(self.__padding)
        super(CausalConv2d, self).__init__(in_channels, out_channels, kernel_size, stride=stride, padding=0,
                                           dilation=dilation, groups=groups, bias=bias)

    def forward(self, input):
        # Pad only on the left side of the time dimension to maintain causality
        if self.__padding != 0:
            input = F.pad(input, (self.left_padding[1], 0, self.left_padding[0], 0))
        result = super(CausalConv2d, self).forward(input)
        return result


class TemporalConvLayer(nn.Module):
    """
    Gated Temporal Convolution Layer (GLU)
    Structure: Align -> CausalConv2d -> Split -> Sigmoid -> Multiply
    """

    #        |--------------------------------| * Residual Connection *
    #        |                                |
    #        |    |--->--- CasualConv2d ----- + -------|
    # -------|----|                                   ⊙ ------>
    #             |--->--- CasualConv2d --- Sigmoid ---|

    def __init__(self, Kt, c_in, c_out, n_vertex, act_func):
        super(TemporalConvLayer, self).__init__()
        self.Kt = Kt
        self.c_in = c_in
        self.c_out = c_out
        self.n_vertex = n_vertex

        self.align = Align(c_in, c_out)

        # GLU mechanism requires doubling the output channels
        if act_func in ['glu', 'gtu']:
            self.causal_conv = CausalConv2d(c_in, 2 * c_out, kernel_size=(Kt, 1), enable_padding=False, dilation=1)
        else:
            self.causal_conv = CausalConv2d(c_in, c_out, kernel_size=(Kt, 1), enable_padding=False, dilation=1)

        self.act_func = act_func
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU()
        self.silu = nn.SiLU()

    def forward(self, x):
        # Residual term: align channels and crop the time steps lost due to causal convolution
        # inputs shape: (B, C_in, T, N)
        x_in = self.align(x)[:, :, self.Kt - 1:, :]

        x_conv = self.causal_conv(x)

        if self.act_func == 'glu' or self.act_func == 'gtu':
            # Split: first half for values, second half for gates
            x_p = x_conv[:, :self.c_out, :, :]
            x_q = x_conv[:, self.c_out:, :, :]

            # (X + Residual) ⊙ Sigmoid(Gate)
            if self.act_func == 'glu':
                x = (x_p + x_in) * self.sigmoid(x_q)
            else:  # gtu
                x = self.tanh(x_p + x_in) * self.sigmoid(x_q)

        elif self.act_func == 'relu':
            x = self.relu(x_conv + x_in)
        elif self.act_func == 'leaky_relu':
            x = self.leaky_relu(x_conv + x_in)
        elif self.act_func == 'silu':
            x = self.silu(x_conv + x_in)
        else:
            raise NotImplementedError(f'ERROR: Activation {self.act_func} not implemented.')

        return x


class ChebGraphConv(nn.Module):
    """
    Chebyshev Graph Convolution
    """

    def __init__(self, c_in, c_out, Ks, gso, bias):
        super(ChebGraphConv, self).__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.Ks = Ks
        self.gso = gso  # Graph structure (N, N)

        # Weight parameters: (Ks, C_in, C_out)
        self.weight = nn.Parameter(torch.FloatTensor(Ks, c_in, c_out))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(c_out))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # x shape: (B, C, T, N) -> permute -> (B, T, N, C)
        # Facilitates matrix multiplication with gso of shape (N, N)
        x = x.permute(0, 2, 3, 1)

        if self.Ks - 1 < 0:
            raise ValueError(f'ERROR: Ks must be positive, got {self.Ks}.')

        # T_0(L)x = x
        x_0 = x
        x_list = [x_0]

        # T_1(L)x = L * x
        if self.Ks - 1 >= 1:
            # einsum: (N, N) * (B, T, N, C) -> (B, T, N, C)
            x_1 = torch.einsum('hi,btij->bthj', self.gso, x)
            x_list.append(x_1)

        # T_k(L)x = 2 * L * T_{k-1}(L)x - T_{k-2}(L)x
        for k in range(2, self.Ks):
            x_prev = x_list[k - 1]
            x_prev_prev = x_list[k - 2]
            x_k = torch.einsum('hi,btij->bthj', 2 * self.gso, x_prev) - x_prev_prev
            x_list.append(x_k)

        # Stack along Ks dimension: (B, T, N, C) list -> (B, T, Ks, N, C)
        x_stack = torch.stack(x_list, dim=2)

        # Apply weights: (B, T, Ks, N, C_in) * (Ks, C_in, C_out) -> (B, T, N, C_out)
        cheb_graph_conv = torch.einsum('btkhi,kij->bthj', x_stack, self.weight)

        if self.bias is not None:
            cheb_graph_conv = torch.add(cheb_graph_conv, self.bias)

        # Permute back to (B, C, T, N)
        return cheb_graph_conv.permute(0, 3, 1, 2)


class GraphConvLayer(nn.Module):
    """
    Graph Convolution Layer Wrapper: includes residual connection
    Structure: Input -> Align -> ChebConv -> + Input_Aligned -> Output
    """

    def __init__(self, graph_conv_type, c_in, c_out, Ks, gso, bias):
        super(GraphConvLayer, self).__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.align = Align(c_in, c_out)
        self.Ks = Ks
        self.gso = gso
        self.cheb_graph_conv = ChebGraphConv(c_out, c_out, Ks, gso, bias)

    def forward(self, x):
        # 1. Align input channels (Residual path)
        x_gc_in = self.align(x)

        # 2. Graph convolution (Main path)
        x_gc = self.cheb_graph_conv(x_gc_in)

        # 3. Add residual
        x_gc_out = torch.add(x_gc, x_gc_in)

        return x_gc_out


class STConvBlock(nn.Module):
    """
    Spatiotemporal Convolutional Block (Sandwich Structure)
    TempConv -> GraphConv -> TempConv -> LayerNorm -> Dropout
    """

    def __init__(self, Kt, Ks, n_vertex, last_block_channel, channels, act_func, graph_conv_type, gso, bias, droprate):
        super(STConvBlock, self).__init__()
        self.tmp_conv1 = TemporalConvLayer(Kt, last_block_channel, channels[0], n_vertex, act_func)
        self.graph_conv = GraphConvLayer(graph_conv_type, channels[0], channels[1], Ks, gso, bias)
        self.tmp_conv2 = TemporalConvLayer(Kt, channels[1], channels[2], n_vertex, act_func)
        self.tc2_ln = nn.LayerNorm([n_vertex, channels[2]])
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=droprate)

    def forward(self, x):
        x = self.tmp_conv1(x)
        x = self.graph_conv(x)
        x = self.relu(x)
        x = self.tmp_conv2(x)

        # LN requires (B, T, N, C) format
        x = self.tc2_ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = self.dropout(x)

        return x


class OutputBlock(nn.Module):
    """
    Output Layer: Reduces the time dimension to 1, then passes through fully connected layers for final prediction.
    """

    def __init__(self, Ko, last_block_channel, channels, end_channel, n_vertex, act_func, bias, droprate):
        super(OutputBlock, self).__init__()
        # Temporal convolution to compress the time dimension (T -> 1)
        self.tmp_conv1 = TemporalConvLayer(Ko, last_block_channel, channels[0], n_vertex, act_func)

        self.fc1 = nn.Linear(in_features=channels[0], out_features=channels[1], bias=bias)
        self.fc2 = nn.Linear(in_features=channels[1], out_features=end_channel, bias=bias)
        self.tc1_ln = nn.LayerNorm([n_vertex, channels[0]])
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=droprate)

    def forward(self, x):
        # x: (B, C_in, T_in, N) -> (B, C0, 1, N)
        x = self.tmp_conv1(x)

        # (B, C0, 1, N) -> (B, 1, N, C0)
        x = self.tc1_ln(x.permute(0, 2, 3, 1))

        # FC Layers
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        # (B, 1, N, C_out) -> (B, C_out, 1, N)
        x = x.permute(0, 3, 1, 2)

        return x