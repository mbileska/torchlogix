from typing import Union
from abc import ABC, abstractmethod
import itertools
import math

import torch
from torch.nn.common_types import _size_2_t, _size_3_t
from torch.nn.modules.utils import _pair, _triple

from .modes import ExportableModule
from .functional import softmax, take_tuples
    

def setup_connections(
    connections: str,
    structure: str,
    lut_rank: int,
    device: str = None,
    **connections_kwargs
):
    """Factory method to create connection modules."""
    if structure == "dense":
        if connections == "fixed":
            return FixedDenseConnections(
                lut_rank=lut_rank,
                device=device,
                **connections_kwargs
            )
        elif connections == "learnable":
            return LearnableDenseConnections(
                lut_rank=lut_rank,
                device=device,
                **connections_kwargs
            )
        else:
            raise ValueError(f"Unknown connections method: {connections}")
    elif structure == "conv":
        if connections == "fixed":
            return FixedConvConnections(
                lut_rank=lut_rank,
                device=device,
                **connections_kwargs
            )
        elif connections == "learnable":
            return LearnableConv2dConnections(
                lut_rank=lut_rank,
                device=device,
                **connections_kwargs
            )
        else:
            raise ValueError(f"Unknown connections method: {connections}")
    elif structure == "conv_transpose":
        if connections == "fixed":
            return FixedConvTransposeConnections(
                lut_rank=lut_rank,
                device=device,
                **connections_kwargs
            )
        else:
            raise ValueError(f"Unknown connections method: {connections}")
    else:
        raise ValueError(f"Unknown structure method: {structure}")
    

class Connections(ExportableModule, ABC):
    """Abstract base class for connection strategies.

    Connections are the wiring of a logic layer: they gather ``lut_rank`` input
    features per neuron and own no gates of their own. They are not logic
    layers, but they do sit on the export path (a layer's export forward calls
    its connections unchanged), so they share the train/eval/export protocol
    via :class:`~torchlogix.modes.ExportableModule`.
    """
    def __init__(
            self,
            lut_rank=2,
            device=None,
            init_method="random",
            **kwargs
        ):
        super().__init__()
        self.lut_rank = lut_rank
        self.device = device
        self.init_method = init_method

    @abstractmethod
    def forward(self, x):
        pass

    @abstractmethod
    def _init_connections(self):
        pass


class FixedDenseConnections(Connections):
    """Fixed dense connections implementation.
    Each neuron connects to ``lut_rank`` input features chosen from the input dimension.
    The connections are fixed after initialization.
    
    Args:
        in_dim: Input feature dimension.
        out_dim: Number of neurons (output dimension).
        lut_rank: Number of input features each neuron connects to.
        device: Device to store the connection indices tensor.
        init_method: Method to initialize connections. Options are:
            - "random": Randomly select input features (with replacement).
            - "random-unique": Randomly select unique input features (without replacement).
    """
    def __init__(
            self, 
            in_dim, 
            out_dim, 
            lut_rank=2, 
            device=None,
            init_method="random",
            **kwargs
        ):
        super().__init__(
            lut_rank=lut_rank,
            device=device,
            init_method=init_method,
            **kwargs
        )
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.register_buffer('indices', self._init_connections())

    def _init_connections(self):
        """Constructs input–neuron connection indices.

        Each neuron takes ``lut_rank`` input features chosen out of ``in_dim``
        possibilities. This function returns a tensor encoding which input indices are
        connected to which neuron.

        Returns:
            A tensor of shape ``(lut_rank, out_dim)`` with integer indices into
            the last dimension of the input.
        """
        assert self.in_dim >= self.lut_rank, (
            f"Cannot have lut_rank > in_dim "
            f"({self.lut_rank} > {self.in_dim})"
        )
        assert self.out_dim * self.lut_rank >= self.in_dim, (
                f"Need out_dim * lut_rank >= in_dim to cover all inputs "
                f"({self.out_dim} * {self.lut_rank} < {self.in_dim})."
                )

        if self.init_method == "random":
            # With this method both inputs can stem from the same input feature
            c = torch.randperm(self.lut_rank * self.out_dim, 
                               device=self.device) % self.in_dim
            c = c.reshape(self.lut_rank, self.out_dim)
        elif self.init_method == "random-unique":
            c = get_random_unique_connections(
                in_dim=self.in_dim,
                out_dim=self.out_dim,
                n=self.lut_rank
            )
        else:
            raise ValueError(self.init_method)
        c = c.contiguous().to(torch.int64).to(self.device)
        return c
    
    def forward(self, x):
        return x[:, self.indices]
    

class LearnableConnectionFunction(torch.autograd.Function):
    """Autograd function for learnable connections.
    Implements the forward and backward pass for learnable connections
    using Gumbel-Softmax for differentiable sampling.
    """
    @staticmethod
    def forward(ctx, x, weights, tau, gumbel, indices):
        if gumbel:
            u = torch.rand_like(weights)
            g = -torch.log(-torch.log(u + 1e-20) + 1e-20)
        else:
            g = torch.zeros_like(weights)
        connections = (weights + g).argmax(dim=0)
        l = torch.arange(weights.shape[1], device=x.device).unsqueeze(1)
        o = torch.arange(weights.shape[2], device=x.device).unsqueeze(0)
        output = x[:, indices[connections, l, o]]
        ctx.save_for_backward(x, weights, tau, g, indices)
        return output

    @staticmethod
    def backward(ctx, output_grad):
        x, weights, tau, g, indices = ctx.saved_tensors
        # compute gradient w.r.t. to learnable weights
        weights_grad = torch.einsum("bclo,blo->clo", 2*x[:,indices]-1, output_grad)
        # compute gradient w.r.t. to input with sparse scatter_add method
        input_grad = torch.zeros_like(x)
        temp = softmax((weights + g)/tau, dim=0).unsqueeze(0) * output_grad.unsqueeze(1)
        input_grad.scatter_add_(dim=1, 
                                index=indices.expand(x.shape[0], -1, -1, -1).reshape(x.shape[0], -1),
                                src=temp.reshape(x.shape[0], -1))
        return input_grad, weights_grad, None, None, None
    

class LearnableDenseConnections(Connections):
    """Learnable dense connections implementation.
    Each neuron connects to ``lut_rank`` input features chosen from a set of candidates.
    The connections are learnable parameters optimized during training.

    Args:
        in_dim: Input feature dimension.
        out_dim: Number of neurons (output dimension).
        lut_rank: Number of input features each neuron connects to.
        temperature: Temperature parameter for Gumbel-Softmax.
        num_candidates: Number of candidate input features per neuron.
            If -1, all input features are candidates.
        gumbel: Whether to use Gumbel noise for sampling.
        device: Device to store the connection indices tensor.
        init_method: Method to initialize connections. Options are:
            - "random": Randomly select input features (with replacement).
            - "random-unique": Randomly select unique input features (without replacement).
    """
    def __init__(
            self, 
            in_dim, 
            out_dim, 
            lut_rank=2, 
            temperature=0.001,
            num_candidates=-1, 
            gumbel=False,
            device=None,
            init_method="random",
            **kwargs
        ):
        super().__init__(
            lut_rank=lut_rank,
            device=device,
            init_method=init_method,
            **kwargs
        )
        self.temperature = temperature
        self.num_candidates = num_candidates
        self.lut_rank = lut_rank
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.device = device
        self.gumbel = gumbel
        if num_candidates == -1:
            num_candidates = in_dim
            self.num_candidates = num_candidates
            self.register_buffer('indices', torch.arange(in_dim, device=self.device).view(
                in_dim, 1, 1).expand(in_dim, lut_rank, out_dim).contiguous())
        else:
            assert num_candidates > 0, "num_candidates must be bigger than 0"
            self.num_candidates = num_candidates
            self.register_buffer('indices', self._init_connections())
        self.weights = torch.nn.Parameter(torch.rand(
            num_candidates, lut_rank, out_dim, dtype=torch.float32), requires_grad=True)

    def resolve_connections(self):
        """Resolves the learned weights into concrete input indices.

        Picks the highest-scoring candidate per ``(lut_rank, out_dim)`` slot and
        maps it through ``indices`` to an index into the input feature dimension.
        This is the discrete wiring the layer converges to, and the one the
        exported circuit is built from.

        Returns:
            An integer tensor of shape ``(lut_rank, out_dim)``, i.e. the same
            shape and meaning as ``FixedDenseConnections.indices``.
        """
        with torch.no_grad():
            chosen = self.weights.argmax(dim=0)
            l = torch.arange(self.lut_rank, device=self.weights.device).unsqueeze(1)
            o = torch.arange(self.out_dim, device=self.weights.device).unsqueeze(0)
            return self.indices[chosen, l, o].contiguous().to(torch.int64)

    def _on_export_mode(self, enabled: bool):
        """Freezes the learned wiring into a buffer.

        In export mode the forward must be a plain gather, so that tracing sees
        the same ``aten.index.Tensor`` with a constant index tensor that fixed
        connections produce. Without this the argmax (and, with Gumbel, the
        sampling) leaks into the traced graph.
        """
        if enabled:
            self.register_buffer('_export_indices', self.resolve_connections(),
                                 persistent=True)
        else:
            if hasattr(self, '_export_indices'):
                delattr(self, '_export_indices')

    def forward(self, x):
        if self.export_mode:
            return x[:, self._export_indices]
        # Gumbel noise is a training-time exploration device - sampling it in
        # eval would make inference non-deterministic.
        gumbel = self.gumbel and self.training
        return LearnableConnectionFunction.apply(x, self.weights, torch.tensor(self.temperature),
                                                 gumbel, self.indices)
    
    def _init_connections(self):
        """Constructs possible input–neuron connection indices.

        Each neuron takes ``lut_rank`` input features chosen out of ``lut_rank * num_candidates``
        possibilities. This function returns a tensor encoding which input indices are connected 
        to which neuron.

        Returns:
            A tensor of shape ``(num_candidates, lut_rank, out_dim)`` with integer indices into
            the last dimension of the input.
        """
        assert self.in_dim >= self.num_candidates * self.lut_rank, (
            f"Cannot have num_candidates * lut_rank > in_dim "
            f"({self.num_candidates * self.lut_rank} > {self.in_dim})"
        )
        assert self.out_dim * self.lut_rank >= self.in_dim, (
                f"Need out_dim * lut_rank >= in_dim to cover all inputs "
                f"({self.out_dim} * {self.lut_rank} < {self.in_dim})."
                )

        if self.init_method == "random":
            # With this method both inputs can stem from the same input feature
            c = torch.randperm(self.lut_rank * self.out_dim * self.num_candidates, 
                               device=self.device) % self.in_dim
            c = c.reshape(self.num_candidates, self.lut_rank, self.out_dim)
        elif self.init_method == "random-unique":
            c = get_random_unique_connections(
                in_dim=self.in_dim,
                out_dim=self.out_dim,
                n=self.lut_rank*self.num_candidates
            )
            c = c.reshape(self.num_candidates, self.lut_rank, self.out_dim)
        else:
            raise ValueError(self.init_method)
        c = c.contiguous().to(torch.int64).to(self.device)
        return c
    

def get_random_unique_connections(in_dim, out_dim, n):
    # Feasibility check
    n_max = int(in_dim * (in_dim // (n - 1) - 1) / 2)
    assert out_dim <= n_max, (
        "The number of neurons ({}) must not be greater than the number of pair-wise combinations "
        "of the inputs ({})".format(out_dim, n_max)
    )
    x = torch.arange(in_dim)
    c = take_tuples(x, tuple_size=n, stride_within=1)
    offset = 2
    while c.shape[-1] < out_dim:
        c_ = take_tuples(x, tuple_size=n, stride_within=offset)
        c = torch.cat([c, c_], dim=-1)
        offset += 1
    c = c[:, :out_dim]
    perm_out = torch.randperm(out_dim)
    perm_in = torch.randperm(in_dim)
    c = c[:, perm_out]
    c = perm_in[c]
    return c


class FixedConvConnections(Connections):
    """Fixed convolutional connections implementation.
    Each convolutional kernel connects to input features within its receptive field.
    The connections are fixed after initialization."""
    def __init__(
            self, 
            in_dim: Union[_size_2_t, _size_3_t, int],
            channels: int = 1,
            num_kernels: int = 16,
            tree_depth: int = None,
            receptive_field_size: Union[_size_2_t, _size_3_t, int] = 2,
            stride: int = 1,
            padding: int = 0,
            conv_dimension: int = 2,
            lut_rank=2, 
            device=None,
            init_method="random",  # | "random-unique"
            channel_group_size: int = None,
            **kwargs
        ):
        super().__init__(
            lut_rank=lut_rank,
            device=device,
            init_method=init_method,
            **kwargs
        )
        self.num_kernels = num_kernels
        self.tree_depth = tree_depth
        self.channels = channels
        self.conv_dimension = conv_dimension
        assert conv_dimension in [2, 3], "conv_dimension must be 2 or 3"
        if conv_dimension == 2:
            self.receptive_field_size = _pair(receptive_field_size)
            self.in_dim = _pair(in_dim)
        else:
            self.receptive_field_size = _triple(receptive_field_size)
            self.in_dim = _triple(in_dim)
        assert (
            all(stride <= dim for dim in self.receptive_field_size)
        ), (
            f"Stride ({stride}) cannot be larger than "
            f"receptive field size ({receptive_field_size})"
        )        
        self.stride = stride
        self.padding = padding
        self.channel_group_size = channel_group_size
        if channel_group_size is not None:
            assert channels > channel_group_size, (
                "channel_group_size must be smaller than the number of channels"
            )
        for i, tensor in enumerate(self._init_connections()):
            self.register_buffer(f'_indices_L{i}', tensor)

    @property
    def indices(self):
        return [self._leaf_indices()] + [
            getattr(self, f'_indices_L{i}') for i in range(1, self.tree_depth)
        ]

    def _leaf_indices(self):
        return self._indices_L0

    @indices.setter
    def indices(self, value):
        for i, tensor in enumerate(value):
            self.register_buffer(f'_indices_L{i}', tensor)

    def _init_connections(self):
        # Setup connections
        if self.init_method == "random":
            kernels = self._get_random_receptive_field_tensor()
        elif self.init_method == "random-unique":
            kernels = self._get_random_unique_receptive_field_tensor()
        else:
            raise ValueError(f"Unknown connections type: {self.init_method}")
        # Build tree indices
        return self._get_indices_from_kernel_tensor(kernels)


    def _get_random_receptive_field_tensor(self):
        """
        Random sampling (with replacement).

        Returns:
            coords: (lut_rank, num_kernels, sample_size, 3)
        """

        c = self.channels
        g = self.channel_group_size
        device = self.device

        sample_size = self.lut_rank ** (self.tree_depth - 1)
        total_inputs = self.lut_rank * sample_size

        # ---------------------------
        # Precompute spatial grid
        # ---------------------------
        rf_axes = [
            torch.arange(0, dim, device=device)
            for dim in self.receptive_field_size
        ]

        spatial_grid = torch.meshgrid(*rf_axes, indexing="ij")
        spatial_positions = torch.stack(
            [grid.flatten() for grid in spatial_grid], dim=1
        )
        num_spatial = spatial_positions.shape[0]

        # ---------------------------
        # Channel group setup
        # ---------------------------
        if g is None:
            starts = None
        else:
            starts = torch.arange(0, c - g + 1, device=device)
            num_groups = starts.numel()

        coords_per_kernel = []

        for k in range(self.num_kernels):

            if g is None:
                c_rf = torch.arange(0, c, device=device)

                # full 3D position space
                grid = torch.meshgrid(*rf_axes, c_rf, indexing="ij")
                all_positions = torch.stack(
                    [grid_i.flatten() for grid_i in grid], dim=1
                )
                num_positions = all_positions.shape[0]

                idx = torch.randint(
                    0, num_positions,
                    (sample_size, self.lut_rank),
                    device=device,
                )

                coords_k = all_positions[idx]

            else:
                start = starts[k % num_groups]
                c_rf = start + torch.arange(g, device=device)

                if total_inputs % g != 0:
                    raise ValueError(
                        f"Cannot evenly distribute {total_inputs} across {g} channels."
                    )

                inputs_per_channel = total_inputs // g
                channel_chunks = []

                for channel in c_rf:
                    idx = torch.randint(
                        0, num_spatial,
                        (inputs_per_channel,),
                        device=device,
                    )

                    chosen = spatial_positions[idx]

                    ch_col = torch.full(
                        (inputs_per_channel, 1),
                        channel,
                        device=device,
                    )

                    channel_chunks.append(
                        torch.cat([chosen, ch_col], dim=1)
                    )

                coords_k = torch.cat(channel_chunks, dim=0)

                perm = torch.randperm(total_inputs, device=device)
                coords_k = coords_k[perm]

                coords_k = coords_k.view(sample_size, self.lut_rank, 3)

            coords_per_kernel.append(coords_k)

        coords = torch.stack(coords_per_kernel, dim=0)
        coords = coords.permute(2, 0, 1, 3)

        return coords
    
    
    def _get_random_unique_receptive_field_tensor(self):
        """
        Random unique sampling (without replacement across tuples).

        Returns:
            coords: (lut_rank, num_kernels, sample_size, 3)
        """

        c = self.channels
        g = self.channel_group_size
        device = self.device

        sample_size = self.lut_rank ** (self.tree_depth - 1)
        total_inputs = self.lut_rank * sample_size

        # ---------------------------
        # Precompute spatial grid
        # ---------------------------
        rf_axes = [
            torch.arange(0, dim, device=device)
            for dim in self.receptive_field_size
        ]

        spatial_grid = torch.meshgrid(*rf_axes, indexing="ij")
        spatial_positions = torch.stack(
            [grid.flatten() for grid in spatial_grid], dim=1
        )
        num_spatial = spatial_positions.shape[0]

        # ---------------------------
        # Channel group setup
        # ---------------------------
        if g is None:
            starts = None
        else:
            starts = torch.arange(0, c - g + 1, device=device)
            num_groups = starts.numel()

        coords_per_kernel = []

        for k in range(self.num_kernels):

            if g is None:
                c_rf = torch.arange(0, c, device=device)

                grid = torch.meshgrid(*rf_axes, c_rf, indexing="ij")
                all_positions = torch.stack(
                    [grid_i.flatten() for grid_i in grid], dim=1
                )

                # all unique lut_rank combinations
                all_indices = list(
                    itertools.combinations(
                        range(all_positions.shape[0]),
                        self.lut_rank,
                    )
                )

                if len(all_indices) < sample_size:
                    raise ValueError("Not enough unique combinations.")

                chosen = torch.randperm(
                    len(all_indices),
                    device=device
                )[:sample_size]

                selected = [
                    torch.tensor(all_indices[i], device=device)
                    for i in chosen
                ]

                idx = torch.stack(selected, dim=0)
                coords_k = all_positions[idx]

            else:
                start = starts[k % num_groups]
                c_rf = start + torch.arange(g, device=device)

                if total_inputs % g != 0:
                    raise ValueError(
                        f"Cannot evenly distribute {total_inputs} across {g} channels."
                    )

                inputs_per_channel = total_inputs // g

                if num_spatial < inputs_per_channel:
                    raise ValueError(
                        "Not enough spatial positions for balanced per-channel sampling."
                    )

                channel_chunks = []

                for channel in c_rf:
                    idx = torch.randperm(
                        num_spatial,
                        device=device
                    )[:inputs_per_channel]

                    chosen = spatial_positions[idx]

                    ch_col = torch.full(
                        (inputs_per_channel, 1),
                        channel,
                        device=device,
                    )

                    channel_chunks.append(
                        torch.cat([chosen, ch_col], dim=1)
                    )

                coords_k = torch.cat(channel_chunks, dim=0)

                perm = torch.randperm(total_inputs, device=device)
                coords_k = coords_k[perm]

                coords_k = coords_k.view(sample_size, self.lut_rank, 3)

            coords_per_kernel.append(coords_k)

        coords = torch.stack(coords_per_kernel, dim=0)
        coords = coords.permute(2, 0, 1, 3)

        return coords


    def _window_offsets(self, device):
        padded = [dim + 2 * self.padding for dim in self.in_dim]
        assert all(rfs <= p for rfs, p in zip(self.receptive_field_size, padded)), (
            f"Receptive field size {self.receptive_field_size} must fit within input "
            f"dimensions {padded} after padding."
        )
        starts = [torch.arange(0, p - rfs + 1, self.stride, device=device)
                  for p, rfs in zip(padded, self.receptive_field_size)]
        spatial = torch.meshgrid(*starts, indexing="ij")
        return torch.stack(
            [axis.flatten() for axis in (*spatial, torch.zeros_like(spatial[0]))], dim=-1
        )

    def _apply_sliding_window_tensor(self, tensor):
        """Apply sliding window offsets to receptive field tensor.

        Args:
            tensor: torch.Tensor of shape (lut_rank, num_kernels, sample_size, 3)
                where last dim is (h, w, c).

        Returns:
            out: torch.Tensor of shape (lut_rank, num_kernels, num_positions, sample_size, 3),
                with the sliding-window offsets applied.
        """
        # Some fixed callers supply unused coordinates between the spatial
        # coordinates and the final channel. Retain the original interpretation.
        local = torch.cat((tensor[..., :self.conv_dimension], tensor[..., -1:]), dim=-1)
        return local.unsqueeze(2) + self._window_offsets(tensor.device)[None, None, :, None, :]

    def _get_indices_from_kernel_tensor(self, tensor):
        """Build index tensors for all tree levels."""
        indices = [
            self._apply_sliding_window_tensor(tensor)
        ]
        for level in range(1, self.tree_depth):
            size = self.lut_rank ** (self.tree_depth - level)
            base = torch.arange(size, device=self.device).view(-1, self.lut_rank).transpose(0, 1)
            indices.append(base)
        return indices
    
    def forward(self, x, tree_level):
        if tree_level == 0:
            # unbind is used instead of * unpacking, which torch.compile cannot trace correctly
            index_tensors = self._leaf_indices().unbind(-1)  # spatial coordinates, then channel
            c_idx = index_tensors[-1]
            spatial_idx = index_tensors[:-1]
            return x[(slice(None), c_idx) + spatial_idx]
        else:
            return x[..., getattr(self, f'_indices_L{tree_level}')]


class LearnableConv2dConnections(FixedConvConnections):
    """Learn one local candidate per leaf pin, shared across sliding windows."""

    def __init__(self, *args, temperature=1.0, conv_dimension=2, **kwargs):
        if conv_dimension != 2:
            raise ValueError("Learnable convolution connections require Conv2D")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        super().__init__(*args, conv_dimension=conv_dimension, **kwargs)
        self.temperature = temperature
        initial = self._indices_L0
        del self._indices_L0
        height, width = self.receptive_field_size
        axes = [torch.arange(n, device=initial.device) for n in (height, width, self.channels)]
        candidates = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        self.register_buffer("_candidates", candidates, persistent=False)
        self.register_buffer("_offsets", self._window_offsets(initial.device), persistent=False)
        self.register_buffer("_export_indices", None, persistent=False)
        self.connection_logits = torch.nn.Parameter(torch.empty(
            self.lut_rank, self.num_kernels, self.lut_rank ** (self.tree_depth - 1),
            len(candidates), device=initial.device,
        ))
        self._initialize_from_indices(initial)

    @torch.no_grad()
    def _initialize_from_indices(self, indices):
        indices = indices.to(device=self.connection_logits.device)
        row, col, channel = indices[:, :, 0].unbind(-1)
        height, width = self.receptive_field_size
        if not torch.all((0 <= row) & (row < height) & (0 <= col) & (col < width)
                         & (0 <= channel) & (channel < self.channels)):
            raise ValueError("Fixed leaf coordinates must be inside the receptive field")
        local = indices[:, :, 0]
        if not torch.equal(indices, local.unsqueeze(2) + self._offsets[None, None, :, None, :]):
            raise ValueError("Fixed leaf wiring must be shared across windows")
        chosen = (row * width + col) * self.channels + channel
        self.connection_logits.zero_().scatter_(-1, chosen.unsqueeze(-1), 1.0)
        if self.export_mode:
            self._on_export_mode(True)

    def initialize_from_fixed(self, fixed_connections):
        """Set each saved leaf's logit to one and every other logit to zero."""
        indices = fixed_connections.indices[0]
        rank, kernels, leaves, _ = self.connection_logits.shape
        if (fixed_connections.receptive_field_size != self.receptive_field_size
                or fixed_connections.channels != self.channels
                or indices.shape != (rank, kernels, len(self._offsets), leaves, 3)
                or indices.dtype != torch.int64):
            raise ValueError("Fixed leaf wiring does not match this convolution")
        self._initialize_from_indices(indices)

    @torch.no_grad()
    def resolve_connections(self):
        """Map each leaf's winning candidate to coordinates in the padded input."""
        local = self._candidates[self.connection_logits.argmax(dim=-1)]
        return local.unsqueeze(2) + self._offsets[None, None, :, None, :]

    def _on_export_mode(self, enabled):
        self._export_indices = self.resolve_connections() if enabled else None

    def _leaf_indices(self):
        return self._export_indices if self.export_mode else self.resolve_connections()

    def forward(self, x, tree_level):
        if tree_level != 0 or self.export_mode or not self.training:
            return super().forward(x, tree_level)

        height, width = self.receptive_field_size
        # (batch, positions, candidates), with channels varying fastest.
        windows = x.unfold(2, height, self.stride).unfold(3, width, self.stride)
        patches = windows.permute(0, 2, 3, 4, 5, 1).flatten(1, 2).flatten(2)
        logits = self.connection_logits.flatten(0, 2)
        hard = patches.index_select(-1, logits.argmax(dim=-1))
        probabilities = (logits / self.temperature).softmax(dim=-1)
        soft = patches.to(dtype=probabilities.dtype) @ probabilities.T
        if hard.is_floating_point():
            soft = soft.to(dtype=hard.dtype)
        selected = hard.detach() + (soft - soft.detach())
        return selected.unflatten(-1, self.connection_logits.shape[:-1]).permute(0, 2, 3, 1, 4)


class FixedConvTransposeConnections(FixedConvConnections):
    """Fixed connections for transposed convolutional logic layers.

    Implements the transpose (fractionally-strided) analogue of
    ``FixedConvConnections``.  The transposed convolution is realized by:

    1. Inserting ``stride - 1`` zeros between every pair of adjacent input
       elements (input dilation).
    2. Appending ``output_padding`` zeros to one side of the dilated tensor.
    3. Padding the result symmetrically by ``receptive_field_size - 1 - padding``
       on every side.
    4. Applying a stride-1 convolution over this effective input — handled
       identically to ``FixedConvConnections``.

    Index tensors are pre-computed for the effective (dilated + padded) input
    dimensions.  ``forward`` constructs that tensor at tree level 0 before
    delegating to the parent's index-gathering logic.

    Args:
        output_padding: Additional size added to one end of each spatial
            dimension.  Must satisfy ``0 <= output_padding < stride``.
        (all other args): Same as ``FixedConvConnections``.
    """

    def __init__(
        self,
        in_dim: Union[_size_2_t, _size_3_t, int],
        channels: int = 1,
        num_kernels: int = 16,
        tree_depth: int = None,
        receptive_field_size: Union[_size_2_t, _size_3_t, int] = 2,
        stride: int = 1,
        padding: int = 0,
        output_padding: Union[_size_2_t, _size_3_t, int] = 0,
        conv_dimension: int = 2,
        lut_rank: int = 2,
        device=None,
        init_method: str = "random",
        channel_group_size: int = None,
        **kwargs
    ):

        if conv_dimension == 2:
            in_dim_t = _pair(in_dim)
            rfs_t = _pair(receptive_field_size)
            op_t = _pair(output_padding)
        else:
            in_dim_t = _triple(in_dim)
            rfs_t = _triple(receptive_field_size)
            op_t = _triple(output_padding)

        # padding applied to the dilated input
        eff_padding = rfs_t[0] - 1 - padding
        assert eff_padding >= 0, (
            f"padding ({padding}) must be <= receptive_field_size - 1 "
            f"({rfs_t[0] - 1}) for transposed convolution"
        )

        # effective in_dim seen by the underlying stride-1 conv
        eff_in_dim = tuple(
            (d - 1) * stride + 1 + op
            for d, op in zip(in_dim_t, op_t)
        )

        self.orig_in_dim = in_dim_t
        self.orig_stride = stride
        self.output_padding_t = op_t

        super().__init__(
            in_dim=eff_in_dim,
            channels=channels,
            num_kernels=num_kernels,
            tree_depth=tree_depth,
            receptive_field_size=rfs_t,
            stride=1,
            padding=eff_padding,
            conv_dimension=conv_dimension,
            lut_rank=lut_rank,
            device=device,
            init_method=init_method,
            channel_group_size=channel_group_size,
            **kwargs
        )

    def _make_dilated_input(self, x):
        """Insert (orig_stride - 1) zeros between input elements and append output_padding zeros.

        Built purely out of pad/reshape/slice rather than by allocating a zero
        tensor and writing into it: an in-place mutation of a freshly created
        constant is untraceable for circuit export (``constant_fold_views``
        rejects it outright), so each spatial axis is dilated functionally.
        """
        if self.orig_stride == 1 and all(op == 0 for op in self.output_padding_t):
            return x

        stride = self.orig_stride
        for axis, op in enumerate(self.output_padding_t):
            dim = 2 + axis
            n = x.shape[dim]
            x = x.movedim(dim, -1)
            if stride > 1:
                # (..., n) -> (..., n, stride) -> (..., n * stride), then drop the
                # trailing stride-1 zeros so the axis ends up (n - 1) * stride + 1.
                x = torch.nn.functional.pad(
                    x.reshape(*x.shape, 1), (0, stride - 1), mode="constant", value=0
                )
                x = x.reshape(*x.shape[:-2], n * stride)
                x = x[..., : (n - 1) * stride + 1]
            if op > 0:
                x = torch.nn.functional.pad(x, (0, op), mode="constant", value=0)
            x = x.movedim(-1, dim)
        return x

    def forward(self, x, tree_level):
        if tree_level == 0:
            x = self._make_dilated_input(x)
            if self.padding > 0:
                # FixedConvConnections indices are computed for the padded input;
                # padding must be applied here since there is no external padding step
                pad = (self.padding,) * (2 * self.conv_dimension)
                x = torch.nn.functional.pad(x, pad, mode="constant", value=0)
        return super().forward(x, tree_level)
