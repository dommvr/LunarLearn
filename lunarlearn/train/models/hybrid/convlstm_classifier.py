from lunarlearn.nn import Module, ModuleList
from lunarlearn.nn.layers import ConvLSTM, GlobalAveragePool2D, Dropout, Dense
from lunarlearn.core import Tensor


class ConvLSTMClassifier(Module):
    """
    Classify sequences with stacked ConvLSTM layers (Shi et al., 2015).

    Apply one classifier to the spatial mean of each selected hidden map.
    By default the result is the last step's raw logits.

    Args:
        hidden_channels_list (list[int]): Channel counts in stack order.
        num_classes (int): Positive number of classes K.
        kernel_size (int, tuple or list): Shared kernel (default 3) or one per layer.
        padding (int or str): Spatially preserving padding (default "same").
        keep_prob (float): Dropout retention probability (default 0.8).
        return_sequences (bool): Classify all steps (default False).
        final_activation (str or None): Optional output activation (default None).

    Raises:
        ValueError: For an empty stack, mismatched kernel count or invalid
            layer settings.
    """
    def __init__(self,
                 hidden_channels_list: list[int],
                 num_classes: int,
                 kernel_size: int | list | tuple = 3,
                 padding: int | str = "same",
                 keep_prob: float = 0.8,
                 return_sequences: bool = False,
                 final_activation: str | None = None):
        from lunarlearn.nn.activations import get_activation
        super().__init__()

        if not hidden_channels_list:
            raise ValueError("hidden_channels_list must contain at least one layer")
        self.return_sequences = return_sequences

        # Normalize kernel_size to per-layer list if needed
        if isinstance(kernel_size, (int, tuple)):
            kernel_sizes = [kernel_size] * len(hidden_channels_list)
        else:
            kernel_sizes = list(kernel_size)
            if len(kernel_sizes) != len(hidden_channels_list):
                raise ValueError(f"Expected {len(hidden_channels_list)} kernel_size entries, got {len(kernel_sizes)}")

        # Stack ConvLSTM layers, all returning sequences (B, T, C, H, W)
        self.convlstm_block = ModuleList([
            ConvLSTM(
                hidden_channels=c,
                kernel_size=k,
                padding=padding,
                return_sequences=True
            )
            for c, k in zip(hidden_channels_list, kernel_sizes, strict=True)
        ])

        self.global_pool = GlobalAveragePool2D()
        self.dropout = Dropout(keep_prob=keep_prob)
        self.fc = Dense(num_classes)

        self.final_act = get_activation(final_activation)

    def forward(self, x: Tensor) -> Tensor:
        """Map (N, T, C, H, W) to (N, K) or, with return_sequences, (N, T, K)."""
        out = self.convlstm_block(x)

        if self.return_sequences:
            # Pool all frames in one batch, then restore time before classification.
            n, t, c, h, w = out.shape
            out = self.global_pool(out.reshape(n * t, c, h, w)).reshape(n, t, c)
        else:
            out = self.global_pool(out[:, -1])

        out = self.dropout(out)
        out = self.fc(out)
        out = self.final_act(out)
        return out
