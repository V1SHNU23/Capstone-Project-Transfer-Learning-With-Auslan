"""
Inflated 3D ConvNet (I3D) implementation.

Based on:
  Carreira, J. & Zisserman, A. (2017). Quo Vadis, Action Recognition?
  A New Model and the Kinetics Dataset. CVPR 2017.

Architecture: Inception-v1 inflated to 3D, RGB stream only.
Input:  (batch, 3, T, H, W)  — T=64, H=W=224
Output: (batch, num_classes)
"""

import torch
import torch.nn as nn


class Unit3D(nn.Module):
    """3-D convolution + batch-norm + optional ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int, int] = (1, 1, 1),
        stride: tuple[int, int, int] = (1, 1, 1),
        padding: tuple[int, int, int] = (0, 0, 0),
        activation_fn=nn.ReLU,
        use_batch_norm: bool = True,
        use_bias: bool = False,
    ):
        super().__init__()
        self.use_batch_norm = use_batch_norm
        self.activation_fn = activation_fn

        self.conv3d = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=use_bias,
        )
        if use_batch_norm:
            self.bn = nn.BatchNorm3d(out_channels, eps=1e-3)
        if activation_fn is not None:
            self.activation = activation_fn()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv3d(x)
        if self.use_batch_norm:
            x = self.bn(x)
        if self.activation_fn is not None:
            x = self.activation(x)
        return x


class InceptionModule(nn.Module):
    """
    One Inception block with four parallel branches.

    out_channels: [b0, b1_reduce, b1, b2_reduce, b2, b3]
      branch-0 : 1x1x1 → b0
      branch-1 : 1x1x1 (b1_reduce) → 3x3x3 (b1)
      branch-2 : 1x1x1 (b2_reduce) → 3x3x3 (b2)
      branch-3 : MaxPool3d 3x3x3 → 1x1x1 (b3)
    """

    def __init__(self, in_channels: int, out_channels: list[int]):
        super().__init__()
        b0, b1_r, b1, b2_r, b2, b3 = out_channels

        self.branch_0 = Unit3D(in_channels, b0, kernel_size=(1, 1, 1))

        self.branch_1 = nn.Sequential(
            Unit3D(in_channels, b1_r, kernel_size=(1, 1, 1)),
            Unit3D(b1_r, b1, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
        )

        self.branch_2 = nn.Sequential(
            Unit3D(in_channels, b2_r, kernel_size=(1, 1, 1)),
            Unit3D(b2_r, b2, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
        )

        self.branch_3 = nn.Sequential(
            nn.MaxPool3d(kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
            Unit3D(in_channels, b3, kernel_size=(1, 1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                self.branch_0(x),
                self.branch_1(x),
                self.branch_2(x),
                self.branch_3(x),
            ],
            dim=1,
        )


class InceptionI3d(nn.Module):
    """
    Full I3D RGB model (Inception-v1 inflated to 3D).

    Default num_classes=400 matches Kinetics-400 pretrained weights.
    Call replace_logits(n) before fine-tuning on a different number of classes.
    """

    # Maps block names to their sequential order index for freeze_up_to().
    BLOCK_ORDER = [
        "Conv3d_1a_7x7",
        "MaxPool3d_2a_3x3",
        "Conv3d_2b_1x1",
        "Conv3d_2c_3x3",
        "MaxPool3d_3a_3x3",
        "Mixed_3b",
        "Mixed_3c",
        "MaxPool3d_4a_3x3",
        "Mixed_4b",
        "Mixed_4c",
        "Mixed_4d",
        "Mixed_4e",
        "Mixed_4f",
        "MaxPool3d_5a_2x2",
        "Mixed_5b",
        "Mixed_5c",
        "logits",
    ]

    def __init__(
        self,
        num_classes: int = 400,
        dropout_keep_prob: float = 0.5,
        in_channels: int = 3,
    ):
        super().__init__()
        self.num_classes = num_classes

        # ── Stem ────────────────────────────────────────────────────────────
        self.Conv3d_1a_7x7 = Unit3D(
            in_channels, 64,
            kernel_size=(7, 7, 7),
            stride=(2, 2, 2),
            padding=(3, 3, 3),
        )
        self.MaxPool3d_2a_3x3 = nn.MaxPool3d(
            kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)
        )
        self.Conv3d_2b_1x1 = Unit3D(64, 64, kernel_size=(1, 1, 1))
        self.Conv3d_2c_3x3 = Unit3D(
            64, 192, kernel_size=(3, 3, 3), padding=(1, 1, 1)
        )
        self.MaxPool3d_3a_3x3 = nn.MaxPool3d(
            kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)
        )

        # ── Inception group 3 ────────────────────────────────────────────────
        self.Mixed_3b = InceptionModule(192,  [64,  96, 128, 16,  32,  32])
        self.Mixed_3c = InceptionModule(256,  [128, 128, 192, 32,  96,  64])

        self.MaxPool3d_4a_3x3 = nn.MaxPool3d(
            kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1)
        )

        # ── Inception group 4 ────────────────────────────────────────────────
        self.Mixed_4b = InceptionModule(480,  [192,  96, 208, 16,  48,  64])
        self.Mixed_4c = InceptionModule(512,  [160, 112, 224, 24,  64,  64])
        self.Mixed_4d = InceptionModule(512,  [128, 128, 256, 24,  64,  64])
        self.Mixed_4e = InceptionModule(512,  [112, 144, 288, 32,  64,  64])
        self.Mixed_4f = InceptionModule(528,  [256, 160, 320, 32, 128, 128])

        self.MaxPool3d_5a_2x2 = nn.MaxPool3d(
            kernel_size=(2, 2, 2), stride=(2, 2, 2), padding=(0, 0, 0)
        )

        # ── Inception group 5 ────────────────────────────────────────────────
        self.Mixed_5b = InceptionModule(832,  [256, 160, 320, 32, 128, 128])
        self.Mixed_5c = InceptionModule(832,  [384, 192, 384, 48, 128, 128])

        # ── Head ─────────────────────────────────────────────────────────────
        self.dropout = nn.Dropout(p=1.0 - dropout_keep_prob)
        self.logits = Unit3D(
            1024,
            num_classes,
            kernel_size=(1, 1, 1),
            activation_fn=None,
            use_batch_norm=False,
            use_bias=True,
        )

        self._init_weights()

    # ── Weight initialisation ────────────────────────────────────────────────

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # ── Public API ───────────────────────────────────────────────────────────

    def replace_logits(self, num_classes: int):
        """Swap the final classification layer for a new one with *num_classes* outputs."""
        self.num_classes = num_classes
        in_ch = self.logits.conv3d.in_channels
        self.logits = Unit3D(
            in_ch,
            num_classes,
            kernel_size=(1, 1, 1),
            activation_fn=None,
            use_batch_norm=False,
            use_bias=True,
        )

    def load_pretrained(self, weights_path: str):
        """
        Load feature-extraction weights from *weights_path*, ignoring the
        logits layer entirely so size mismatches (e.g. a checkpoint trained on
        2000 classes vs. the current 400- or N-class head) never cause errors.

        Steps
        -----
        1. Load the raw state dict from disk.
        2. Strip any key that starts with ``"logits"`` — these are the
           classification-head tensors whose shape depends on num_classes.
        3. Load the remaining weights with ``strict=False`` so any other
           minor mismatches are also tolerated.
        4. Report how many keys were loaded and how many were skipped.
        """
        state = torch.load(weights_path, map_location="cpu")
        # Some checkpoints wrap everything under a 'state_dict' key.
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        # Separate logits keys (shape depends on num_classes) from the rest.
        logits_keys = [k for k in state if k.startswith("logits")]
        backbone_state = {k: v for k, v in state.items() if not k.startswith("logits")}

        missing, unexpected = self.load_state_dict(backbone_state, strict=False)

        loaded = len(backbone_state) - len(unexpected)
        print(
            f"[I3D] Loaded {loaded}/{len(state)} keys from checkpoint  "
            f"(skipped {len(logits_keys)} logits key(s), "
            f"{len(unexpected)} unexpected, {len(missing)} missing)"
        )

    def freeze_up_to(self, block_name: str):
        """
        Freeze all parameters up to and including *block_name*.

        *block_name* must be one of the strings in BLOCK_ORDER.
        Raises ValueError for unknown names.

        Example
        -------
        model.freeze_up_to("Mixed_4f")
        # Layers from Conv3d_1a_7x7 through Mixed_4f are frozen;
        # MaxPool3d_5a_2x2, Mixed_5b, Mixed_5c, and logits remain trainable.
        """
        if block_name not in self.BLOCK_ORDER:
            raise ValueError(
                f"Unknown block '{block_name}'. "
                f"Valid names: {self.BLOCK_ORDER}"
            )
        cutoff = self.BLOCK_ORDER.index(block_name)
        for name in self.BLOCK_ORDER[: cutoff + 1]:
            module = getattr(self, name, None)
            if module is None:
                continue  # pooling layers stored as nn.MaxPool3d have same attr name
            for param in module.parameters():
                param.requires_grad = False

    # ── Forward pass ─────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, 3, T, H, W)

        Returns
        -------
        logits : (batch, num_classes)
        """
        # Stem
        x = self.Conv3d_1a_7x7(x)      # → (B, 64,  T/2, H/2, W/2)
        x = self.MaxPool3d_2a_3x3(x)   # → (B, 64,  T/2, H/4, W/4)
        x = self.Conv3d_2b_1x1(x)      # → (B, 64,  T/2, H/4, W/4)
        x = self.Conv3d_2c_3x3(x)      # → (B, 192, T/2, H/4, W/4)
        x = self.MaxPool3d_3a_3x3(x)   # → (B, 192, T/2, H/8, W/8)

        # Inception group 3
        x = self.Mixed_3b(x)           # → (B, 256, T/2,  H/8,  W/8)
        x = self.Mixed_3c(x)           # → (B, 480, T/2,  H/8,  W/8)
        x = self.MaxPool3d_4a_3x3(x)   # → (B, 480, T/4,  H/16, W/16)

        # Inception group 4
        x = self.Mixed_4b(x)           # → (B, 512, T/4,  H/16, W/16)
        x = self.Mixed_4c(x)           # → (B, 512, T/4,  H/16, W/16)
        x = self.Mixed_4d(x)           # → (B, 512, T/4,  H/16, W/16)
        x = self.Mixed_4e(x)           # → (B, 528, T/4,  H/16, W/16)
        x = self.Mixed_4f(x)           # → (B, 832, T/4,  H/16, W/16)
        x = self.MaxPool3d_5a_2x2(x)   # → (B, 832, T/8,  H/32, W/32)

        # Inception group 5
        x = self.Mixed_5b(x)           # → (B, 832,  T/8,  H/32, W/32)
        x = self.Mixed_5c(x)           # → (B, 1024, T/8,  H/32, W/32)

        # Global average pool over the spatial-temporal volume
        x = x.mean(dim=[2, 3, 4], keepdim=True)   # → (B, 1024, 1, 1, 1)

        x = self.dropout(x)
        x = self.logits(x)             # → (B, num_classes, 1, 1, 1)
        x = x.squeeze([2, 3, 4])       # → (B, num_classes)
        return x
