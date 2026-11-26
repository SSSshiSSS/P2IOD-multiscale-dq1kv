import torch
import torch.nn as nn
import pdb
import copy
import torch.nn.functional as F
import math


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)


class ChannelGate(nn.Module):
    def __init__(self, gate_channels, reduction_ratio=16):
        super().__init__()
        hidden = max(1, gate_channels // reduction_ratio)
        self.mlp = nn.Sequential(
            Flatten(),
            nn.Linear(gate_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, gate_channels),
        )

    def forward(self, x):
        avg_pool = F.avg_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
        max_pool = F.max_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
        channel_att = self.mlp(avg_pool) + self.mlp(max_pool)
        return channel_att.sigmoid().unsqueeze(2).unsqueeze(3).expand_as(x)


class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.compress = ChannelPool()
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, stride=1, padding=3)

    def forward(self, x):
        return self.spatial(self.compress(x)).sigmoid()


class ConvBN(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride=1, padding=0, relu=False):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channel,
            out_channel,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channel, eps=1e-5, momentum=0.01, affine=True)
        self.relu = nn.ReLU(inplace=True) if relu else None

    def forward(self, x):
        x = self.bn(self.conv(x))
        if self.relu is not None:
            x = self.relu(x)
        return x


class DQSpatialGate(nn.Module):
    """Spatial gate matching the released DQ-DETR checkpoint structure."""

    def __init__(self):
        super().__init__()
        self.compress = ChannelPool()
        self.spatial = ConvBN(2, 1, kernel_size=7, stride=1, padding=3, relu=False)

    def forward(self, x):
        return self.spatial(self.compress(x)).sigmoid()


class ConvGN(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride=1, padding=0, dilation=1, relu=True):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channel,
            out_channel,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.gn = nn.GroupNorm(32, out_channel)
        self.relu = nn.ReLU(inplace=True) if relu else None

    def forward(self, x):
        x = self.gn(self.conv(x))
        if self.relu is not None:
            x = self.relu(x)
        return x


def make_dilated_layers(cfg, in_channels, dilation=2):
    layers = []
    for out_channels in cfg:
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation))
        layers.append(nn.ReLU(inplace=True))
        in_channels = out_channels
    return nn.Sequential(*layers)


class DQCountingModule(nn.Module):
    """DQ-DETR style categorical counting over the largest encoder memory map."""

    def __init__(self, embed_dim=256, cls_num=4):
        super().__init__()
        self.conv1 = nn.Conv2d(embed_dim, 512, kernel_size=1)
        self.ccm = make_dilated_layers([512, 512, 512, 256, 256, 256], in_channels=512, dilation=2)
        self.output = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        self.linear = nn.Linear(embed_dim, cls_num)

    def forward(self, memory, spatial_shapes, level_start_index):
        height = int(spatial_shapes[0, 0].item())
        width = int(spatial_shapes[0, 1].item())
        start = int(level_start_index[0].item())
        level0 = memory[:, start:start + height * width, :].transpose(1, 2).contiguous()
        level0 = level0.view(memory.shape[0], memory.shape[-1], height, width)
        density_feature = self.ccm(self.conv1(level0))
        logits = self.linear(self.output(density_feature).flatten(1))
        return logits, density_feature


class DQMultiScaleFeature(nn.Module):
    def __init__(self, channels=256, max_levels=4):
        super().__init__()
        self.downsamplers = nn.ModuleList([
            ConvGN(channels, channels, kernel_size=3, stride=2, padding=1)
            for _ in range(max_levels - 1)
        ])

    def forward(self, x, num_levels):
        outputs = [x]
        for idx in range(num_levels - 1):
            x = self.downsamplers[idx](x)
            outputs.append(x)
        return outputs


class DQCGFE(nn.Module):
    """Counting-guided feature enhancement from DQ-DETR, applied to encoder memory."""

    def __init__(self, embed_dim=256, reduction_ratio=16):
        super().__init__()
        self.channel_gate = ChannelGate(embed_dim, reduction_ratio)
        self.spatial_gate = SpatialGate()

    def forward(self, density_features, memory, spatial_shapes, level_start_index):
        enhanced = []
        spatial_scores = []
        for level in range(spatial_shapes.shape[0]):
            height = int(spatial_shapes[level, 0].item())
            width = int(spatial_shapes[level, 1].item())
            start = int(level_start_index[level].item())
            feat = memory[:, start:start + height * width, :].transpose(1, 2).contiguous()
            feat = feat.view(memory.shape[0], memory.shape[-1], height, width)
            density = density_features[level]
            if density.shape[-2:] != feat.shape[-2:]:
                density = F.interpolate(density, size=feat.shape[-2:], mode="bilinear", align_corners=False)
            spatial_score = self.spatial_gate(density)
            feat = feat * spatial_score
            feat = feat * self.channel_gate(feat)
            enhanced.append(feat.flatten(2).transpose(1, 2))
            spatial_scores.append(spatial_score.flatten(1))
        return torch.cat(enhanced, dim=1), torch.cat(spatial_scores, dim=1)


class DQCheckpointCGFE(DQCGFE):
    """CGFE variant whose parameter names and layers map to DQ-DETR weights."""

    def __init__(self, embed_dim=256, reduction_ratio=16):
        super().__init__(embed_dim=embed_dim, reduction_ratio=reduction_ratio)
        self.spatial_gate = DQSpatialGate()


class PromptMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: int = 8,
        bias: bool = False,
        dropout: float = 0.0,
        prompt_len: int = 10,
        activation: str = "relu",
    ) -> None:
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.hidden_features = hidden_features
        self.prompt_len = prompt_len

        non_linearity = nn.ReLU(inplace=True)
        if activation == "sigmoid":
            non_linearity = nn.Sigmoid()
        elif activation == "attention":
            non_linearity = nn.Softmax(dim=-1)

        self.block = nn.Sequential(
            nn.Linear(self.in_features, self.hidden_features, bias=bias),
            non_linearity,
            nn.Linear(self.hidden_features, self.out_features * self.prompt_len, bias=bias),
        )
        if dropout > 0.0:
            self.block[1].register_forward_hook(
                lambda m, inp, out: F.dropout(out, p=dropout, training=m.training)
            )

    def forward_full(self, x: torch.Tensor):
        bsz = x.size(0)
        out = self.block(x)
        out = out.reshape(bsz, self.prompt_len, self.out_features)
        return out

    def split_prompt(self, out: torch.Tensor):
        i = int(self.prompt_len/2)
        Ek = out[:,:i,:]
        Ev = out[:,i:,:]

        p_return = [Ek, Ev]
        return p_return

    def forward(self, x: torch.Tensor):
        out = self.forward_full(x)
        return self.split_prompt(out)
    
    def l1_regularization(self, lambda_l1_norm: float = 1.0):
        l1_norm = 0.0
        for param in self.parameters():
            l1_norm += param.abs().sum()  
        return lambda_l1_norm * l1_norm


class ScaleConditionedResidualPromptMLP(nn.Module):
    """M5 shared prompt plus routed small/medium/large residual prompts."""

    def __init__(self, in_features, out_features, hidden_features=8, bias=False,
                 dropout=0.0, prompt_len=10, activation="relu",
                 router_hidden_features=64, router_temperature=1.0,
                 scale_prompt_alpha=0.2, use_scale_hist=True,
                 use_residual=True):
        super().__init__()
        self.router_temperature = max(float(router_temperature), 1e-6)
        self.scale_prompt_alpha = float(scale_prompt_alpha)
        self.use_scale_hist = use_scale_hist
        self.use_residual = use_residual
        prompt_args = (in_features, out_features, hidden_features, bias,
                       dropout, prompt_len, activation)
        self.shared_branch = PromptMLP(*prompt_args)
        self.scale_branches = nn.ModuleList([PromptMLP(*prompt_args) for _ in range(3)])
        self.router = nn.Sequential(
            nn.Linear(in_features + 3, router_hidden_features),
            nn.ReLU(inplace=True),
            nn.Linear(router_hidden_features, 3),
        )
        if self.use_residual:
            for branch in self.scale_branches:
                nn.init.zeros_(branch.block[-1].weight)
                if branch.block[-1].bias is not None:
                    nn.init.zeros_(branch.block[-1].bias)

    def forward(self, x, scale_hist=None):
        if scale_hist is None or not self.use_scale_hist:
            scale_hist = x.new_full((x.size(0), 3), 1.0 / 3.0)
        else:
            scale_hist = scale_hist.to(device=x.device, dtype=x.dtype)
        weights = F.softmax(
            self.router(torch.cat([x, scale_hist], dim=-1)) / self.router_temperature,
            dim=-1,
        )
        branch_outputs = [branch(x) for branch in self.scale_branches]
        shared_output = self.shared_branch(x) if self.use_residual else None
        fused = []
        for prompt_idx in range(2):
            stacked = torch.stack(
                [branch[prompt_idx] for branch in branch_outputs], dim=1
            )
            residual = (stacked * weights[:, :, None, None]).sum(dim=1)
            fused.append(
                shared_output[prompt_idx] + self.scale_prompt_alpha * residual
                if self.use_residual else residual
            )
        return fused

    def l1_regularization(self, lambda_l1_norm=1.0):
        return lambda_l1_norm * sum(param.abs().sum() for param in self.parameters())


class ParameterizedPrompt(nn.Module):
    def __init__(
        self,
        num_layers: int = 6,
        use_bias: bool = False,
        embed_dim: int = 256,
        dropout: float = 0.0,
        activation: str = "relu",
        args=None
    ) -> None:
        super().__init__()

        self.num_layers = num_layers
        self.hidden_dim = args.mlp_hidden_dim
        self.use_bias = use_bias
        self.prompt_len = args.prompt_len
        self.embed_dim = embed_dim
        self.dropout = dropout
        self.activation = activation
        self.args = args
        self.scale_aware_prompt = getattr(args, "scale_aware_prompt", False)
        self.scale_prompt_alpha = getattr(args, "scale_prompt_alpha", 0.2)
        self.scale_router_hidden_dim = getattr(args, "scale_router_hidden_dim", 64)
        self.prompt_router_temperature = getattr(args, "prompt_router_temperature", 1.0)
        self.scale_prompt_use_hist = not getattr(args, "scale_prompt_no_hist", False)
        self.scale_prompt_use_residual = not getattr(args, "scale_prompt_no_residual", False)
        self.use_scep = getattr(args, "use_scep", False)
        self.scep_variant = getattr(args, "scep_variant", "heatmap_topk")
        self.scep_heatmap_loss = None
        self.scep_aux_loss = None
        self.scep_aux_loss_name = "loss_scep_heatmap"
        self.scep_debug = {}


        self.init()

    def init(self):
        self.memory_list = nn.ModuleList()
        out_dim = self.embed_dim
        in_dim = self.embed_dim

        if self.args.sparse_prompt:
            self.l1_norm_losses = 0.0

        for _ in range(self.num_layers):
            module_cls = ScaleConditionedResidualPromptMLP if self.scale_aware_prompt else PromptMLP
            module_args = [in_dim, out_dim, self.hidden_dim, self.use_bias,
                           self.dropout, self.prompt_len, self.activation]
            if self.scale_aware_prompt:
                module_args.extend([
                    self.scale_router_hidden_dim,
                    self.prompt_router_temperature,
                    self.scale_prompt_alpha,
                    self.scale_prompt_use_hist,
                    self.scale_prompt_use_residual,
                ])
            module = module_cls(*module_args)
            self.memory_list.append(module)

        if self.use_scep:
            self.init_scep()

    def init_scep(self):
        self.scep_levels = list(getattr(self.args, "scep_levels", [0, 1]))
        if self.scep_levels != [0, 1]:
            raise ValueError("SCEP++ v1 supports scep_levels=[0, 1] only.")
        score_hidden = max(1, self.embed_dim // self.args.scep_score_hidden_ratio)
        dq_variant = self.scep_variant in ("dq_cgfe", "dq_independent_kv")
        independent_kv = self.scep_variant == "dq_independent_kv"
        if dq_variant:
            self.scep_counting = DQCountingModule(embed_dim=self.embed_dim, cls_num=4)
            self.scep_multiscale = DQMultiScaleFeature(channels=self.embed_dim, max_levels=4)
            cgfe_cls = DQCheckpointCGFE if independent_kv else DQCGFE
            self.scep_cgfe = cgfe_cls(embed_dim=self.embed_dim, reduction_ratio=16)
            if not independent_kv:
                self.scep_dq_score_head = nn.Sequential(
                    nn.Linear(self.embed_dim, score_hidden),
                    nn.ReLU(inplace=True),
                    nn.Linear(score_hidden, 1),
                )
        else:
            self.scep_score_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(self.embed_dim, score_hidden),
                    nn.ReLU(inplace=True),
                    nn.Linear(score_hidden, 1),
                )
                for _ in range(2)
            ])

        self.scep_attention_pool = nn.Sequential(
            nn.Linear(self.embed_dim, self.args.scep_pool_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.args.scep_pool_hidden_dim, 1),
        )
        small_prompt_len = (
            int(self.args.scep_independent_prompt_len)
            if independent_kv
            else self.prompt_len
        )
        if small_prompt_len <= 0 or small_prompt_len % 2 != 0:
            raise ValueError("scep_independent_prompt_len must be a positive even number.")
        self.scep_small_prompt_list = nn.ModuleList([
            PromptMLP(
                self.embed_dim,
                self.embed_dim,
                self.args.scep_prompt_hidden_dim,
                self.use_bias,
                self.dropout,
                small_prompt_len,
                self.activation,
            )
            for _ in range(self.num_layers)
        ])
        self.scep_prompt_norm = (
            nn.Identity()
            if independent_kv
            else nn.LayerNorm(self.embed_dim) if self.args.scep_use_layernorm else nn.Identity()
        )
        if not independent_kv:
            self.scep_gate = nn.Sequential(
                nn.Linear(self.embed_dim * 2 + 1, self.args.scep_gate_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.args.scep_gate_hidden_dim, 1),
            )
            gate_init = min(max(float(self.args.scep_gate_init), 1e-4), 1.0 - 1e-4)
            gate_bias = math.log(gate_init / (1.0 - gate_init))
            nn.init.zeros_(self.scep_gate[-1].weight)
            nn.init.constant_(self.scep_gate[-1].bias, gate_bias)

            alpha_ratio = min(
                max(float(self.args.scep_alpha_init_effective) / float(self.args.scep_alpha_max), 1e-4),
                1.0 - 1e-4,
            )
            alpha_init = math.log(alpha_ratio / (1.0 - alpha_ratio))
            self.scep_alpha_param = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))
        else:
            self.freeze_dq_feature_extractor()

    def _dq_feature_modules(self):
        return (
            self.scep_counting,
            self.scep_multiscale,
            self.scep_cgfe,
        )

    def freeze_dq_feature_extractor(self):
        if not (
            self.use_scep
            and self.scep_variant == "dq_independent_kv"
        ):
            return
        for module in self._dq_feature_modules():
            module.eval()
            for param in module.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if (
            self.use_scep
            and self.scep_variant == "dq_independent_kv"
        ):
            for module in self._dq_feature_modules():
                module.eval()
        return self

    def _scep_modules_for_sparse_loss(self):
        modules = [self.scep_attention_pool, self.scep_small_prompt_list]
        if hasattr(self, "scep_gate"):
            modules.append(self.scep_gate)
        if self.scep_variant == "dq_independent_kv":
            # Preserve the imported DQ representation; sparsify only the new
            # task-specific modules that turn it into an independent K/V bank.
            return modules
        if self.scep_variant == "dq_cgfe":
            modules = [
                self.scep_counting,
                self.scep_multiscale,
                self.scep_cgfe,
            ] + modules
            if hasattr(self, "scep_dq_score_head"):
                modules.insert(3, self.scep_dq_score_head)
        else:
            modules = [self.scep_score_heads] + modules
        return modules

    def _iter_prompt_fusion_params(self):
        for param in self.memory_list.parameters():
            yield param
        if not (
            self.use_scep
            and getattr(self.args, "scep_include_in_prompt_fusion", True)
        ):
            return
        if self.scep_variant == "dq_cgfe":
            for param in self.scep_counting.parameters():
                yield param
            for param in self.scep_multiscale.parameters():
                yield param
            for param in self.scep_cgfe.parameters():
                yield param
            if hasattr(self, "scep_dq_score_head"):
                for param in self.scep_dq_score_head.parameters():
                    yield param
        elif self.scep_variant != "dq_independent_kv":
            for param in self.scep_score_heads.parameters():
                yield param
        for param in self.scep_attention_pool.parameters():
            yield param
        for param in self.scep_small_prompt_list.parameters():
            yield param
        if hasattr(self, "scep_gate"):
            for param in self.scep_gate.parameters():
                yield param
        if hasattr(self, "scep_alpha_param"):
            yield self.scep_alpha_param

    def _scep_l1_regularization(self, lambda_l1_norm: float = 1.0):
        l1_norm = 0.0
        if not (
            self.use_scep
            and getattr(self.args, "scep_include_in_sparse_loss", True)
        ):
            return l1_norm
        for module in self._scep_modules_for_sparse_loss():
            for param in module.parameters():
                l1_norm += param.abs().sum()
        return lambda_l1_norm * l1_norm

    @staticmethod
    def _find_dq_source_key(state_dict, suffix):
        matches = [key for key in state_dict if key.endswith(suffix)]
        if len(matches) > 1:
            raise RuntimeError(f"Ambiguous DQ-DETR checkpoint suffix {suffix}: {matches}")
        return matches[0] if matches else None

    def load_dq_pretrained_state_dict(self, state_dict, strict=True):
        if self.scep_variant != "dq_independent_kv":
            raise ValueError("DQ-DETR pretrained loading is only supported by dq_independent_kv.")

        target_to_source_suffix = {}
        for key in self.scep_counting.state_dict():
            target_to_source_suffix[f"scep_counting.{key}"] = f"CCM.{key}"

        for level, _ in enumerate(self.scep_multiscale.downsamplers):
            source_level = level + 1
            prefix = f"scep_multiscale.downsamplers.{level}"
            target_to_source_suffix[f"{prefix}.conv.weight"] = (
                f"multiscale.conv{source_level}.conv.weight"
            )
            target_to_source_suffix[f"{prefix}.gn.weight"] = (
                f"multiscale.conv{source_level}.gn.weight"
            )
            target_to_source_suffix[f"{prefix}.gn.bias"] = (
                f"multiscale.conv{source_level}.gn.bias"
            )

        for key in self.scep_cgfe.channel_gate.state_dict():
            target_to_source_suffix[f"scep_cgfe.channel_gate.{key}"] = (
                f"CGFE.ChannelGate.{key}"
            )
        for key in self.scep_cgfe.spatial_gate.state_dict():
            target_to_source_suffix[f"scep_cgfe.spatial_gate.{key}"] = (
                f"CGFE.SpatialGate.{key}"
            )

        current_state = self.state_dict()
        mapped_state = {}
        missing = []
        shape_mismatches = []
        source_keys = set()
        for target_key, source_suffix in target_to_source_suffix.items():
            source_key = self._find_dq_source_key(state_dict, source_suffix)
            if source_key is None:
                missing.append((target_key, source_suffix))
                continue
            source_tensor = state_dict[source_key]
            target_tensor = current_state[target_key]
            if tuple(source_tensor.shape) != tuple(target_tensor.shape):
                shape_mismatches.append(
                    (target_key, tuple(target_tensor.shape), source_key, tuple(source_tensor.shape))
                )
                continue
            mapped_state[target_key] = source_tensor
            source_keys.add(source_key)

        if strict and (missing or shape_mismatches):
            raise RuntimeError(
                "DQ-DETR pretrained mapping failed. "
                f"missing={missing}, shape_mismatches={shape_mismatches}"
            )

        incompatible = self.load_state_dict(mapped_state, strict=False)
        unexpected = list(incompatible.unexpected_keys)
        if unexpected:
            raise RuntimeError(f"Unexpected mapped DQ-DETR keys: {unexpected}")
        return {
            "loaded_target_keys": sorted(mapped_state),
            "loaded_source_keys": sorted(source_keys),
            "missing": missing,
            "shape_mismatches": shape_mismatches,
        }

    def _slice_encoder_level(self, encoder_hidden_states, spatial_shapes, level_start_index, level):
        height = int(spatial_shapes[level, 0].item())
        width = int(spatial_shapes[level, 1].item())
        start = int(level_start_index[level].item())
        length = height * width
        features = encoder_hidden_states[:, start:start + length, :]
        return features, height, width

    def _score_levels(self, encoder_hidden_states, spatial_shapes, level_start_index):
        level_features = []
        scores = []
        shapes = []
        for head_idx, level in enumerate(self.scep_levels):
            features, height, width = self._slice_encoder_level(
                encoder_hidden_states, spatial_shapes, level_start_index, level
            )
            logits = self.scep_score_heads[head_idx](features).squeeze(-1)
            level_features.append(features)
            scores.append(logits)
            shapes.append((height, width))
        return level_features, scores, shapes

    def _make_heatmap_targets(self, scores, shapes, gt_labels_for_scep):
        heatmaps = []
        positive_count = 0
        for score, (height, width) in zip(scores, shapes):
            heatmaps.append(torch.zeros_like(score))
        if gt_labels_for_scep is None:
            return heatmaps, positive_count

        for batch_idx, target in enumerate(gt_labels_for_scep):
            boxes = target.get("boxes")
            if boxes is None or boxes.numel() == 0:
                continue
            size = target.get("size", target.get("orig_size"))
            if size is None:
                continue
            image_height = size[0].to(boxes.device).float()
            image_width = size[1].to(boxes.device).float()
            area_pixel = (boxes[:, 2] * image_width) * (boxes[:, 3] * image_height)
            small_mask = area_pixel < (32.0 * 32.0)

            small_boxes = boxes[small_mask]
            if small_boxes.numel() == 0:
                continue
            for heatmap, (height, width) in zip(heatmaps, shapes):
                xs = (small_boxes[:, 0] * width).long().clamp(0, width - 1)
                ys = (small_boxes[:, 1] * height).long().clamp(0, height - 1)
                flat_idx = ys * width + xs
                heatmap[batch_idx, flat_idx] = 1.0
                positive_count += int(flat_idx.numel())
        return heatmaps, positive_count

    def _scep_heatmap_focal_loss(self, logits, targets):
        prob = logits.sigmoid()
        pos_loss = -torch.log(prob.clamp(min=1e-6)) * ((1.0 - prob) ** 2) * targets
        neg_loss = -torch.log((1.0 - prob).clamp(min=1e-6)) * (prob ** 2) * (1.0 - targets)
        num_pos = targets.sum()
        return (pos_loss.sum() + neg_loss.sum()) / num_pos.clamp(min=1.0)

    def _compute_scep_heatmap_loss(self, scores, shapes, gt_labels_for_scep):
        heatmaps, positive_count = self._make_heatmap_targets(scores, shapes, gt_labels_for_scep)
        if positive_count == 0:
            return sum(score.sum() * 0.0 for score in scores)
        losses = []
        for score, target in zip(scores, heatmaps):
            if self.args.scep_heatmap_loss_type == "bce":
                losses.append(F.binary_cross_entropy_with_logits(score, target))
            else:
                losses.append(self._scep_heatmap_focal_loss(score, target))
        return sum(losses) / len(losses)

    def _build_small_query(self, level_features, scores):
        selected_features = []
        small_conf_parts = []
        for level_idx, (features, score) in enumerate(zip(level_features, scores)):
            topk_cfg = self.args.scep_topk_level0 if level_idx == 0 else self.args.scep_topk_level1
            k = min(int(topk_cfg), score.shape[1])
            topk_scores, topk_idx = torch.topk(score, k, dim=1)
            gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, features.shape[-1])
            selected_features.append(torch.gather(features, dim=1, index=gather_idx))
            small_conf_parts.append(topk_scores.sigmoid().mean(dim=1, keepdim=True))
        f_small = torch.cat(selected_features, dim=1)
        pool_logits = self.scep_attention_pool(f_small).squeeze(-1)
        pool_weights = F.softmax(pool_logits, dim=1)
        query_small = (pool_weights.unsqueeze(-1) * f_small).sum(dim=1)
        small_conf = torch.stack(small_conf_parts, dim=0).mean(dim=0)
        return query_small, small_conf

    def _make_count_targets(self, gt_labels_for_scep, device):
        if gt_labels_for_scep is None:
            return None
        targets = []
        for target in gt_labels_for_scep:
            labels = target.get("class_labels")
            num_objects = 0 if labels is None else int(labels.numel())
            if num_objects < 10:
                targets.append(0)
            elif num_objects < 100:
                targets.append(1)
            elif num_objects < 500:
                targets.append(2)
            else:
                targets.append(3)
        return torch.tensor(targets, dtype=torch.long, device=device)

    def _build_dq_query(self, enhanced_memory, score_logits):
        k = min(int(self.args.scep_dq_topk), score_logits.shape[1])
        topk_scores, topk_idx = torch.topk(score_logits, k, dim=1)
        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, enhanced_memory.shape[-1])
        selected_features = torch.gather(enhanced_memory, dim=1, index=gather_idx)
        pool_logits = self.scep_attention_pool(selected_features).squeeze(-1)
        pool_weights = F.softmax(pool_logits, dim=1)
        query_small = (pool_weights.unsqueeze(-1) * selected_features).sum(dim=1)
        small_conf = topk_scores.sigmoid().mean(dim=1, keepdim=True)
        return query_small, small_conf

    @staticmethod
    def _dq_multilevel_scale_hist(score_logits, spatial_shapes, level_start_index):
        """Build an image-only scale proxy from frozen DQ spatial responses.

        No annotations or pseudo labels are used. High-resolution level 0 is
        treated as small-object evidence, level 1 as medium-object evidence,
        and the remaining coarser levels as large-object evidence.
        """
        level_responses = []
        for level in range(spatial_shapes.shape[0]):
            height = int(spatial_shapes[level, 0].item())
            width = int(spatial_shapes[level, 1].item())
            start = int(level_start_index[level].item())
            response = score_logits[:, start:start + height * width].mean(dim=1)
            level_responses.append(response)
        small = level_responses[0]
        medium = level_responses[1] if len(level_responses) > 1 else small
        large_parts = level_responses[2:] if len(level_responses) > 2 else [medium]
        large = torch.stack(large_parts, dim=1).mean(dim=1)
        evidence = torch.stack([small, medium, large], dim=1).clamp(min=1e-6)
        return evidence / evidence.sum(dim=1, keepdim=True)

    def _compose_prompt_outputs(self, x_querry, query_small, small_conf, scep_warmup_factor):
        gate_input = torch.cat([x_querry, query_small, small_conf], dim=1)
        g_small = self.scep_gate(gate_input).sigmoid()
        warmup = torch.as_tensor(
            scep_warmup_factor,
            device=x_querry.device,
            dtype=x_querry.dtype,
        )
        alpha = warmup * float(self.args.scep_alpha_max) * self.scep_alpha_param.sigmoid()

        outputs = []
        residual_norms = []
        base_norms = []
        for base_module, small_module in zip(self.memory_list, self.scep_small_prompt_list):
            p_base = base_module.forward_full(x_querry)
            p_small = small_module.forward_full(query_small)
            p_small = self.scep_prompt_norm(p_small)
            residual = alpha * g_small.view(-1, 1, 1) * p_small
            p_final = p_base + residual
            outputs.append(base_module.split_prompt(p_final))
            residual_norms.append(residual.detach().norm(dim=(1, 2)).mean())
            base_norms.append(p_base.detach().norm(dim=(1, 2)).mean())

        base_norm = torch.stack(base_norms).mean()
        residual_norm = torch.stack(residual_norms).mean()
        return outputs, alpha.detach(), g_small.detach().mean(), residual_norm / base_norm.clamp(min=1e-6)

    def _compose_independent_kv_outputs(self, x_querry, query_small, scale_hist=None):
        outputs = []
        small_norms = []
        base_norms = []
        for base_module, small_module in zip(self.memory_list, self.scep_small_prompt_list):
            base_k, base_v = (
                base_module(x_querry, scale_hist)
                if self.scale_aware_prompt else base_module(x_querry)
            )
            p_small = self.scep_prompt_norm(small_module.forward_full(query_small))
            small_k, small_v = small_module.split_prompt(p_small)
            outputs.append([
                torch.cat([base_k, small_k], dim=1),
                torch.cat([base_v, small_v], dim=1),
            ])
            base_norms.append(
                torch.cat([base_k, base_v], dim=1).detach().norm(dim=(1, 2)).mean()
            )
            small_norms.append(p_small.detach().norm(dim=(1, 2)).mean())

        base_norm = torch.stack(base_norms).mean()
        small_norm = torch.stack(small_norms).mean()
        return outputs, small_norm / base_norm.clamp(min=1e-6)

    def _forward_scep(
        self,
        x_querry,
        encoder_hidden_states,
        spatial_shapes,
        level_start_index,
        gt_labels_for_scep,
        scep_warmup_factor,
    ):
        if encoder_hidden_states is None or spatial_shapes is None or level_start_index is None:
            raise ValueError("SCEP++ requires encoder_hidden_states, spatial_shapes, and level_start_index.")
        level_features, scores, shapes = self._score_levels(
            encoder_hidden_states, spatial_shapes, level_start_index
        )
        if self.args.scep_use_heatmap_loss and gt_labels_for_scep is not None:
            self.scep_heatmap_loss = self._compute_scep_heatmap_loss(scores, shapes, gt_labels_for_scep)

        query_small, small_conf = self._build_small_query(level_features, scores)
        outputs, alpha, g_small_mean, residual_ratio = self._compose_prompt_outputs(
            x_querry, query_small, small_conf, scep_warmup_factor
        )
        self.scep_debug = {
            "alpha": alpha,
            "g_small_mean": g_small_mean,
            "score0_mean": scores[0].detach().mean(),
            "score1_mean": scores[1].detach().mean(),
            "residual_ratio": residual_ratio,
        }
        return outputs

    def _forward_scep_dq(
        self,
        x_querry,
        encoder_hidden_states,
        spatial_shapes,
        level_start_index,
        gt_labels_for_scep,
        scep_warmup_factor,
        scale_hist=None,
    ):
        if encoder_hidden_states is None or spatial_shapes is None or level_start_index is None:
            raise ValueError("SCEP++ DQ-CGFE requires encoder_hidden_states, spatial_shapes, and level_start_index.")

        if self.scep_variant == "dq_independent_kv":
            self.freeze_dq_feature_extractor()
            with torch.no_grad():
                count_logits, density_feature = self.scep_counting(
                    encoder_hidden_states, spatial_shapes, level_start_index
                )
                density_levels = self.scep_multiscale(
                    density_feature, spatial_shapes.shape[0]
                )
                enhanced_memory, score_logits = self.scep_cgfe(
                    density_levels,
                    encoder_hidden_states,
                    spatial_shapes,
                    level_start_index,
                )
        else:
            count_logits, density_feature = self.scep_counting(
                encoder_hidden_states, spatial_shapes, level_start_index
            )
            density_levels = self.scep_multiscale(
                density_feature, spatial_shapes.shape[0]
            )
            enhanced_memory, _ = self.scep_cgfe(
                density_levels,
                encoder_hidden_states,
                spatial_shapes,
                level_start_index,
            )
            score_logits = self.scep_dq_score_head(enhanced_memory).squeeze(-1)

        if (
            self.scep_variant != "dq_independent_kv"
            and getattr(self.args, "scep_use_count_loss", True)
            and gt_labels_for_scep is not None
        ):
            count_targets = self._make_count_targets(gt_labels_for_scep, count_logits.device)
            if count_targets is not None:
                self.scep_aux_loss = F.cross_entropy(count_logits, count_targets)
                self.scep_aux_loss_name = "loss_scep_count"

        query_small, small_conf = self._build_dq_query(enhanced_memory, score_logits)
        dq_scale_hist = self._dq_multilevel_scale_hist(
            score_logits, spatial_shapes, level_start_index
        )
        predicted_count_bin = count_logits.detach().argmax(dim=1).float().mean()
        if self.scep_variant == "dq_independent_kv":
            outputs, small_to_base_ratio = self._compose_independent_kv_outputs(
                x_querry, query_small, dq_scale_hist
            )
            self.scep_debug = {
                "dq_score_mean": score_logits.detach().mean(),
                "count_bin_mean": predicted_count_bin,
                "base_kv_tokens": self.prompt_len // 2,
                "small_kv_tokens": int(self.args.scep_independent_prompt_len) // 2,
                "small_to_base_norm_ratio": small_to_base_ratio,
                "dq_scale_small_mean": dq_scale_hist[:, 0].detach().mean(),
                "dq_scale_medium_mean": dq_scale_hist[:, 1].detach().mean(),
                "dq_scale_large_mean": dq_scale_hist[:, 2].detach().mean(),
            }
        else:
            outputs, alpha, g_small_mean, residual_ratio = self._compose_prompt_outputs(
                x_querry, query_small, small_conf, scep_warmup_factor
            )
            warmup = torch.as_tensor(
                scep_warmup_factor,
                device=x_querry.device,
                dtype=x_querry.dtype,
            )
            self.scep_debug = {
                "alpha": alpha,
                "g_small_mean": g_small_mean,
                "dq_score_mean": score_logits.detach().mean(),
                "count_bin_mean": predicted_count_bin,
                "warmup": warmup.detach(),
                "residual_ratio": residual_ratio,
            }
        return outputs

    def forward(
        self,
        x_querry: torch.Tensor,
        encoder_hidden_states=None,
        spatial_shapes=None,
        level_start_index=None,
        gt_labels_for_scep=None,
        scep_warmup_factor=1.0,
        scale_hist=None,
    ):
        self.scep_heatmap_loss = None
        self.scep_aux_loss = None
        self.scep_aux_loss_name = "loss_scep_heatmap"
        self.scep_debug = {}
        outputs = list()
        if self.args.sparse_prompt:
            l1_norm_losses=0.0
        if self.use_scep:
            if self.scep_variant in ("dq_cgfe", "dq_independent_kv"):
                outputs = self._forward_scep_dq(
                    x_querry,
                    encoder_hidden_states,
                    spatial_shapes,
                    level_start_index,
                    gt_labels_for_scep,
                    scep_warmup_factor,
                    scale_hist,
                )
            else:
                outputs = self._forward_scep(
                    x_querry,
                    encoder_hidden_states,
                    spatial_shapes,
                    level_start_index,
                    gt_labels_for_scep,
                    scep_warmup_factor,
                )
            if self.args.sparse_prompt:
                l1_norm_losses = 0.0
                for module in self.memory_list:
                    l1_norm_losses += module.l1_regularization(self.args.lambda_l1_norm)
                l1_norm_losses += self._scep_l1_regularization(self.args.lambda_l1_norm)
                self.l1_norm_losses = l1_norm_losses
            return outputs

        for i, module in enumerate(self.memory_list):
            x = x_querry  # bsz, ndim
            if self.args.sparse_prompt:
                l1_norm_losses += module.l1_regularization(self.args.lambda_l1_norm)
            outputs.append(module(x, scale_hist) if self.scale_aware_prompt else module(x))
        if self.args.sparse_prompt:
            self.l1_norm_losses = l1_norm_losses

        return outputs
    
    def get_prompt_memory_params(self) -> torch.Tensor:
        """
        Returns all the parameters concatenated in a single tensor.
        :return: parameters tensor (??)
        """
        params = []
        for param in self._iter_prompt_fusion_params():
            params.append(param.view(-1).data.clone())
        return params
    
    def set_memory_params(self, new_params: torch.Tensor) -> None:
        """
        Sets the parameters to a given value.
        :param new_params: concatenated values to be set (??)
        """
        prompt_params = list(self._iter_prompt_fusion_params())
        assert len(prompt_params) == len(new_params), (
            f"Prompt fusion param count mismatch: {len(prompt_params)} vs {len(new_params)}"
        )
        for pp, new_param in zip(prompt_params, new_params):
            new_param = new_param.view(pp.size())
            assert pp.shape == new_param.shape, (
                f"Prompt fusion shape mismatch: {tuple(pp.shape)} vs {tuple(new_param.shape)}"
            )
            pp.data = new_param.clone()
    
