import torch
import torch.nn as nn
import torch.nn.functional as F

# ====================MSDC ====================
class DCNv4_BCHW(nn.Module):
  def __init__(self, channels, **kwargs):
      super().__init__()
      self.op = DCNv4_BLC(channels=channels, **kwargs)
  def forward(self, x):
      if x.ndim != 4:
          raise ValueError(f"DCNv4_BCHW expects BCHW input, got shape={tuple(x.shape)}")
      # DCNv4 extension on Windows typically supports CUDA only.
      # Model build/stride inference may run a CPU dummy forward; provide a safe fallback.
      if not x.is_cuda:
          return x
      b, c, h, w = x.shape
      x_blc = x.permute(0, 2, 3, 1).reshape(b, h * w, c).contiguous()
      y_blc = self.op(x_blc, (h, w))
      y = y_blc.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
      return y

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid_channels = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def get_attention_map(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attn = avg_out + max_out
        return self.sigmoid(attn)

    def forward(self, x):
        return x * self.get_attention_map(x)

class ADA(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5, n=1):
        super().__init__()
        _ = (shortcut, g, n)

        c_ = int(c2 * e)  # hidden channels
        self.cv1 = DWConv(c1, c_, k[0], 1)
        self.ca = ChannelAttention(c_)
        self.dcn0 = DCNv4_BCHW(c_)
        self.dcn_bn = nn.BatchNorm2d(c_)
        self.pwconv = nn.Conv2d(c_, c2, kernel_size=1, stride=1, padding=0, bias=False)
        self.pw_bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        z = self.ca(self.cv1(x))
        z = self.dcn_bn(self.dcn0(z))
        z = self.pw_bn(self.pwconv(z))
        return self.act(z)

class MSDC(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize a CSP bottleneck with 2 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        # +1 for global semantic branch feature
        self.cv2 = Conv((3 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(ADA(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.global_pool = nn.AvgPool2d(kernel_size=7, stride=2, padding=3)
        self.global_pw1 = nn.Conv2d(self.c, self.c, kernel_size=1, stride=1, padding=0, bias=False)
        self.global_dw_1x5 = nn.Conv2d(
            self.c, self.c, kernel_size=(1, 5), stride=1, padding=(0, 2), groups=self.c, bias=False
        )
        self.global_dw_5x1 = nn.Conv2d(
            self.c, self.c, kernel_size=(5, 1), stride=1, padding=(2, 0), groups=self.c, bias=False
        )
        self.global_dw_1x7 = nn.Conv2d(
            self.c, self.c, kernel_size=(1, 7), stride=1, padding=(0, 3), groups=self.c, bias=False
        )
        self.global_dw_7x1 = nn.Conv2d(
            self.c, self.c, kernel_size=(7, 1), stride=1, padding=(3, 0), groups=self.c, bias=False
        )
        self.global_dw_1x11 = nn.Conv2d(
            self.c, self.c, kernel_size=(1, 11), stride=1, padding=(0, 5), groups=self.c, bias=False
        )
        self.global_dw_11x1 = nn.Conv2d(
            self.c, self.c, kernel_size=(11, 1), stride=1, padding=(5, 0), groups=self.c, bias=False
        )
        self.global_pw2 = nn.Conv2d(3 * self.c, self.c, kernel_size=1, stride=1, padding=0, bias=False)
        self.global_act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        x_global = self.global_pool(y[0])
        x_global = self.global_pw1(x_global)
        x_global5 = self.global_dw_5x1(self.global_dw_1x5(x_global))
        x_global7 = self.global_dw_7x1(self.global_dw_1x7(x_global))
        x_global11 = self.global_dw_11x1(self.global_dw_1x11(x_global))
        x_global = torch.cat((x_global5, x_global7, x_global11), dim=1)
        x_global = self.global_pw2(self.global_act(x_global))
        x_global = F.interpolate(x_global, size=y[0].shape[-2:], mode="bilinear", align_corners=False)
        y.extend(m(y[-1]) for m in self.m)
        y.append(x_global)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk()."""
        y = self.cv1(x).split((self.c, self.c), 1)
        y = [y[0], y[1]]
        x_global = self.global_pool(y[0])
        x_global = self.global_pw1(x_global)
        x_global5 = self.global_dw_5x1(self.global_dw_1x5(x_global))
        x_global7 = self.global_dw_7x1(self.global_dw_1x7(x_global))
        x_global11 = self.global_dw_11x1(self.global_dw_1x11(x_global))
        x_global = torch.cat((x_global5, x_global7, x_global11), dim=1)
        x_global = self.global_pw2(self.global_act(x_global))
        x_global = F.interpolate(x_global, size=y[0].shape[-2:], mode="bilinear", align_corners=False)
        y.extend(m(y[-1]) for m in self.m)
        y.append(x_global)
        return self.cv2(torch.cat(y, 1))

# ====================CGDF ====================

class SelectiveFusion(nn.Module):
    def __init__(self, channels, num_branches=3, reduction=16):
        super().__init__()
        self.num_branches = num_branches
        mid_channels = max(channels // reduction, 16)

        # 用于生成动态权重的共享 MLP
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            # 输出通道数为 channels * num_branches，用于分配权重
            nn.Conv2d(mid_channels, channels * num_branches, kernel_size=1, bias=False)
        )

    def forward(self, xs):
        # 假设 xs 是一个包含 3 个张量的列表：[x5, x7, x11]
        b, c, h, w = xs[0].size()

        # 1. Fuse: 先简单相加，融合所有分支的信息作为判断依据
        u = sum(xs)

        # 2. Score: 生成注意力权重
        # weights 形状: (B, C * 3, 1, 1)
        weights = self.fc(u)
        # 重塑形状以应用 softmax: (B, 3, C, 1, 1) -> 这样保证 3 个分支的权重加起来为 1
        weights = weights.view(b, self.num_branches, c, 1, 1)
        weights = F.softmax(weights, dim=1)

        # 3. Select: 将权重分别乘回各个分支，并求和
        out = torch.zeros_like(xs[0])
        for i in range(self.num_branches):
            # 将对应分支的特征乘以它自己的动态权重
            out += xs[i] * weights[:, i, :, :, :]

        return out
    
class ImprovedSpatialAttention(nn.Module):
    """专门针对小目标优化的空间注意力机制 (融合 3x3, 5x5, 7x7 感受野)"""

    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        _ = (reduction, kernel_size)

        # 1. 局部高频细节
        self.dw3 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels, bias=False)

        # 2. 稍大的局部上下文
        self.dw5 = nn.Conv2d(channels, channels, kernel_size=5, stride=1, padding=2, groups=channels, bias=False)

        # 3. 扩大的感受野上下文
        self.dw7 = nn.Conv2d(channels, channels, kernel_size=7, stride=1, padding=3, groups=channels, bias=False)

        # 4. 融合层：3 个分支拼接后压缩为单通道空间注意力图
        self.proj = nn.Conv2d(3 * channels, 1, kernel_size=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(1)
        self.sigmoid = nn.Sigmoid()

    def get_attention_map(self, x):
        x3 = self.dw3(x)
        x5 = self.dw5(x)
        x7 = self.dw7(x)
        x_cat = torch.cat([x3, x5, x7], dim=1)
        out = self.proj(x_cat)
        out = self.bn(out)
        return self.sigmoid(out)

    def forward(self, x):
        return x * self.get_attention_map(x)


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid_channels = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def get_attention_map(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attn = avg_out + max_out
        return self.sigmoid(attn)

    def forward(self, x):
        return x * self.get_attention_map(x)


class SpatialChannelFusion(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.spatial_att = ImprovedSpatialAttention(channels, reduction)
        self.channel_att = ChannelAttention(channels, reduction)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x1, x2):
        main_feat = x1 + x2
        spatial_feat = self.spatial_att(main_feat)
        channel_feat = self.channel_att(main_feat)
        fused = torch.cat((main_feat, spatial_feat, channel_feat), dim=1)
        return self.fuse(fused)

class CGDF(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.spatial_att = ImprovedSpatialAttention(channels, reduction)
        self.channel_att = ChannelAttention(channels, reduction)
        hidden_channels = max(channels // reduction, 1)
        self.select_pool = nn.AdaptiveAvgPool2d(1)
        self.select_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 2 * channels, kernel_size=1, bias=True),
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        x1, x2 = x
        channel_map = self.channel_att.get_attention_map(x1)
        x3 = x2 * channel_map
        spatial_map = self.spatial_att.get_attention_map(x2)
        x4 = x1 * spatial_map
        u = x3 + x4
        b, c, _, _ = u.size()
        logits = self.select_mlp(self.select_pool(u))
        logits = logits.view(b, 2, c, 1, 1)
        weights = torch.softmax(logits, dim=1)
        alpha = weights[:, 0, :, :, :]
        beta = weights[:, 1, :, :, :]
        out = alpha * x3 + beta * x4
        return self.out_conv(out)

# ====================CED-HEAD ====================
class Detect(nn.Module):
    """YOLO Detect head for object detection models.

    This class implements the detection head used in YOLO models for predicting bounding boxes and class probabilities.
    It supports both training and inference modes, with optional end-to-end detection capabilities.

    Attributes:
        dynamic (bool): Force grid reconstruction.
        export (bool): Export mode flag.
        format (str): Export format.
        end2end (bool): End-to-end detection mode.
        max_det (int): Maximum detections per image.
        shape (tuple): Input shape.
        anchors (torch.Tensor): Anchor points.
        strides (torch.Tensor): Feature map strides.
        legacy (bool): Backward compatibility for v3/v5/v8/v9 models.
        xyxy (bool): Output format, xyxy or xywh.
        nc (int): Number of classes.
        nl (int): Number of detection layers.
        reg_max (int): DFL channels.
        no (int): Number of outputs per anchor.
        stride (torch.Tensor): Strides computed during build.
        cv2 (nn.ModuleList): Convolution layers for box regression.
        cv3 (nn.ModuleList): Convolution layers for classification.
        dfl (nn.Module): Distribution Focal Loss layer.
        one2one_cv2 (nn.ModuleList): One-to-one convolution layers for box regression.
        one2one_cv3 (nn.ModuleList): One-to-one convolution layers for classification.

    Methods:
        forward: Perform forward pass and return predictions.
        forward_end2end: Perform forward pass for end-to-end detection.
        bias_init: Initialize detection head biases.
        decode_bboxes: Decode bounding boxes from predictions.
        postprocess: Post-process model predictions.

    Examples:
        Create a detection head for 80 classes
        >>> detect = Detect(nc=80, ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = detect(x)
    """

    dynamic = False  # force grid reconstruction
    export = False  # export mode
    format = None  # export format
    max_det = 300  # max_det
    shape = None
    anchors = torch.empty(0)  # init
    strides = torch.empty(0)  # init
    legacy = False  # backward compatibility for v3/v5/v8/v9 models
    xyxy = False  # xyxy or xywh output

    def __init__(self, nc: int = 80, reg_max=16, end2end=False, ch: tuple = ()):
        """Initialize the YOLO detection layer with specified number of classes and channels.

        Args:
            nc (int): Number of classes.
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__()
        self.nc = nc  # number of classes
        self.nl = len(ch)  # number of detection layers
        self.reg_max = reg_max  # DFL channels (ch[0] // 16 to scale 4/8/12/16/20 for n/s/m/l/x)
        self.no = nc + self.reg_max * 4  # number of outputs per anchor
        self.stride = torch.zeros(self.nl)  # strides computed during build
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))  # channels
        # Context/detail enhancement branches (depthwise + dilation) like CE_Head
        self.cv2_ = nn.ModuleList(
            nn.Sequential(Conv(c2, c2, 5, g=c2, d=2), Conv(c2, c2, 3, g=c2, d=1)) for _ in ch
        )
        self.cv3_ = nn.ModuleList(
            nn.Sequential(Conv(c3, c3, 5, g=c3, d=2), Conv(c3, c3, 3, g=c3, d=1)) for _ in ch
        )
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, c2, 1)),
                Conv(c2, c2, 3),
                nn.Conv2d(c2, 4 * self.reg_max, 1),
            )
            for x in ch
        )
        self.cv3 = (
            nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    Conv(c3, c3, 3),
                    nn.Conv2d(c3, self.nc, 1),
                )
                for x in ch
            )
            if self.legacy
            else nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, self.nc, 1),
                )
                for x in ch
            )
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

        if end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

    @property
    def one2many(self):
        """Returns the one-to-many head components, here for v5/v5/v8/v9/11 backward compatibility."""
        return dict(box_head=self.cv2, cls_head=self.cv3)

    @property
    def one2one(self):
        """Returns the one-to-one head components."""
        return dict(box_head=self.one2one_cv2, cls_head=self.one2one_cv3)

    @property
    def end2end(self):
        """Checks if the model has one2one for v5/v5/v8/v9/11 backward compatibility."""
        return hasattr(self, "one2one")

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module = None, cls_head: torch.nn.Module = None
    ) -> dict[str, torch.Tensor]:
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        if box_head is None or cls_head is None:  # for fused inference
            return dict()
        bs = x[0].shape[0]  # batch size
        # First conv -> CE branch (dw5x5 d=2 + dw3x3 d=1) -> remaining head layers
        boxes_list, scores_list = [], []
        for i in range(self.nl):
            b0 = box_head[i][0](x[i])
            c0 = cls_head[i][0](x[i])
            b_enh = self.cv2_[i][0](b0) + self.cv2_[i][1](b0)
            c_enh = self.cv3_[i][0](c0) + self.cv3_[i][1](c0)
            boxes_list.append(box_head[i][1:](b_enh).view(bs, 4 * self.reg_max, -1))
            scores_list.append(cls_head[i][1:](c_enh).view(bs, self.nc, -1))
        boxes = torch.cat(boxes_list, dim=-1)
        scores = torch.cat(scores_list, dim=-1)
        return dict(boxes=boxes, scores=scores, feats=x)

    def forward(
        self, x: list[torch.Tensor]
    ) -> dict[str, torch.Tensor] | torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        preds = self.forward_head(x, **self.one2many)
        if self.end2end:
            x_detach = [xi.detach() for xi in x]
            one2one = self.forward_head(x_detach, **self.one2one)
            preds = {"one2many": preds, "one2one": one2one}
        if self.training:
            return preds
        y = self._inference(preds["one2one"] if self.end2end else preds)
        if self.end2end:
            y = self.postprocess(y.permute(0, 2, 1))
        return y if self.export else (y, preds)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode predicted bounding boxes and class probabilities based on multiple-level feature maps.

        Args:
            x (dict[str, torch.Tensor]): List of feature maps from different detection layers.

        Returns:
            (torch.Tensor): Concatenated tensor of decoded bounding boxes and class probabilities.
        """
        # Inference path
        dbox = self._get_decode_boxes(x)
        return torch.cat((dbox, x["scores"].sigmoid()), 1)

    def _get_decode_boxes(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Get decoded boxes based on anchors and strides."""
        shape = x["feats"][0].shape  # BCHW
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (a.transpose(0, 1) for a in make_anchors(x["feats"], self.stride, 0.5))
            self.shape = shape

        dbox = self.decode_bboxes(self.dfl(x["boxes"]), self.anchors.unsqueeze(0)) * self.strides
        return dbox

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        for i, (a, b) in enumerate(zip(self.one2many["box_head"], self.one2many["cls_head"])):  # from
            a[-1].bias.data[:] = 2.0  # box
            b[-1].bias.data[: self.nc] = math.log(
                5 / self.nc / (640 / self.stride[i]) ** 2
            )  # cls (.01 objects, 80 classes, 640 img)
        if self.end2end:
            for i, (a, b) in enumerate(zip(self.one2one["box_head"], self.one2one["cls_head"])):  # from
                a[-1].bias.data[:] = 2.0  # box
                b[-1].bias.data[: self.nc] = math.log(
                    5 / self.nc / (640 / self.stride[i]) ** 2
                )  # cls (.01 objects, 80 classes, 640 img)

    def decode_bboxes(self, bboxes: torch.Tensor, anchors: torch.Tensor, xywh: bool = True) -> torch.Tensor:
        """Decode bounding boxes from predictions."""
        return dist2bbox(
            bboxes,
            anchors,
            xywh=xywh and not self.end2end and not self.xyxy,
            dim=1,
        )

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        """Post-processes YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc) with last dimension
                format [x, y, w, h, class_probs].

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 6) and last
                dimension format [x, y, w, h, max_class_prob, class_index].
        """
        boxes, scores = preds.split([4, self.nc], dim=-1)
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        boxes = boxes.gather(dim=1, index=idx.repeat(1, 1, 4))
        return torch.cat([boxes, scores, conf], dim=-1)

    def get_topk_index(self, scores: torch.Tensor, max_det: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get top-k indices from scores.

        Args:
            scores (torch.Tensor): Scores tensor with shape (batch_size, num_anchors, num_classes).
            max_det (int): Maximum detections per image.

        Returns:
            (torch.Tensor, torch.Tensor, torch.Tensor): Top scores, class indices, and filtered indices.
        """
        batch_size, anchors, nc = scores.shape  # i.e. shape(16,8400,84)
        # Use max_det directly during export for TensorRT compatibility (requires k to be constant),
        # otherwise use min(max_det, anchors) for safety with small inputs during Python inference
        k = max_det if self.export else min(max_det, anchors)
        ori_index = scores.max(dim=-1)[0].topk(k)[1].unsqueeze(-1)
        scores = scores.gather(dim=1, index=ori_index.repeat(1, 1, nc))
        scores, index = scores.flatten(1).topk(k)
        idx = ori_index[torch.arange(batch_size)[..., None], index // nc]  # original index
        return scores[..., None], (index % nc)[..., None].float(), idx

    def fuse(self) -> None:
        """Remove the one2many head for inference optimization."""
        self.cv2 = self.cv3 = None

# ====================C2f—GDP====================

try:
    from timm.layers import CondConv2d as _CondConv2d
except ImportError:  # pragma: no cover
    _CondConv2d = None  # type: ignore[misc, assignment]


class DynamicConv_Single(nn.Module):
    """CondConv2d with global routing (GAP + Linear + sigmoid)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int | str = "",
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
        num_experts: int = 4,
    ):
        super().__init__()
        if _CondConv2d is None:
            raise ImportError("DynamicConv / C2f_DynamicGhost 需要 timm：pip install timm")
        self.routing = nn.Linear(in_features, num_experts)
        pad = autopad(kernel_size, None, dilation) if padding == "" else padding
        self.cond_conv = _CondConv2d(
            in_features, out_features, kernel_size, stride, pad, dilation, groups, bias, num_experts
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(x, 1).flatten(1)
        routing_weights = torch.sigmoid(self.routing(pooled))
        return self.cond_conv(x, routing_weights)


class DynamicConv(nn.Module):
    """DynamicConv_Single + BN + SiLU."""

    default_act = nn.SiLU()

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        p=None,
        g: int = 1,
        d: int = 1,
        act=True,
        num_experts: int = 4,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            DynamicConv_Single(c1, c2, kernel_size=k, stride=s, padding="", dilation=d, groups=g, num_experts=num_experts),
            nn.BatchNorm2d(c2),
            self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class GhostModule(nn.Module):
    """Dynamic Ghost：主分支 + depthwise 风格 cheap 分支（均为 DynamicConv）；ratio 须为 >=2 的整数。"""

    def __init__(
        self,
        inp: int,
        oup: int,
        kernel_size: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
        stride: int = 1,
        num_experts: int = 4,
    ):
        super().__init__()
        self.oup = oup
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels * (ratio - 1)
        self.primary_conv = DynamicConv(inp, init_channels, kernel_size, stride, num_experts=num_experts)
        self.cheap_operation = DynamicConv(
            init_channels, new_channels, dw_size, 1, g=init_channels, num_experts=num_experts
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, : self.oup, :, :]


class C3k_GhostDynamic(nn.Module):
    """C3/C3k 式 CSP，瓶颈堆叠为 GhostModule（与 C3k_GhostDynamicConv 语义一致，避免 import block）。"""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 2,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        ratio: int = 2,
        num_experts: int = 4,
    ):
        super().__init__()
        _ = (shortcut, g)
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(
            *(GhostModule(c_, c_, kernel_size=1, ratio=ratio, dw_size=k, stride=1, num_experts=num_experts) for _ in range(n))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class Bottleneck_DynamicConv(nn.Module):

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5, num_experts=4):

        super().__init__()
        _ = (shortcut, g, num_experts)
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)

        self.cv2 = GhostModule(
            c_,
            c2,
            kernel_size=1,
            dw_size=k[1],
            stride=1,
            num_experts=num_experts,
        )
        self.cv2_pw = nn.Conv2d(c_, c2, kernel_size=1, stride=1, padding=0, groups=1, bias=False)
        self.cv2_pw_bn = nn.BatchNorm2d(c2)
        self.cv2_pw_act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.cv1(x)
        return self.cv2(z) + self.cv2_pw_act(self.cv2_pw_bn(self.cv2_pw(z)))



class C2f_GDP(nn.Module):

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        ratio: int = 2,
        num_experts: int = 4,
    ):
        super().__init__()
        _ = (shortcut, g)
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck_DynamicConv(
                self.c,
                self.c,
                shortcut=shortcut,
                g=g,
                k=(k, k),
                e=0.5,
                num_experts=num_experts,
            )
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))