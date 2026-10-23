"""
Three networks, sharing the same building blocks:

    mode="imu"   : IMU window + depth change            -> motion
    mode="cam"   : two camera frames                    -> motion
    mode="fused" : frames + IMU window + depth change   -> motion

Output: 6 numbers (normalised): 3 translations + 3 rotations, robot frame.
"""
import torch
import torch.nn as nn
import torchvision


class ImuEncoder(nn.Module):
    """1D CNN over the 50 IMU readings (6 channels)."""

    def __init__(self, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(6, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 5, padding=2, stride=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, out_dim, 5, padding=2, stride=2), nn.BatchNorm1d(out_dim), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.out_dim = out_dim

    def forward(self, x):          # x: (B, 6, 50)
        return self.net(x)


class CamEncoder(nn.Module):
    """ResNet-18 (ImageNet-pretrained).
    in_ch=2: (frame i, frame i+5)   in_ch=3: (frame i, frame i+5, difference) -> uses
    the pretrained first layer as is (it expects 3 channels)."""

    def __init__(self, pretrained=True, in_ch=3):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        if in_ch != 3:
            old = r.conv1.weight.data.clone()                  # (64, 3, 7, 7)
            r.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                r.conv1.weight.copy_(old.mean(1, keepdim=True).repeat(1, in_ch, 1, 1))
        r.fc = nn.Identity()
        self.net = r
        self.out_dim = 512

    def forward(self, x):          # x: (B, 2, 128, 160)
        return self.net(x)


class VIONet(nn.Module):
    def __init__(self, mode="fused", pretrained=True, in_ch=3, modality_dropout=0.0):
        """modality_dropout (fused only): during training, for this fraction of samples
        hide the camera OR the IMU features, so the network learns to use both sensors
        instead of leaning on one."""
        super().__init__()
        assert mode in ("imu", "cam", "fused")
        self.mode = mode
        self.modality_dropout = modality_dropout
        dim = 0
        if mode in ("cam", "fused"):
            self.cam = CamEncoder(pretrained, in_ch)
            dim += self.cam.out_dim
        if mode in ("imu", "fused"):
            self.imu = ImuEncoder()
            dim += self.imu.out_dim + 1             # +1 for depth change
        self.head = nn.Sequential(
            nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 6),
        )

    def forward(self, img, imu, dd):
        f_cam = self.cam(img) if self.mode in ("cam", "fused") else None
        f_imu = torch.cat([self.imu(imu), dd[:, None]], dim=1) if self.mode in ("imu", "fused") else None

        if self.mode == "fused" and self.training and self.modality_dropout > 0:
            B = f_cam.shape[0]
            u = torch.rand(B, 1, device=f_cam.device)
            p = self.modality_dropout
            drop_cam = (u < p / 2).float()                 # hide camera for p/2 of samples
            drop_imu = ((u >= p / 2) & (u < p)).float()    # hide IMU for another p/2
            f_cam = f_cam * (1 - drop_cam)
            f_imu = f_imu * (1 - drop_imu)

        feats = [f for f in (f_cam, f_imu) if f is not None]
        return self.head(torch.cat(feats, dim=1))

    def param_groups(self, lr, backbone_lr_scale):
        """Lower learning rate for the pretrained camera backbone (less overfitting)."""
        cam = list(self.cam.parameters()) if hasattr(self, "cam") else []
        cam_ids = {id(q) for q in cam}
        rest = [q for q in self.parameters() if id(q) not in cam_ids]
        groups = [{"params": rest, "lr": lr}]
        if cam:
            groups.append({"params": cam, "lr": lr * backbone_lr_scale})
        return groups


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")