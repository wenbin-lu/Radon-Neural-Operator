import torch
import torch.nn.functional as F
from .utils import fourier_filter, get_pad_width

class Radon(torch.nn.Module):
    def __init__(self, thetas=[0, torch.pi], circle=False, filter_name="ramp", device="cuda"):
        super(Radon, self).__init__()
        self.n_angles = len(thetas)
        self.circle = circle
        self.filter_name = filter_name
        self.device = device
        self.thetas = torch.tensor(thetas[:, None, None], dtype=torch.float32).to(device)

    def forward(self, image):
        """Apply radon transformation on input image.

        Args:
            image (torch.tensor, (bzs, c, H, W)): input image

        Returns:
            out (torch.tensor, (bzs, c, max(H,W), angles)): sinogram
        """
        batch_size, _, height, width = image.shape
        cos_angles, sin_angles = self.thetas.cos(), self.thetas.sin()
        
        # Maximum size for projection
        max_size = max(height, width)
        if not self.circle:
            # Compute padding separately
            pad_width = get_pad_width(max_size)
            padded_height = int(torch.ceil(torch.tensor((2**0.5) * height)))
            padded_width = int(torch.ceil(torch.tensor((2**0.5) * width)))
            padded_height = int(torch.ceil(torch.tensor((2**0.5) * height)))
            padded_width = int(torch.ceil(torch.tensor((2**0.5) * width)))
            new_img = F.pad(
                image,
                pad=[pad_width[1][0], pad_width[1][1], pad_width[0][0], pad_width[0][1]],
                mode="constant",
                value=0,
            )
        else:
            new_img = image
            padded_height, padded_width = height, width

        rotated_images = []
        for cos_al, sin_al in zip(cos_angles, sin_angles):
            theta = (
                torch.tensor([[cos_al, sin_al, 0], [-sin_al, cos_al, 0]], dtype=torch.float32)
                .unsqueeze(0)
                .to(self.device)
            )
            # Use rectangular size for grid generation
            grid = F.affine_grid(
                theta, 
                torch.Size([1, 1, padded_height, padded_width]), 
                align_corners=True
            )
            rotated_img = F.grid_sample(
                new_img, 
                grid.repeat(batch_size, 1, 1, 1), 
                align_corners=True
            )
            # Sum along width or height depending on max dimension
            rotated_images.append(rotated_img.sum(2 if height > width else 3))
            rotated_images.append(rotated_img.sum(2 if height > width else 3))

        out_fl = torch.stack(rotated_images, dim=2)
        out_fl = out_fl.permute(0, 1, 3, 2)
        return out_fl

    def filter_backprojection(self, sinogram, original_shape):
        """Apply filtered backprojection on sinogram.

        Args:
            sinogram (torch.tensor, (bzs, c, max(H,W), angles)): sinogram
            original_shape (tuple): (H, W) of the original image

        Returns:
            out (torch.tensor, (bzs, c, H, W)): reconstructed image
        """
        bsz, channel, det_count, _ = sinogram.shape
        orig_height, orig_width = original_shape
        cos_angles, sin_angles = self.thetas.cos(), self.thetas.sin()

        # 滤波
        projection_size_padded = max(64, int(2 ** (2 * torch.tensor(det_count)).float().log2().ceil()))
        pad_width_sino = projection_size_padded - det_count
        if self.filter_name is not None:
            filter = fourier_filter(name=self.filter_name, size=projection_size_padded, device=self.device)
            padded_input = F.pad(sinogram, [0, 0, 0, pad_width_sino], mode="constant", value=0)
            projection = torch.fft.fft(padded_input, dim=2) * filter[:, None]
            radon_filtered = torch.real(torch.fft.ifft(projection, dim=2))[:, :, :det_count, :]
        else:
            radon_filtered = sinogram

        # 重建到原始矩形尺寸
        reconstructed = torch.zeros((bsz, channel, orig_height, orig_width), device=self.device)
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, orig_height, device=self.device),
            torch.linspace(-1, 1, orig_width, device=self.device),
            indexing="ij"
        )
        y_grid = torch.linspace(-1, 1, self.n_angles, device=self.device)

        for i, (cos_al, sin_al, y_colume) in enumerate(zip(cos_angles, sin_angles, y_grid)):
            tgrid = (grid_x * cos_al - grid_y * sin_al).unsqueeze(0).unsqueeze(-1)
            y = torch.ones_like(tgrid) * y_colume
            grid = torch.cat((y, tgrid), dim=-1).to(self.device)  # 确保 grid 在正确设备上
            rotated_img = F.grid_sample(
                radon_filtered, 
                grid.repeat(bsz, 1, 1, 1), 
                mode="bilinear", 
                padding_mode="zeros", 
                align_corners=True
            )
            reconstructed += rotated_img.view(bsz, channel, orig_height, orig_width)

        # 归一化
        reconstructed = reconstructed * torch.pi / (2 * self.n_angles)
        
        # 如果 circle=True，应用圆形掩码但不裁剪
        if self.circle:
            reconstruction_circle = (grid_x**2 + grid_y**2) <= 1
            reconstructed_circle = reconstruction_circle.repeat(bsz, channel, 1, 1).to(self.device)
            reconstructed[reconstructed_circle == 0] = 0.0

        return reconstructed