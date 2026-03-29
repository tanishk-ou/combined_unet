"""Inference script for predictions on new images."""
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pathlib import Path
from torchvision import transforms

from config import Config
from models.encoder import create_encoder
from models import CombinedUNetModel


class Predictor:
    """Runs inference using a trained multi-task model."""

    def __init__(self, checkpoint_path: str, config_path: str = "config/config.yaml",
                 device: str = "cuda:0") -> None:
        self.config = Config(config_path)
        self.device = device
        self.input_size = self.config['dataset']['input_size']

        encoder = create_encoder(
            encoder_type=self.config['model']['encoder_type'],
            pretrained=False,
            device=device
        )

        self.model = CombinedUNetModel(
            encoder=encoder,
            num_classes=self.config['model']['num_classes']
        ).to(device)

        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=self.config['dataset'].get('normalize_mean', [0.4700, 0.4468, 0.4076]),
                std=self.config['dataset'].get('normalize_std', [0.2692, 0.2646, 0.2801])
            )
        ])

    @torch.no_grad()
    def predict(self, image_path: str) -> dict:
        image = Image.open(image_path).convert("RGB")
        original_size = image.size

        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        seg_logits, enh_output = self.model(input_tensor)

        enhanced_image = enh_output[0].cpu().clamp(0, 1)
        seg_mask = seg_logits[0].argmax(dim=0).cpu()
        seg_prob = F.softmax(seg_logits[0], dim=0).cpu()

        return {
            'enhanced_image': enhanced_image,
            'segmentation_mask': seg_mask,
            'segmentation_prob': seg_prob,
            'original_size': original_size
        }

    def predict_batch(self, image_paths: list) -> list:
        return [self.predict(path) for path in image_paths]

    @staticmethod
    def save_enhanced_image(enhanced_tensor: torch.Tensor, output_path: str) -> None:
        enhanced_np = enhanced_tensor.permute(1, 2, 0).numpy()
        enhanced_np = (enhanced_np * 255).astype(np.uint8)
        Image.fromarray(enhanced_np).save(output_path)

    @staticmethod
    def save_segmentation_mask(mask_tensor: torch.Tensor, output_path: str,
                              colormap: str = "viridis") -> None:
        import matplotlib.pyplot as plt
        mask_np = mask_tensor.numpy()
        plt.figure(figsize=(10, 8))
        plt.imshow(mask_np, cmap=colormap)
        plt.colorbar(label='Class')
        plt.title('Segmentation Mask')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference for multi-task low-light model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config")
    parser.add_argument("--image", type=str, help="Single image path")
    parser.add_argument("--image_dir", type=str, help="Directory of images")
    parser.add_argument("--output_dir", type=str, default="./predictions", help="Output directory")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device")
    parser.add_argument("--save_enhanced", action="store_true", help="Save enhanced images")
    parser.add_argument("--save_mask", action="store_true", help="Save segmentation masks")

    args = parser.parse_args()

    predictor = Predictor(args.checkpoint, args.config, args.device)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.image:
        results = [predictor.predict(args.image)]
        image_paths = [args.image]
    elif args.image_dir:
        image_dir = Path(args.image_dir)
        image_paths = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))
        results = predictor.predict_batch([str(p) for p in image_paths])
    else:
        raise ValueError("Provide either --image or --image_dir")

    for image_path, result in zip(image_paths, results):
        stem = Path(image_path).stem

        if args.save_enhanced:
            output_path = Path(args.output_dir) / f"{stem}_enhanced.jpg"
            predictor.save_enhanced_image(result['enhanced_image'], str(output_path))
            print(f"Saved enhanced image: {output_path}")

        if args.save_mask:
            output_path = Path(args.output_dir) / f"{stem}_mask.png"
            predictor.save_segmentation_mask(result['segmentation_mask'], str(output_path))
            print(f"Saved segmentation mask: {output_path}")

        torch.save({
            'enhanced_image': result['enhanced_image'],
            'segmentation_mask': result['segmentation_mask'],
            'segmentation_prob': result['segmentation_prob']
        }, Path(args.output_dir) / f"{stem}_predictions.pt")


if __name__ == "__main__":
    main()
