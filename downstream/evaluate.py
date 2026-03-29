"""Evaluation script for the ELLAR action recognition benchmark.

Supports two modes:
  1. **Inference only**: Load a trained classifier checkpoint and evaluate.
  2. **Full pipeline**: Build classifier from UNet encoder, train on ELLAR, evaluate.

Usage:
    # Inference with pretrained classifier
    python -m downstream.evaluate \\
        --checkpoint checkpoints/ellar/best_classifier_linear_attention.pt \\
        --data-dir /path/to/ELLAR \\
        --device cuda:0

    # Full training pipeline from encoder
    python -m downstream.evaluate \\
        --encoder-checkpoint checkpoints/ll_encoder_multi_task(299).pt \\
        --data-dir /path/to/ELLAR \\
        --train \\
        --device cuda:0
"""
import argparse
import torch
from pathlib import Path

from .video_classifier import ResNetVideoClassifier


def load_classifier(
    checkpoint_path: str,
    num_classes: int = 12,
    aggregation: str = "attention",
    head_type: str = "linear",
    device: str = "cuda:0",
) -> ResNetVideoClassifier:
    """Load a trained ResNetVideoClassifier from a full state dict checkpoint.

    The checkpoint is expected to contain the complete model state dict
    (backbone + attention + head), as saved during ELLAR training.

    Args:
        checkpoint_path: Path to the classifier ``.pt`` file.
        num_classes: Number of action classes.
        aggregation: Temporal aggregation method used during training.
        head_type: Classification head type used during training.
        device: Device to load onto.

    Returns:
        The loaded model in eval mode.
    """
    model = ResNetVideoClassifier(
        num_classes=num_classes,
        head_type=head_type,
        aggregation=aggregation,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    return model.to(device).eval()


def build_from_encoder(
    encoder_checkpoint: str,
    num_classes: int = 12,
    aggregation: str = "attention",
    head_type: str = "linear",
    device: str = "cuda:0",
) -> ResNetVideoClassifier:
    """Build a fresh classifier from the pretrained UNet encoder.

    This initializes the backbone from the multi-task encoder weights
    and randomly initializes the attention and head layers for training.

    Args:
        encoder_checkpoint: Path to the encoder ``.pt`` file containing
            ``'resnet_state'`` key.
        num_classes: Number of action classes.
        aggregation: Temporal aggregation method.
        head_type: Classification head type.
        device: Device to load onto.

    Returns:
        The model with loaded encoder weights, ready for fine-tuning.
    """
    model = ResNetVideoClassifier(
        num_classes=num_classes,
        head_type=head_type,
        aggregation=aggregation,
    )
    model.load_encoder_weights(encoder_checkpoint, device=device)
    return model.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate on the ELLAR action recognition benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Inference with pretrained classifier
  python -m downstream.evaluate \\
      --checkpoint checkpoints/ellar/best_classifier_linear_attention.pt \\
      --data-dir /path/to/ELLAR

  # Full training from encoder
  python -m downstream.evaluate \\
      --encoder-checkpoint checkpoints/ll_encoder_multi_task(299).pt \\
      --data-dir /path/to/ELLAR --train
        """,
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to trained classifier checkpoint (for inference mode)"
    )
    parser.add_argument(
        "--encoder-checkpoint", type=str, default=None,
        help="Path to UNet encoder checkpoint (for training mode)"
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Path to ELLAR dataset root directory"
    )
    parser.add_argument("--train", action="store_true", help="Run full training pipeline")
    parser.add_argument("--num-classes", type=int, default=12, help="Number of action classes")
    parser.add_argument("--aggregation", type=str, default="attention",
                        choices=["mean", "max", "attention"], help="Temporal aggregation method")
    parser.add_argument("--head-type", type=str, default="linear",
                        choices=["linear", "mlp"], help="Classification head type")
    parser.add_argument("--clip-length", type=int, default=32, help="Frames per video clip")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device")

    args = parser.parse_args()

    if args.train:
        if not args.encoder_checkpoint:
            raise ValueError("--encoder-checkpoint is required for training mode")
        if not args.data_dir:
            raise ValueError("--data-dir is required for training mode")

        print(f"Building classifier from encoder: {args.encoder_checkpoint}")
        model = build_from_encoder(
            args.encoder_checkpoint,
            num_classes=args.num_classes,
            aggregation=args.aggregation,
            head_type=args.head_type,
            device=args.device,
        )
        print(f"Model built. Ready to train on ELLAR at: {args.data_dir}")
        print(f"  Aggregation: {args.aggregation}")
        print(f"  Head: {args.head_type}")
        print(f"  Clip length: {args.clip_length} frames")
        print(f"  Classes: {args.num_classes}")
        # Training loop would go here — dataset loading, optimizer, etc.
        print("\nNote: Full training loop not yet implemented in this script.")
        print("See docs/ELLAR.md for training details and hyperparameters.")

    else:
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for inference mode")

        print(f"Loading classifier from: {args.checkpoint}")
        model = load_classifier(
            args.checkpoint,
            num_classes=args.num_classes,
            aggregation=args.aggregation,
            head_type=args.head_type,
            device=args.device,
        )

        total_params = sum(p.numel() for p in model.parameters())
        print(f"Model loaded: {total_params:,} parameters")
        print(f"  Aggregation: {args.aggregation}")
        print(f"  Head: {args.head_type}")
        print(f"  Classes: {args.num_classes}")

        if args.data_dir:
            print(f"\nEvaluating on ELLAR at: {args.data_dir}")
            # Evaluation loop would go here
            print("Note: Dataset evaluation loop not yet implemented.")
            print("See docs/ELLAR.md for evaluation details.")
        else:
            print("\nNo --data-dir provided. Model loaded successfully.")
            print("Provide --data-dir to run evaluation on ELLAR.")

        print("\n" + "=" * 60)
        print("Best reported results (attention aggregation, linear head):")
        print("=" * 60)
        print(f"  {'Subset':<25} {'Top-1':>8} {'Top-5':>8}")
        print(f"  {'-'*25} {'-'*8} {'-'*8}")
        print(f"  {'Full Dataset':<25} {'56.62%':>8} {'81.43%':>8}")
        print(f"  {'Low-Light (LL)':<25} {'88.11%':>8} {'99.20%':>8}")
        print(f"  {'Extreme Low-Light (ELL)':<25} {'23.19%':>8} {'62.57%':>8}")


if __name__ == "__main__":
    main()
