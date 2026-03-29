"""Training script for multi-task low-light enhancement and segmentation."""
import argparse
import copy
import torch
from torch import optim
from torch.amp import autocast, GradScaler
from tqdm.auto import tqdm

from config import Config
from models.encoder import create_encoder
from models import CombinedUNetModel
from datasets import create_dataloader
from losses import MultiTaskLoss, AdaptiveGradientClipping
from train_utils import set_seed, setup_logging, CheckpointManager


def train_epoch(model, dataloader, loss_fn, optimizer, scaler,
                config, device, epoch, backbone_params, logger) -> dict:
    model.train()

    epoch_seg_dark = 0.0
    epoch_enh_dark = 0.0
    epoch_seg_normal = 0.0
    epoch_enh_normal = 0.0
    steps = 0
    accumulation_steps = config['training']['accumulation_steps']
    num_batches = len(dataloader)

    loop = tqdm(dataloader, desc=f'Epoch {epoch}')

    for ll_images, n_images, n_images_loss, masks in loop:
        steps += 1
        ll_images = ll_images.to(device)
        n_images = n_images.to(device)
        n_images_loss = n_images_loss.to(device)
        masks = masks.to(device)

        with autocast(device):
            seg_dark, enh_dark = model(ll_images)
            seg_normal, enh_normal = model(n_images)

            loss_dict = loss_fn(
                seg_dark=seg_dark,
                seg_normal=seg_normal,
                enh_dark=enh_dark,
                enh_normal=enh_normal,
                normal_image=n_images_loss,
                masks=masks
            )

            total_loss_scaled = loss_dict['total_loss'] / accumulation_steps

        loop.set_postfix({
            'Enh': f"{loss_dict['enh_loss'].item():.4f}",
            'Seg': f"{loss_dict['seg_loss'].item():.4f}"
        })

        scaler.scale(total_loss_scaled).backward()

        if steps == accumulation_steps:
            scaler.unscale_(optimizer)

            if config['gradient_clipping']['enabled']:
                clip_norm = AdaptiveGradientClipping.get_clip_norm(epoch)
                torch.nn.utils.clip_grad_norm_(backbone_params, max_norm=clip_norm)

            scaler.step(optimizer)
            scaler.update()
            steps = 0
            optimizer.zero_grad()

        epoch_seg_dark += loss_dict['seg_dark_loss'].item() / num_batches
        epoch_enh_dark += loss_dict['enh_dark_loss'].item() / num_batches
        epoch_seg_normal += loss_dict['seg_normal_loss'].item() / num_batches
        epoch_enh_normal += loss_dict['enh_normal_loss'].item() / num_batches

    epoch_loss = (epoch_seg_dark + epoch_enh_dark) + 0.1 * (epoch_enh_normal + epoch_seg_normal)

    return {
        'epoch_loss': epoch_loss,
        'seg_dark_loss': epoch_seg_dark,
        'enh_dark_loss': epoch_enh_dark,
        'seg_normal_loss': epoch_seg_normal,
        'enh_normal_loss': epoch_enh_normal,
    }


def main(config_path: str = "config/config.yaml", resume_from: str = None) -> None:
    config = Config(config_path)
    device = config['device']

    set_seed(config['seed'])
    logger = setup_logging(
        log_dir=config['logging']['log_dir'],
        log_level=config['logging']['log_level']
    )
    checkpoint_manager = CheckpointManager(
        save_dir=config['checkpoint']['save_dir'],
        keep_last_k=config['checkpoint']['keep_last_k']
    )

    logger.info("=" * 60)
    logger.info("Low-Light Multi-Task UNet Training")
    logger.info("=" * 60)

    encoder = create_encoder(
        encoder_type=config['model']['encoder_type'],
        pretrained=config['model']['encoder_pretrained'],
        device=device
    )

    model = CombinedUNetModel(
        encoder=encoder,
        num_classes=config['model']['num_classes']
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: {total_params:,} total params, {trainable_params:,} trainable")

    dataset, dataloader = create_dataloader(
        dark_path=config['dataset']['dark_path'],
        normal_path=config['dataset']['normal_path'],
        segmentation_path=config['dataset']['segmentation_path'],
        batch_size=config['training']['batch_size'],
        num_workers=config['dataset']['num_workers'],
        prefetch_factor=config['dataset']['prefetch_factor'],
        input_size=config['dataset']['input_size']
    )

    logger.info(f"Dataset: {len(dataset)} samples, {len(dataloader)} batches")

    backbone_params = model.get_backbone_parameters()
    decoder_params = model.get_decoder_parameters()

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': config['optimizer']['encoder_lr']},
        {'params': decoder_params, 'lr': config['optimizer']['decoder_lr']}
    ], weight_decay=config['optimizer']['weight_decay'])

    logger.info(
        f"Optimizer: AdamW | backbone_lr={config['optimizer']['encoder_lr']}, "
        f"decoder_lr={config['optimizer']['decoder_lr']}, "
        f"weight_decay={config['optimizer']['weight_decay']}"
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['scheduler']['T_max'],
        eta_min=config['scheduler']['eta_min']
    )

    loss_fn = MultiTaskLoss(
        ssim_weight=config['losses']['ssim_weight'],
        mae_weight=config['losses']['mae_weight'],
        seg_dark_weight=config['losses']['seg_dark_weight'],
        seg_normal_weight=config['losses']['seg_normal_weight'],
        enh_dark_weight=config['losses']['enh_dark_weight'],
        enh_normal_weight=config['losses']['enh_normal_weight'],
        device=device
    )

    scaler = GradScaler(device)

    starting_epoch = config['training']['starting_epoch']
    best_loss = float('inf')
    best_model = None
    no_improvement = 0

    if resume_from:
        logger.info(f"Resuming from checkpoint: {resume_from}")
        ckpt = checkpoint_manager.load(
            resume_from, model, device,
            optimizer=optimizer, scheduler=scheduler, scaler=scaler
        )
        starting_epoch = ckpt['epoch'] + 1
        best_loss = ckpt['metrics'].get('best_loss', float('inf'))
        logger.info(f"Resumed at epoch {starting_epoch}, best_loss={best_loss:.6f}")
    elif starting_epoch > 0:
        logger.info(f"Advancing scheduler to epoch {starting_epoch}")
        for _ in range(starting_epoch):
            optimizer.zero_grad()
            optimizer.step()
            scheduler.step()

    patience = config['early_stopping']['patience']
    total_epochs = config['training']['epochs']

    logger.info(f"Training: epochs {starting_epoch}-{total_epochs}, patience={patience}")
    logger.info("-" * 60)

    for epoch in range(starting_epoch, total_epochs):
        metrics = train_epoch(
            model=model,
            dataloader=dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scaler=scaler,
            config=config,
            device=device,
            epoch=epoch,
            backbone_params=backbone_params,
            logger=logger
        )

        scheduler.step()

        epoch_loss = metrics['epoch_loss']
        is_best = epoch_loss < best_loss

        if is_best:
            best_loss = epoch_loss
            best_model = copy.deepcopy(model.state_dict())
            no_improvement = 0
        else:
            no_improvement += 1

        logger.info(
            f"Epoch {epoch}: "
            f"LL_Seg={metrics['seg_dark_loss']:.6f}, "
            f"LL_Enh={metrics['enh_dark_loss']:.6f}, "
            f"Seg={metrics['seg_normal_loss']:.6f}, "
            f"Enh={metrics['enh_normal_loss']:.6f}, "
            f"EpochLoss={epoch_loss:.6f} "
            f"{'* BEST' if is_best else ''} "
            f"[{no_improvement}/{patience}]"
        )

        if epoch % config['checkpoint']['save_frequency'] == 0:
            metrics['best_loss'] = best_loss
            checkpoint_manager.save(
                model, epoch, metrics,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                is_best=is_best
            )

        if no_improvement >= patience:
            logger.info(f"Early stopping at epoch {epoch} (patience={patience})")
            break

    logger.info("-" * 60)

    if best_model is not None:
        model.load_state_dict(best_model)

    torch.save(model.state_dict(), "unet.pth")
    torch.save(model.encoder.base.state_dict(), "encoder.pth")

    logger.info(f"Training completed. Best loss: {best_loss:.6f}")
    logger.info("Saved: unet.pth, encoder.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train multi-task low-light enhancement model")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from")

    args = parser.parse_args()
    main(config_path=args.config, resume_from=args.resume)
