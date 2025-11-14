import os
import torch
import argparse

## HF imports
import diffusers
from diffusers.optimization import get_cosine_schedule_with_warmup
from diffusers import UNet2DModel
from diffusers import DDPMScheduler, DDIMScheduler
from diffusers.utils.torch_utils import randn_tensor 

import pandas as pd
import numpy as np
from torchvision import transforms
import torch.nn.functional as F
from torch import nn
from tqdm.autonotebook import tqdm

## Custom imports
from config import TrainingConfig
from transform import *
from dataset import ContourDiffDataset
from ContourDiffPipeline import ContourDiffDDPMPipeline, ContourDiffDDIMPipeline
from utils import evaluate, add_contours_to_noise

def save_checkpoint(checkpoint_path, epoch, global_step, model, optimizer, lr_scheduler,
                   noise_scheduler, config, best_loss=None):
    """
    Save a complete training checkpoint including all training state.

    Args:
        checkpoint_path: Path to save the checkpoint file (.pth)
        epoch: Current epoch number
        global_step: Current global training step
        model: The UNet model (can be DataParallel wrapped)
        optimizer: The optimizer
        lr_scheduler: The learning rate scheduler
        noise_scheduler: The diffusion noise scheduler (DDPM/DDIM)
        config: Training configuration object
        best_loss: Optional best validation loss

    Saved checkpoint contains:
        - model_state_dict: Model weights
        - optimizer_state_dict: Optimizer state (momentum, etc.)
        - lr_scheduler_state_dict: LR scheduler state
        - noise_scheduler_config: Noise scheduler configuration
        - epoch: Current epoch number
        - global_step: Current training step
        - best_loss: Best validation loss (if provided)
        - config: Training configuration dict
        - rng_state: PyTorch random number generator state
        - cuda_rng_state: CUDA random number generator state (if available)
    """
    # Handle DataParallel wrapped models
    model_to_save = model.module if hasattr(model, 'module') else model

    checkpoint = {
        'epoch': epoch,
        'global_step': global_step,
        'model_state_dict': model_to_save.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'lr_scheduler_state_dict': lr_scheduler.state_dict(),
        'noise_scheduler_config': noise_scheduler.config,
        'config': vars(config),  # Convert config object to dict
        'rng_state': torch.get_rng_state(),
    }

    # Save CUDA RNG state if available
    if torch.cuda.is_available():
        checkpoint['cuda_rng_state'] = torch.cuda.get_rng_state_all()

    # Add optional best_loss
    if best_loss is not None:
        checkpoint['best_loss'] = best_loss

    # Ensure directory exists
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    # Save checkpoint
    torch.save(checkpoint, checkpoint_path)
    print(f"✓ Checkpoint saved: {checkpoint_path}")
    print(f"  - Epoch: {epoch + 1}")
    print(f"  - Global step: {global_step}")
    if best_loss is not None:
        print(f"  - Best loss: {best_loss:.6f}")

def load_checkpoint(checkpoint_path, model, optimizer=None, lr_scheduler=None,
                   noise_scheduler=None, device='cuda', strict=True):
    """
    Load a complete training checkpoint and restore training state.

    Args:
        checkpoint_path: Path to the checkpoint file (.pth)
        model: The UNet model to load weights into (can be DataParallel wrapped)
        optimizer: The optimizer to restore state (optional)
        lr_scheduler: The LR scheduler to restore state (optional)
        noise_scheduler: The noise scheduler to restore config (optional)
        device: Device to load the checkpoint to
        strict: Whether to strictly enforce state_dict keys match

    Returns:
        checkpoint: Dictionary containing all checkpoint data
        start_epoch: Epoch to resume from
        global_step: Global step to resume from
    """
    print(f"Loading checkpoint from: {checkpoint_path}")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle DataParallel wrapped models
    model_to_load = model.module if hasattr(model, 'module') else model

    # Load model state
    model_to_load.load_state_dict(checkpoint['model_state_dict'], strict=strict)
    print(f"✓ Model weights loaded")

    # Load optimizer state
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"✓ Optimizer state loaded")

    # Load LR scheduler state
    if lr_scheduler is not None and 'lr_scheduler_state_dict' in checkpoint:
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
        print(f"✓ LR scheduler state loaded")

    # Load noise scheduler config (note: config is immutable, just for verification)
    if noise_scheduler is not None and 'noise_scheduler_config' in checkpoint:
        saved_config = checkpoint['noise_scheduler_config']
        current_config = noise_scheduler.config
        # Verify key parameters match
        if saved_config.num_train_timesteps != current_config.num_train_timesteps:
            print(f"⚠ Warning: noise_scheduler timesteps mismatch!")
            print(f"  Saved: {saved_config.num_train_timesteps}, Current: {current_config.num_train_timesteps}")

    # Restore RNG states for reproducibility
    if 'rng_state' in checkpoint:
        torch.set_rng_state(checkpoint['rng_state'])
        print(f"✓ PyTorch RNG state restored")

    if 'cuda_rng_state' in checkpoint and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng_state'])
        print(f"✓ CUDA RNG state restored")

    # Extract training state
    start_epoch = checkpoint.get('epoch', 0)
    global_step = checkpoint.get('global_step', 0)
    best_loss = checkpoint.get('best_loss', None)

    print(f"✓ Resuming from:")
    print(f"  - Epoch: {start_epoch + 1}")
    print(f"  - Global step: {global_step}")
    if best_loss is not None:
        print(f"  - Best loss: {best_loss:.6f}")

    return checkpoint, start_epoch, global_step

def main(args):
    ### Load the training config
    config = TrainingConfig(
        model_type=args.model_type,
        dataset=args.dataset,
        img_size=args.img_size,
        input_domain=args.input_domain,
        output_domain=args.output_domain,
        in_channels=args.in_channels,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        num_epochs=args.num_epochs,
        noise_step=args.noise_step,
        learning_rate=args.learning_rate,
        lr_warmup_steps=args.lr_warmup_steps,
        save_image_epochs=args.save_image_epochs,
        save_model_epochs=args.save_model_epochs,
        seed=args.seed,
        workers=args.workers,
        # device=args.device,
        generator_seed=args.generator_seed,
        contour_guided=args.contour_guided,
        contour_channel_mode=args.contour_channel_mode,
        conditional=args.conditional,
        near_guided=args.near_guided,
        near_guided_ratio=args.near_guided_ratio
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('running on {}'.format(device))

    if args.output_dir is not None:
        config.output_dir = args.output_dir
    else:
        config.output_dir = f'ContourDiff-{config.input_domain}-{config.output_domain}-{config.model_type}-{config.dataset}'    

    ### Load transform for images and contours
    train_transform_img = load_train_transform_img(config)
    train_transform_contour = load_train_transform_contour(config)
    val_transform_img = load_val_transform_img(config)
    val_transform_contour = load_val_transform_contour(config)

    ### Load the meta csv for training and validation
    ### training: output_domain (e.g. MRI)
    ### validation: input_domain (e.g. CT)
    ### The meta files can be generated by running preprocess.py
    df_train_meta = pd.read_csv(os.path.join(args.data_directory, args.output_domain_meta_path), index_col=0)
    df_val_meta = pd.read_csv(os.path.join(args.data_directory, args.input_domain_meta_path), index_col=0)

    ### Load the Dataset and DataLoader
    ### image_directory: folder includes all the images
    ### contour_directory: folder includes all the contours
    train_dataset = ContourDiffDataset(
        df_train_meta, 
        image_directory=os.path.join(args.data_directory, args.output_domain_img_folder),
        contour_directory=os.path.join(args.data_directory, args.output_domain_contour_folder),
        transform_img=train_transform_img, 
        transform_contour=train_transform_contour,
        generator_seed=config.generator_seed,
        config=config
    )
    
    val_dataset = ContourDiffDataset(
        df_val_meta, 
        image_directory=os.path.join(args.data_directory, args.input_domain_img_folder),
        contour_directory=os.path.join(args.data_directory, args.input_domain_contour_folder),
        transform_img=val_transform_img, 
        transform_contour=val_transform_contour,
        generator_seed=config.generator_seed,
        config=config
    )
    
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=config.train_batch_size, shuffle=True, num_workers=config.workers)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=config.eval_batch_size, shuffle=True, num_workers=config.workers)

    ### Load the scheduler
    if config.model_type == "ddpm":
        noise_scheduler = DDPMScheduler(num_train_timesteps=config.noise_step)
    elif config.model_type == "ddim":
        noise_scheduler = DDIMScheduler(num_train_timesteps=config.noise_step)

    ### Load the model
    if config.contour_guided:
        if config.contour_channel_mode == "single":
            model_in_channels = config.in_channels + 1
        elif config.contour_channel_mode == "multi":
            if config.near_guided:
                model_in_channels = config.in_channels + 2
        else:
            raise NotImplementedError("Options not implemented!")

    model = UNet2DModel(
        sample_size=config.img_size,  # the target image resolution
        in_channels=model_in_channels,  # the number of input channels, 3 for RGB images
        out_channels=config.in_channels,  # the number of output channels
        layers_per_block=2,  # how many ResNet layers to use per UNet block
        block_out_channels=(128, 128, 256, 256, 512, 512),  # the number of output channes for each UNet block
        down_block_types=( 
            "DownBlock2D",  # a regular ResNet downsampling block
            "DownBlock2D",
            "DownBlock2D", 
            "DownBlock2D", 
            "AttnDownBlock2D",
            "DownBlock2D",  # a ResNet downsampling block with spatial self-attention
        ), 
        up_block_types=(
            "UpBlock2D",  # a regular ResNet upsampling block
            "AttnUpBlock2D", # a ResNet upsampling block with spatial self-attention 
            "UpBlock2D",
            "UpBlock2D",
            "UpBlock2D", 
            "UpBlock2D"
          ),
    )
    # model.to(config.device)
    model = nn.DataParallel(model)
    model.to(device)

    ### Load optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=config.lr_warmup_steps,
        num_training_steps=(len(train_dataloader) * config.num_epochs),
    )

    ### Resume from checkpoint if specified
    start_epoch = 0
    global_step = 0
    best_loss = None

    if args.resume_from_checkpoint is not None:
        checkpoint, start_epoch, global_step = load_checkpoint(
            checkpoint_path=args.resume_from_checkpoint,
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            noise_scheduler=noise_scheduler,
            device=device
        )
        best_loss = checkpoint.get('best_loss', None)
        # Resume from next epoch
        start_epoch += 1
        print(f"\nResuming training from epoch {start_epoch + 1}/{config.num_epochs}\n")

    for epoch in range(start_epoch, config.num_epochs):
        ## Training
        progress_bar = tqdm(total=len(train_dataloader))
        progress_bar.set_description(f"Epoch {epoch}")

        model.train()
        epoch_step = 0  # Steps within current epoch
        
        for step, batch in enumerate(train_dataloader):
            clean_images = batch["images"]
            clean_images = clean_images.to(device)
            
            ## Sample noise to add to the images
            noise = torch.randn(clean_images.shape).to(clean_images.device)
            bs = clean_images.shape[0]
            
            ## Sample a random timestep for each image
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bs,), device=clean_images.device).long()
            
            # Add noise to the clean images according to the noise magnitude at each timestep
            # (this is the forward diffusion process)
            noisy_images = noise_scheduler.add_noise(clean_images, noise, timesteps)

            ### Add contours to guide the reverse process
            if config.contour_guided:
                noisy_images = add_contours_to_noise(noisy_images, batch, config, device)
                
            noise_pred = model(noisy_images, timesteps, return_dict=False)[0]
            
            loss = F.mse_loss(noise_pred, noise)
            loss.backward()
            
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            lr_scheduler.step()
            
            optimizer.zero_grad()

            progress_bar.update(1)
            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0], "step": global_step}
            progress_bar.set_postfix(**logs)
            global_step += 1
            epoch_step += 1

        ### Initialize the ContourDiff Pipeline
        ### Modified from diffusers.DDPMPipeline and diffusers.DDIMPipeline
        if config.model_type == "ddpm":
            pipeline = ContourDiffDDPMPipeline(unet=model.module, scheduler=noise_scheduler, data_loader=val_dataloader, external_config=config)
        elif config.model_type == "ddim":
            pipeline = ContourDiffDDIMPipeline(unet=model.module, scheduler=noise_scheduler, data_loader=val_dataloader, external_config=config)

        ### Evaluate using contours generated from input_domain images
        model.eval()

        ### Evaluate using contours generated from input_domain images
        if (epoch == 0) or (epoch + 1) % config.save_image_epochs == 0 or epoch == config.num_epochs - 1:
            if config.contour_guided:
                data_batch = next(iter(val_dataloader))
                evaluate(config, epoch + 1, pipeline, noise_step=config.noise_step, contour=True, data_batch=data_batch)
            else:
                raise NotImplementedError("Multi-channel map is not implemented")

        ### Save checkpoints
        if (epoch == 0) or (epoch + 1) % config.save_model_epochs == 0 or epoch == config.num_epochs - 1:
            # Save complete training checkpoint (.pth format)
            if args.overwrite:
                checkpoint_path = os.path.join(config.output_dir, "checkpoint_latest.pth")
            else:
                checkpoint_path = os.path.join(config.output_dir, f"checkpoint_epoch_{epoch + 1}.pth")

            save_checkpoint(
                checkpoint_path=checkpoint_path,
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                noise_scheduler=noise_scheduler,
                config=config,
                best_loss=best_loss
            )

            # Also save diffusers pipeline format for inference compatibility
            if args.overwrite:
                pipeline.save_pretrained(os.path.join(config.output_dir, f"model"))
            else:
                pipeline.save_pretrained(os.path.join(config.output_dir, f"model_epoch_{epoch + 1}"))

if __name__ == "__main__":
    # Parse args:
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--dataset', type=str, default=None, help="name of the dataset")
    parser.add_argument('--model_type', type=str, default="ddpm", choices=["ddpm", "ddim"], help="type of diffusion models (ddpm or ddim)")
    parser.add_argument('--img_size', type=int, default=256, help="size of the input images")
    parser.add_argument('--train_batch_size', type=int, default=4, help="training batch size")
    parser.add_argument('--eval_batch_size', type=int, default=16, help="validation batch size")
    parser.add_argument('--num_epochs', type=int, default=400, help="number of epochs for training")
    parser.add_argument('--noise_step', type=int, default=1000, help="maximum number of steps to add noise during training")
    parser.add_argument('--learning_rate', type=float, default=1e-4, help="initial learning rate used for training")
    parser.add_argument('--lr_warmup_steps', type=int, default=500, help="number of steps to warmup the training")
    parser.add_argument('--save_image_epochs', type=int, default=20, help="frequency to save the translated samples")
    parser.add_argument('--save_model_epochs', type=int, default=20, help="frequency to save the model checkpoints")
    parser.add_argument('--overwrite', action='store_true', help="overwrite previous checkpoints if specified, otherwise, save checkpoints separately")
    parser.add_argument('--output_dir', type=str, default=None, help="directory to save the output samples and checkpoints. If not specified, it will use the default name as ContourDiff-{input_domain}-{output_domain}-{model_type}-{dataset}")
    parser.add_argument('--resume_from_checkpoint', type=str, default=None, help="path to checkpoint file (.pth) to resume training from. This will restore model, optimizer, scheduler, and training state")
    parser.add_argument('--seed', type=int, default=0, help="seeds for random noise generator")
    parser.add_argument('--workers', type=int, default=0, help="number of workers")
    # parser.add_argument('--device', type=str, default="cuda:0", help="gpu to use")
    parser.add_argument('--generator_seed', type=int, default=42, help="seed to ensure identical transformation applying to images and contours")
    parser.add_argument('--contour_guided', action='store_true', help="enable contour guided diffusion if specified")
    parser.add_argument('--contour_channel_mode', type=str, default="single", help="number of channels for the contour")
    parser.add_argument('--conditional', action='store_true', help="if adding other conditions (except from contours) to generate images")
    
    parser.add_argument('--data_directory', type=str, required=True, help="directory of the dataset")
    parser.add_argument('--input_domain', type=str, required=True, help="name of the input domain (e.g. CT)")
    parser.add_argument('--output_domain', type=str, required=True, help="name of the output domain (e.g. MRI)")
    parser.add_argument('--input_domain_img_folder', type=str, required=True, help="name of the folder containing images from input domain (e.g. CT)")
    parser.add_argument('--input_domain_contour_folder', type=str, required=True, help="name of the folder containing contours from input domain (e.g. CT)")
    parser.add_argument('--output_domain_img_folder', type=str, required=True, help="name of the folder containing images from output domain (e.g. MRI)")
    parser.add_argument('--output_domain_contour_folder', type=str, required=True, help="name of the folder containing contours from output domain (e.g. MRI)")
    parser.add_argument('--input_domain_meta_path', type=str, required=True, help="path of input domain meta under data_directory")
    parser.add_argument('--output_domain_meta_path', type=str, required=True, help="path of output domain meta under data_directory")
    parser.add_argument('--in_channels', type=int, default=1, help="name of the channels for input image")
    parser.add_argument("--near_guided", action="store_true", help="enable guidance from adjacent slice")
    parser.add_argument("--near_guided_ratio", type=int, default=0.2, help="probability to add adjacent slice guidance")

    args = parser.parse_args()

    main(args)

