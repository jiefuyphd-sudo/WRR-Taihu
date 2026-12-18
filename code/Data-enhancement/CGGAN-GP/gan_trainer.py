import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import json
from datetime import datetime


class CGANTrainer:
    """Conditional Generative Adversarial Network (CGAN) Trainer"""

    def __init__(self, generator, discriminator, data_processor, config):
        """
        Initialize the trainer

        Args:
            generator: Generator model
            discriminator: Discriminator model
            data_processor: Data processor instance
            config: Training configuration dictionary
        """
        self.generator = generator
        self.discriminator = discriminator
        self.data_processor = data_processor
        self.config = config

        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # Move models to device
        self.generator.to(self.device)
        self.discriminator.to(self.device)

        # Optimizers - using balanced learning rates
        self.g_optimizer = optim.Adam(
            self.generator.parameters(),
            lr=config.get('g_lr', 0.0002),
            betas=(config.get('beta1', 0.5), config.get('beta2', 0.999))
        )
        self.d_optimizer = optim.Adam(
            self.discriminator.parameters(),
            lr=config.get('d_lr', 0.0002),
            betas=(config.get('beta1', 0.5), config.get('beta2', 0.999))
        )

        # Learning rate schedulers - frequent adjustments
        self.g_scheduler = optim.lr_scheduler.StepLR(self.g_optimizer, step_size=500, gamma=0.95)
        self.d_scheduler = optim.lr_scheduler.StepLR(self.d_optimizer, step_size=500, gamma=0.95)

        # Loss functions - using BCEWithLogitsLoss since the discriminator outputs logits
        self.criterion = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()

        # Training history
        self.g_losses = []
        self.d_losses = []
        self.gp_losses = []

        # Create save directory
        self.save_dir = config.get('save_dir', 'checkpoints')
        os.makedirs(self.save_dir, exist_ok=True)

        # Data generation ratio
        self.generation_ratio = config.get('generation_ratio', 4)

    def train_epoch(self, train_loader, epoch):
        """Train for one epoch"""
        self.generator.train()
        self.discriminator.train()
        d_steps = self.config.get('d_steps', 5)
        g_train_freq = self.config.get('g_train_freq', 3)
        noise_scale = self.config.get('noise_scale', 0.01)
        latent_dim = self.config.get('latent_dim', 100)
        g_losses = []
        d_losses = []
        gp_losses = []
        d_accuracies = []

        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}')

        for batch_idx, (condition_data, real_data, adj) in enumerate(progress_bar):
            # Prepare data and move to device
            real_data = real_data.to(self.device)
            if real_data.shape[-1] != 1:
                raise ValueError("Expected one target month after each history.")

            condition_data = condition_data.to(self.device)
            adj = adj.to(self.device)
            batch_size = real_data.size(0)

            # ---------------------
            # Train Generator (updated once every g_train_freq iterations)
            # ---------------------
            if batch_idx % g_train_freq == 0:
                self.g_optimizer.zero_grad()

                # Generate fake data
                noise = torch.randn(batch_size, latent_dim).to(self.device) * noise_scale
                fake_data = self.generator(noise, condition_data, adj)

                # Discriminator output for fake data
                fake_outputs = self.discriminator(fake_data, condition_data, adj)

                # Generator adversarial loss
                real_labels = torch.ones(fake_outputs.size()).to(self.device)
                g_adv_loss = self.criterion(fake_outputs, real_labels)

                # Reconstruction loss
                g_recon_loss = self.compute_reconstruction_loss(fake_data, real_data, condition_data)

                # Total loss
                g_loss = 0.3 * g_adv_loss + g_recon_loss

                # Gradient clipping and optimization
                g_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=1.0)
                self.g_optimizer.step()
                g_losses.append(g_loss.item())

            # ---------------------
            # Train Discriminator
            # ---------------------
            for _ in range(d_steps):
                self.d_optimizer.zero_grad()

                # Real data loss
                real_outputs = self.discriminator(real_data, condition_data, adj)
                real_labels_d = torch.ones_like(real_outputs).to(self.device)
                d_real_loss = self.criterion(real_outputs, real_labels_d)

                # Fake data loss
                with torch.no_grad():
                    noise = torch.randn(batch_size, latent_dim).to(self.device) * noise_scale
                    fake_data_detached = self.generator(noise, condition_data, adj)

                fake_outputs_d = self.discriminator(fake_data_detached, condition_data, adj)
                fake_labels_d = torch.zeros_like(fake_outputs_d).to(self.device)
                d_fake_loss = self.criterion(fake_outputs_d, fake_labels_d)

                # Gradient penalty
                gp_loss = self._gradient_penalty(real_data, fake_data_detached, condition_data, adj)

                lambda_gp = self.config.get('lambda_gp', 10)
                d_loss = d_real_loss + d_fake_loss + lambda_gp * gp_loss
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=0.5)
                self.d_optimizer.step()

                d_losses.append(d_loss.item())
                gp_losses.append(gp_loss.item())

            # Discriminator accuracy (record only the last one of the d_steps)
            real_sigmoid = torch.sigmoid(real_outputs)
            fake_sigmoid = torch.sigmoid(fake_outputs_d)
            dynamic_threshold = (real_sigmoid.mean().item() + fake_sigmoid.mean().item()) / 2
            real_accuracy = (real_sigmoid > dynamic_threshold).float().mean().item()
            fake_accuracy = (fake_sigmoid < dynamic_threshold).float().mean().item()
            d_accuracy = (real_accuracy + fake_accuracy) / 2
            d_accuracies.append(d_accuracy)

            # Update learning rate
            if batch_idx % 100 == 0:
                self.g_scheduler.step()
                self.d_scheduler.step()

            # Update progress bar
            progress_bar.set_postfix({
                'G_Loss': f'{np.mean(g_losses[-10:]):.4f}' if g_losses else '0.0000',
                'D_Loss': f'{np.mean(d_losses[-10:]):.4f}' if d_losses else '0.0000',
                'GP_Loss': f'{np.mean(gp_losses[-10:]):.4f}' if gp_losses else '0.0000',
                'D_Acc': f'{np.mean(d_accuracies[-10:]):.3f}' if d_accuracies else '0.000'
            })

        return np.mean(g_losses), np.mean(d_losses), np.mean(gp_losses)

    def compute_reconstruction_loss(self, fake_data, real_data, condition_data):
        """Compute reconstruction loss"""
        mse_loss = F.mse_loss(fake_data, real_data)
        return mse_loss

    def _gradient_penalty(self, real_data, fake_data, condition, adj):
        """Compute gradient penalty"""
        alpha = torch.rand(real_data.size(0), 1, 1, 1).to(self.device)
        interpolated = alpha * real_data + (1 - alpha) * fake_data
        interpolated.requires_grad_(True)

        d_interpolated = self.discriminator(interpolated, condition, adj)

        gradients = torch.autograd.grad(
            outputs=d_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]

        gradients = gradients.reshape(gradients.size(0), -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()

        return gradient_penalty

    def train(self, train_loader, val_loader, num_epochs):
        """Train the models"""
        print("Starting training...")

        for epoch in range(num_epochs):
            # Train one epoch
            g_loss, d_loss, gp_loss = self.train_epoch(train_loader, epoch + 1)

            # Record losses
            self.g_losses.append(g_loss)
            self.d_losses.append(d_loss)
            self.gp_losses.append(gp_loss)

            # Validation
            if val_loader is not None and (epoch + 1) % 5 == 0:
                val_loss = self.validate(val_loader)
                print(
                    f'Epoch {epoch + 1}/{num_epochs} - G_Loss: {g_loss:.4f}, D_Loss: {d_loss:.4f}, Val_Loss: {val_loss:.4f}')
            else:
                print(f'Epoch {epoch + 1}/{num_epochs} - G_Loss: {g_loss:.4f}, D_Loss: {d_loss:.4f}')

            # Update schedulers
            self.g_scheduler.step()
            self.d_scheduler.step()

            # Save models periodically
            if (epoch + 1) % 10 == 0:
                self.save_models(f'checkpoint_epoch_{epoch + 1}.pth')

        # Save final model
        self.save_models('final_model.pth')
        print("Training completed!")

    def validate(self, val_loader):
        """Validate the models"""
        self.generator.eval()
        self.discriminator.eval()

        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for condition_data, real_data, adj in val_loader:
                batch_size = real_data.size(0)

                # Move data to device
                real_data = real_data.to(self.device)
                condition_data = condition_data.to(self.device)
                adj = adj.to(self.device)

                # Ensure adj is (nodes, nodes)
                if adj.dim() == 3:
                    adj = adj.squeeze(0)

                # Generate noise
                noise = torch.randn(batch_size, self.config.get('latent_dim', 8)).to(self.device)

                # Generate fake data
                fake_data = self.generator(noise, condition_data, adj)

                # Compute reconstruction loss - weighted towards the second half
                seq_len = fake_data.shape[-1]
                half = seq_len // 2
                weight = torch.ones_like(fake_data)
                weight[..., half:] = 2.0  # Double weight for the second half

                weighted_mse = ((fake_data - real_data) ** 2 * weight).mean()
                total_loss += weighted_mse.item()
                num_batches += 1

        return total_loss / num_batches if num_batches > 0 else 0

    def generate_synthetic_data(self, original_data, adjacency_matrix, num_samples=None):
        """Generate synthetic data (time-aligned version)"""
        self.generator.eval()
        sequence_length = self.config.get('sequence_length', 12)

        # Set generation ratio
        if num_samples is None:
            num_samples = (original_data.shape[2] - sequence_length) * self.config.get('generation_ratio', 4)

        total_time_steps = original_data.shape[2]
        target_count = total_time_steps - sequence_length
        if target_count < 1 or num_samples < 1 or num_samples % target_count:
            raise ValueError("Each available target month must have the same number of realizations.")
        samples_per_time_point = num_samples // target_count

        print(f"Starting generation of {num_samples} samples...")
        print(f"Total time steps: {total_time_steps}, generating {samples_per_time_point} samples per time point")

        synthetic_data = []

        # Convert numpy arrays to PyTorch tensors
        if isinstance(original_data, np.ndarray):
            original_data_tensor = torch.from_numpy(original_data).float()
        else:
            original_data_tensor = original_data

        # Ensure adjacency_matrix is on the correct device
        if isinstance(adjacency_matrix, np.ndarray):
            adj = torch.from_numpy(adjacency_matrix).float().to(self.device)
        else:
            adj = adjacency_matrix.to(self.device)

        if adj.dim() == 3:
            adj = adj.squeeze(0)

        with torch.no_grad():
            # Generate multiple samples for each possible time starting point
            for time_idx in range(0, total_time_steps - sequence_length):
                # Condition data for the current time point
                condition_base = original_data_tensor[:, :, time_idx:time_idx + sequence_length]

                batch_size = self.config.get('batch_size', 32)
                samples_generated_for_this_time = 0

                while samples_generated_for_this_time < samples_per_time_point:
                    current_batch_size = min(batch_size, samples_per_time_point - samples_generated_for_this_time)

                    # Prepare condition data
                    condition_data = condition_base.unsqueeze(0).repeat(current_batch_size, 1, 1, 1).to(self.device)

                    # Generate noise (default 0.2 or 0.1 is usually stable)
                    noise_scale = self.config.get('noise_scale', 0.01)
                    noise = torch.randn(current_batch_size, self.config.get('latent_dim', 100)).to(
                        self.device) * noise_scale

                    # Generate synthetic data
                    fake_data = self.generator(noise, condition_data, adj)
                    synthetic_data.append(fake_data.cpu())

                    # Update count: add current batch size
                    samples_generated_for_this_time += current_batch_size

                    # Check total sample count
                    total_generated = sum([tensor.shape[0] for tensor in synthetic_data])
                    if total_generated >= num_samples:
                        break

                # Check total sample count (outside while loop)
                total_generated = sum([tensor.shape[0] for tensor in synthetic_data])
                if total_generated >= num_samples:
                    break

        # Concatenate all generated data and convert to numpy
        if synthetic_data:
            result = torch.cat(synthetic_data, dim=0).cpu().numpy()
            # Truncate if generated samples exceed the requested amount
            if result.shape[0] > num_samples:
                result = result[:num_samples]
        else:
            result = np.array([])

        print(f"Generation complete, data shape: {result.shape}")
        return result

    def save_models(self, filename):
        """Save models"""
        filepath = os.path.join(self.save_dir, filename)
        torch.save({
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'g_optimizer_state_dict': self.g_optimizer.state_dict(),
            'd_optimizer_state_dict': self.d_optimizer.state_dict(),
            'config': self.config,
            'g_losses': self.g_losses,
            'd_losses': self.d_losses,
            'gp_losses': self.gp_losses
        }, filepath)
        print(f"Models saved to: {filepath}")

    def load_models(self, filename):
        """Load models"""
        filepath = os.path.join(self.save_dir, filename)
        if os.path.exists(filepath):
            checkpoint = torch.load(filepath, map_location=self.device)
            self.generator.load_state_dict(checkpoint['generator_state_dict'])
            self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
            self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
            self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
            self.g_losses = checkpoint.get('g_losses', [])
            self.d_losses = checkpoint.get('d_losses', [])
            self.gp_losses = checkpoint.get('gp_losses', [])
            print(f"Models loaded from {filepath}")
            return True
        else:
            print(f"Model file {filepath} does not exist")
            return False

    def plot_losses(self):
        """Plot loss curves"""
        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.plot(self.g_losses)
        plt.title('Generator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')

        plt.subplot(1, 3, 2)
        plt.plot(self.d_losses)
        plt.title('Discriminator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')

        plt.subplot(1, 3, 3)
        plt.plot(self.gp_losses)
        plt.title('Gradient Penalty Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')

        plt.tight_layout()
        plt.savefig('training_losses.png')
        plt.show()