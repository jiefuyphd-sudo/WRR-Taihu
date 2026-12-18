#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from datetime import datetime
import joblib
import pickle
from torch.utils.data import DataLoader

from data_processor import DataProcessor
from stgcn_models import create_models
from gan_trainer import CGANTrainer
from evaluator import DataEvaluator


def save_test_loader(test_loader, filepath='test_loader.pkl'):
    """Save the test set loader."""
    with open(filepath, 'wb') as f:
        pickle.dump({
            'dataset': test_loader.dataset,
            'batch_size': test_loader.batch_size,
            'sampler': test_loader.sampler,
        }, f)
    print(f"Test loader saved to: {filepath}")


def load_test_loader(filepath='test_loader.pkl'):
    """Load the test set loader."""
    with open(filepath, 'rb') as f:
        saved_data = pickle.load(f)

    test_loader = DataLoader(
        dataset=saved_data['dataset'],
        batch_size=saved_data['batch_size'],
        sampler=saved_data['sampler'],
    )

    print(f"Test loader loaded, number of samples: {len(test_loader.dataset)}")
    return test_loader


def init_device():
    """Initialize compute device and enforce determinism."""
    print("Initializing compute device...")

    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            print(f"GPU available: {torch.cuda.get_device_name(0)}")
            print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")

            test_tensor = torch.randn(1, 1).cuda()
            del test_tensor
            torch.cuda.empty_cache()

            # Force deterministic algorithms for reproducibility
            torch.backends.cudnn.enabled = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

            print("GPU initialized successfully.")
            return 'cuda'

        except Exception as e:
            print(f"GPU initialization failed: {e}")
            print("Falling back to CPU mode.")
            return 'cpu'
    else:
        print("GPU unavailable, using CPU.")
        return 'cpu'


device_type = init_device()


def load_config(config_path='config.json'):
    """Load or initialize configuration parameters."""
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
    else:
        config = {
            'sequence_length': 6,
            "prediction_horizon": 1,
            "batch_size": 32,
            "test_size": 0.25,
            "val_size": 0,
            "hidden_dim": 64,
            "latent_dim": 100,
            "num_layers": 3,
            "dropout": 0.1,
            "feature_hidden_dim": 64,
            "num_epochs": 3500,
            "noise_scale": 0.3,
            "d_steps": 1,
            "g_lr": 0.00015,
            "d_lr": 0.00007,
            "fd_lr": 0.0001,
            "beta1": 0.5,
            "beta2": 0.999,
            "g_train_freq": 3,
            "lambda_gp": 10,
            "feature_weight": 0.1,
            "spatial_weight": 0.1,
            "generation_ratio": 4,
            "save_dir": "checkpoints",
            "save_freq": 100,
            "plot_freq": 5,
            "evaluation_samples": 1000
        }

        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4, ensure_ascii=False)

    return config


def main(train_loader, val_loader, test_loader):
    print("\nModel Creation Phase")
    torch.set_default_dtype(torch.float32)

    generator, discriminator = create_models(
        original_data.shape[0],
        original_data.shape[1],
        config
    )

    device = torch.device(device_type)
    generator = generator.to(device)
    discriminator = discriminator.to(device)
    print(f"Using device: {device}")
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")

    print("\nModel Training Phase")
    trainer = CGANTrainer(generator, discriminator, data_processor, config)
    print(f"Starting training for {config['num_epochs']} epochs...")
    trainer.train(train_loader, val_loader, config['num_epochs'])

    print("\nSynthetic Data Generation Phase")
    generation_ratio = config.get('generation_ratio', 4)
    num_samples = (original_data.shape[2] - config['sequence_length']) * generation_ratio

    print(f"Target generated samples: {num_samples}")
    synthetic_data = trainer.generate_synthetic_data(
        original_data, adjacency_matrix, num_samples=num_samples
    )

    synthetic_data = synthetic_data.squeeze(-1).transpose(1, 2, 0)
    print(f"Generated data shape: {synthetic_data.shape}")

    # Denormalize data
    synthetic_data_original_scale = data_processor.inverse_transform(synthetic_data)
    print(f"Shape after inverse transform: {synthetic_data_original_scale.shape}")

    original_data_original_scale = data_processor.inverse_transform(original_data)
    original_data_original_scale = original_data_original_scale[:, :, config['sequence_length']:]
    print(f"Original data shape after inverse transform: {original_data_original_scale.shape}")

    print("\nApplying physical constraints to mask invalid features...")

    # 1. Apply physical masking to original data
    # Rivers (0-21): Set Total Nitrogen (6) and Chlorophyll-a (7) to nan
    original_data_original_scale[0:22, 6:8, :] = np.nan
    # Lakes (22-50): Set Inflow (8) and Outflow (9) to nan
    original_data_original_scale[22:, 8:10, :] = np.nan

    # 2. Apply physical masking and non-negative constraints to synthetic data
    synthetic_data_original_scale = np.maximum(synthetic_data_original_scale, 0)
    # Rivers (0-21)
    synthetic_data_original_scale[0:22, 6:8, :] = np.nan
    # Lakes (22-50)
    synthetic_data_original_scale[22:, 8:10, :] = np.nan

    print("\nSaving synthetic data...")
    np.save('synthetic_data.npy', synthetic_data_original_scale)
    create_synthetic_csv(synthetic_data_original_scale, data_info, 'synthetic_data.csv', config)

    print("\nData Quality Evaluation Phase")
    save_training_history(trainer.g_losses, trainer.d_losses, trainer.gp_losses, config)

    print("\nData augmentation system completed successfully.")
    print(
        "Generated files: synthetic_data.npy, synthetic_data.csv, evaluation_report.html, evaluation_plots/, checkpoints/")


def create_synthetic_csv(synthetic_data, data_info, output_file, config):
    """Format and export the generated synthetic 3D tensor to CSV."""
    print(f"Creating CSV file: {output_file}")

    num_stations, num_features, total_time_points = synthetic_data.shape
    feature_names = data_info['feature_names']
    station_names = data_info['station_names']

    num_samples = config['generation_ratio']
    time_steps_per_sample, remainder = divmod(total_time_points, num_samples)
    if remainder:
        raise ValueError("Incomplete realization set.")

    print(f"Input data shape: {synthetic_data.shape}")
    print(f"Samples: {num_samples}, Time steps per sample: {time_steps_per_sample}")

    # Times follow the supplied training fold, including any gaps between its blocks.
    time_dates = pd.DatetimeIndex(data_info['time_index'])[config['sequence_length']:]
    if len(time_dates) != time_steps_per_sample:
        raise ValueError("Synthetic sequence length differs from the available target dates.")

    data_list = []

    for sample_idx in range(num_samples):
        for time_idx in range(time_steps_per_sample):
            data_idx = sample_idx + time_idx * num_samples

            for station_idx in range(num_stations):
                row = {
                    'Sample_ID': sample_idx + 1,
                    'Station_Code': station_names[station_idx],
                    'Station_Name': f'Station_{station_idx + 1}',
                    'Date': time_dates[time_idx].strftime('%Y-%m-%d'),
                    'Time_Step': time_idx + 1
                }

                for feature_idx in range(num_features):
                    feature_name = feature_names[feature_idx]
                    row[feature_name] = synthetic_data[station_idx, feature_idx, data_idx]

                data_list.append(row)

    df = pd.DataFrame(data_list)
    df.to_csv(output_file, index=False, encoding='utf-8-sig')

    print(f"CSV file saved: {output_file}")
    print(f"Total rows: {len(df)}")
    return df


def save_training_history(g_losses, d_losses, gp_losses, config):
    """Save training history and plot loss curves."""
    history = {
        'g_losses': g_losses,
        'd_losses': d_losses,
        'gp_losses': gp_losses,
        'config': config,
        'timestamp': datetime.now().isoformat()
    }

    with open('training_history.json', 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=4, ensure_ascii=False)

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.plot(g_losses, label='Generator Loss')
    plt.title('Generator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(d_losses, label='Discriminator Loss')
    plt.title('Discriminator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(gp_losses, label='Gradient Penalty Loss')
    plt.title('Gradient Penalty Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("Training history saved.")


def run_evaluation_only(test_loader, model_path='final_model.pth', k_folds=4, current_fold=0):
    """Run evaluation mode using a pre-trained model to generate data and evaluate."""
    print("\nEvaluation Mode")

    config = load_config()
    data_processor = DataProcessor()
    if os.path.exists('scaler.pkl'):
        data_processor.load_scaler('scaler.pkl')
    else:
        print("Warning: scaler.pkl not found, evaluation may be inaccurate.")

    print("Loading original data...")
    original_data, adjacency_matrix = data_processor.load_and_preprocess_data(
        adjacency_file='adjacency_matrix.csv',
        fit_scaler=False,
        k_folds=k_folds,
        current_fold=current_fold
    )

    data_info = data_processor.get_data_info()

    generator, discriminator = create_models(data_info['num_stations'], data_info['num_features'], config)
    trainer = CGANTrainer(generator, discriminator, data_processor, config)

    save_dir = config.get('save_dir', 'checkpoints')
    actual_model_path = os.path.join(save_dir, model_path)

    if not os.path.exists(actual_model_path):
        if os.path.exists(model_path):
            print(f"Warning: Model found in root directory instead of {save_dir}. Adjusting path...")
            actual_model_path = model_path
            trainer.config['save_dir'] = '.'
        else:
            print(f"Error: Model file {model_path} not found. Terminating.")
            return

    print(f"Loading pre-trained model: {actual_model_path}...")
    try:
        trainer.load_models(model_path)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Failed to load model. Error: {e}")
        return

    generator.eval()
    discriminator.eval()

    print("Generating synthetic data using the loaded model...")
    generation_ratio = config.get('generation_ratio', 4)
    num_samples = (original_data.shape[2] - config['sequence_length']) * generation_ratio

    synthetic_data = trainer.generate_synthetic_data(
        original_data, adjacency_matrix, num_samples=num_samples
    )
    synthetic_data = synthetic_data.squeeze(-1).transpose(1, 2, 0)

    synthetic_data_original_scale = data_processor.inverse_transform(synthetic_data)
    original_data_original_scale = data_processor.inverse_transform(original_data)

    print("Applying physical constraints...")
    # Original data constraints
    original_data_original_scale[0:22, 6:8, :] = np.nan
    original_data_original_scale[22:, 8:10, :] = np.nan
    original_data_original_scale = original_data_original_scale[:, :, config['sequence_length']:]

    # Synthetic data constraints
    synthetic_data_original_scale = np.maximum(synthetic_data_original_scale, 0)
    synthetic_data_original_scale[0:22, 6:8, :] = np.nan
    synthetic_data_original_scale[22:, 8:10, :] = np.nan

    np.save('synthetic_data_processed_train.npy', synthetic_data_original_scale)

    create_synthetic_csv(synthetic_data_original_scale, data_info, 'synthetic_data_processed_train.csv', config)

    print("Calculating evaluation metrics...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    evaluator = DataEvaluator(data_processor, generator, discriminator, device)

    res = evaluator.generate_comprehensive_report(
        original_data_original_scale, synthetic_data_original_scale, data_info['feature_names'],
        adjacency_matrix, test_loader, 'evaluation_report.html', seed=42
    )
    print(f"Evaluation completed. Overall score: {res['overall_score']:.4f}")


def set_seed(seed=100):
    """Set global random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    K_FOLDS = 4
    CURRENT_FOLD = 3

    set_seed(42)
    config = load_config()
    print("Configuration loaded.")

    print("\nData Preprocessing Phase")
    data_processor = DataProcessor(
        sequence_length=config['sequence_length'],
        prediction_horizon=config['prediction_horizon'],
        test_size=config['test_size'],
        val_size=config['val_size']
    )

    original_data, adjacency_matrix = data_processor.load_and_preprocess_data(
        adjacency_file='adjacency_matrix.csv',
        fit_scaler=True,
        k_folds=K_FOLDS,
        current_fold=CURRENT_FOLD
    )

    data_info = data_processor.get_data_info()
    print(f"Data shape: {original_data.shape}")
    print(f"Stations: {data_info['num_stations']}, Features: {data_info['num_features']}")
    assert len(data_info['feature_names']) == 10, f"Expected 10 features, got {len(data_info['feature_names'])}"

    data_processor.save_scaler('scaler.pkl')

    train_loader, val_loader, test_loader = data_processor.create_data_loaders(
        original_data, adjacency_matrix, batch_size=32, random_sampling=True)

    print(f"Train loader samples: {len(train_loader)}")
    print(f"Test loader samples: {len(test_loader)}")
    save_test_loader(test_loader, 'test_loader.pkl')

    main(train_loader, val_loader, test_loader)

    test_loader = load_test_loader(filepath='test_loader.pkl')
    run_evaluation_only(test_loader, model_path='final_model.pth', k_folds=K_FOLDS, current_fold=CURRENT_FOLD)