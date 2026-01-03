# run_all.py
import os
import argparse
from src.train_stu import train_stu
from src.train_specdm import train_specdm
from src.train_abunddm import train_abunddm
from src.semiblind_sampler import semiblind_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default=None,
                        help='Path to input dataset (directory with npy files or .mat file). If not provided, a synthetic dataset will be generated in data/synthetic')
    parser.add_argument('--device', type=str, default='cpu', help='Device to run on (cpu or cuda)')
    parser.add_argument('--model_type', type=str, default='cnn', choices=['mlp', 'cnn'], help='STU model type (mlp or cnn)')
    parser.add_argument('--ddim_steps', type=int, default=20, help='Number of DDIM sampling steps (default: 20)')
    args = parser.parse_args()

    data_path = args.input or 'data/synthetic'
    # Note: this repository no longer auto-generates synthetic data. Provide a prepared
    # dataset at `data_path` (either a directory with hsis.npy / abundances.npy / endmembers.npy
    # or a .mat file with expected variables). See README for details.

    print(f"Training STU ({args.model_type})...")
    train_stu(epochs=30, data_path=data_path, device=args.device, model_type=args.model_type)
    print("Training SpecDM (ResUNet)...")
    train_specdm(epochs=120, data_path=data_path, device=args.device)
    print("Training AbundDM (ResUNet)...")
    train_abunddm(epochs=120, data_path=data_path, device=args.device)
    print(f"Running semiblind sampler demo (DDIM steps={args.ddim_steps}, model_type={args.model_type})...")
    A_final, S_final, recon = semiblind_run(data_path=data_path, device=args.device, ddim_steps=args.ddim_steps, model_type=args.model_type)
    print("Done. Visualize results in Python if desired.")


if __name__ == '__main__':
    main()
