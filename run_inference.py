# run_inference.py
"""
Run only the semiblind sampler using pre-trained checkpoints.
Skips training - useful when you already have trained models.

Usage:
    python run_inference.py --input data/synthetic/salinas.mat --device cuda --ddim_steps 20 --model_type cnn
"""
import argparse
from src.semiblind_sampler import semiblind_run

def main():
    parser = argparse.ArgumentParser(description='Run semiblind sampler (inference only)')
    parser.add_argument('--input', type=str, required=True, help='Path to .mat file')
    parser.add_argument('--device', type=str, default='cuda', help='cuda or cpu')
    parser.add_argument('--ddim_steps', type=int, default=20, help='Number of DDIM steps')
    parser.add_argument('--model_type', type=str, default='cnn', choices=['mlp', 'cnn'], help='STU model type')
    args = parser.parse_args()
    
    print(f"Running semiblind sampler on {args.input}...")
    print(f"Using device: {args.device}, DDIM steps: {args.ddim_steps}, model: {args.model_type}")
    
    A_final, S_final, recon = semiblind_run(
        data_path=args.input,
        device=args.device,
        ddim_steps=args.ddim_steps,
        model_type=args.model_type
    )
    
    print("Done! Results saved in outputs/")

if __name__ == '__main__':
    main()
