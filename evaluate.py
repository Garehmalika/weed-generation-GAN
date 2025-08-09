"""
Script for evaluating GAN models
Calculates FID, LPIPS, and Inception Score
"""

import torch
import argparse
import os
from engine.tester import tester

def main():
    parser = argparse.ArgumentParser(description='Evaluate GAN model performance')
    
    # Model parameters
    parser.add_argument('--model', default='segan', help='Model to use: segan, sngan, or wacgan_info')
    parser.add_argument('--model_weight_path', default='pre_trained/sugar_beet_model.tar', help='Path to trained model weights')
    parser.add_argument('--dataset', default='sugar_beet', help='Sugar beet weed dataset')
    parser.add_argument('--n_classes', default=6, type=int, help='Number of weed species (6 for sugar beet)')
    
    # Generation parameters
    parser.add_argument('--output_dir', default='./Evaluation_Output', help='Output directory for generated images')
    parser.add_argument('--unit_number', default=10, type=int, help='Number of generation units')
    parser.add_argument('--bottom_width', default=4, type=int)
    parser.add_argument('--gf_dim', default=1024, type=int)
    parser.add_argument('--z_dim', default=128, type=int)
    
    # Evaluation parameters
    parser.add_argument('--real_images_path', default=None, help='Path to real images directory for comparison')
    parser.add_argument('--batch_size', default=32, type=int, help='Batch size for evaluation')
    parser.add_argument('--skip_generation', action='store_true', help='Skip generation and only evaluate existing images')
    parser.add_argument('--metrics', default='all', choices=['all', 'fid', 'lpips', 'is'], 
                       help='Which metrics to calculate')
    
    args = parser.parse_args()
    
    # Import model
    if args.model == "segan":
        from models import segan as model
    elif args.model == "sngan":
        from models import sngan as model
    elif args.model == "wacgan_info":
        from models import wacgan_info as model
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize tester
    gan_tester = tester(args, model, device)
    
    # Generate images if not skipping
    if not args.skip_generation:
        print("Generating images for evaluation...")
        gan_tester.generation()
        gan_tester.save()
        print("Image generation completed.")
    else:
        print("Skipping image generation.")
    
    # Run evaluation
    print("\nStarting evaluation...")
    
    if args.metrics in ['all', 'fid', 'lpips']:
        # Full evaluation with all metrics
        results = gan_tester.evaluation(real_dataset_path=args.real_images_path, 
                                       batch_size=args.batch_size)
        
        if results:
            print("\n" + "="*50)
            print("FINAL EVALUATION RESULTS")
            print("="*50)
            
            if results.get('fid') is not None:
                print(f"FID Score: {results['fid']:.4f} (lower is better)")
                
            if results.get('lpips') is not None:
                print(f"LPIPS Score: {results['lpips']:.4f} (lower is better)")
                
            if results.get('inception_score_mean') is not None:
                print(f"Inception Score: {results['inception_score_mean']:.4f} ± {results['inception_score_std']:.4f} (higher is better)")
            
            # Interpret results
            print("\n" + "="*50)
            print("INTERPRETATION:")
            print("="*50)
            
            if results.get('fid') is not None:
                fid = results['fid']
                if fid < 50:
                    print("✓ FID: Excellent quality (< 50)")
                elif fid < 100:
                    print("○ FID: Good quality (50-100)")
                elif fid < 200:
                    print("△ FID: Fair quality (100-200)")
                else:
                    print("✗ FID: Poor quality (> 200)")
            
            if results.get('lpips') is not None:
                lpips = results['lpips']
                if lpips < 0.3:
                    print("✓ LPIPS: Very similar to real images (< 0.3)")
                elif lpips < 0.5:
                    print("○ LPIPS: Moderately similar (0.3-0.5)")
                else:
                    print("△ LPIPS: Less similar to real images (> 0.5)")
            
            if results.get('inception_score_mean') is not None:
                is_score = results['inception_score_mean']
                if is_score > 8:
                    print("✓ IS: Excellent diversity and quality (> 8)")
                elif is_score > 5:
                    print("○ IS: Good diversity and quality (5-8)")
                elif is_score > 3:
                    print("△ IS: Fair diversity and quality (3-5)")
                else:
                    print("✗ IS: Poor diversity and quality (< 3)")
        else:
            print("Evaluation failed!")
    
    elif args.metrics == 'lpips':
        # LPIPS only
        lpips_score = gan_tester.evaluation_lpips(real_dataset_path=args.real_images_path, 
                                                 batch_size=args.batch_size//2)
        if lpips_score is not None:
            print(f"\nLPIPS Score: {lpips_score:.4f}")
    
    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()