import torch
import argparse
from engine.tester import tester

parser = argparse.ArgumentParser()

parser.add_argument('--model', default='segan', help='Model to use: segan, sngan, or wacgan_info')
parser.add_argument('--model_weight_path', default='pre_trained/sugar_beet_model.tar', help='Path to trained model weights')
parser.add_argument('--dataset', default='sugar_beet', help='Sugar beet weed dataset')
parser.add_argument('--n_classes', default=6, type=int, help='Number of weed species (6 for sugar beet)')
parser.add_argument('--output_dir', default='./Images_Gen')
parser.add_argument('--unit_number', default=10, type=int)
parser.add_argument('--bottom_width', default=4, type=int)
parser.add_argument('--gf_dim', default=1024, type=int)
parser.add_argument('--z_dim', default=128, type=int)
parser.add_argument('--evaluate', action='store_true', help='Run evaluation after generation')
parser.add_argument('--real_images_path', default=None, help='Path to real images for evaluation')

args = parser.parse_args()
if args.model == "segan":
    from models import segan as model
elif args.model == "sngan":
    from models import segan as model
elif args.model == "wacgan_info":
    from models import wacgan_info as model

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gan_tester = tester(args, model, device)
    gan_tester.generation()
    gan_tester.save()
    
    # Run evaluation if requested
    if args.evaluate:
        print("\nStarting evaluation...")
        results = gan_tester.evaluation(real_dataset_path=args.real_images_path)
        
        if results:
            print("\nEvaluation Results:")
            for metric, value in results.items():
                if value is not None:
                    print(f"{metric}: {value:.4f}")
        else:
            print("Evaluation failed!")
    else:
        print("Generation completed. Use --evaluate flag to run evaluation.")