import os
import sys
import numpy as np
import pandas as pd
import imageio
import glob

from tqdm import tqdm

import torch
import torch.nn as nn

# Add evaluation directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from evaluation.metrics import GANEvaluator

class tester:
    def __init__(self, args, model, device):
        self.args = args
        self.device = device

        # Sugar beet weed species dataset
        self.classes = ['Class_1', 'Class_7', 'Class_18', 'Class_20']
        self.n_classes = len(self.classes) # number of classes

        model_name = args.model
        dataset_name = args.dataset
        i = 0
        self.project_name = f'{args.output_dir}/{model_name}_{dataset_name}_{i}'
        while os.path.exists(self.project_name):
            i += 1
            self.project_name = f'{args.output_dir}/{model_name}_{dataset_name}_{i}'
        os.makedirs(self.project_name)

        self.gen = model.Generator(args)
        # DataParallel for multi-gpu model weight
        self.gen = nn.DataParallel(self.gen).to(self.device)

        self.load_model_weights()
        self.fake_list = []
        self.dict = {}
        self.evaluator = GANEvaluator(device)

    def load_model_weights(self):
        checkpoint_dir = self.args.model_weight_path
        checkpoint = torch.load(checkpoint_dir)
        gen_weight = checkpoint["G_state_dict"]
        self.gen.load_state_dict(gen_weight)

    def generation(self):
        self.gen.eval()
        with torch.no_grad():
            print('generating images')
            for i in tqdm(range(self.args.unit_number), total=self.args.unit_number):
                fake_noise = torch.FloatTensor(10*self.n_classes, self.args.z_dim).normal_(0.0, 1.0).to(self.device)
                labels = 10 * [i for i in range(self.n_classes)]
                fake_labels = torch.tensor(labels).to(self.device)
                fake = self.gen(fake_noise, fake_labels)
                fake = (fake + 1) / 2
                fake = fake.detach().cpu().tolist()
                torch.cuda.empty_cache()
                self.fake_list.extend(fake)
            # print(len(fake_list))

    def save(self):
        print('saving images')
        img_ids = []
        img_dirs = []
        class_ids = []
        class_names = []
        for i, img in tqdm(enumerate(self.fake_list), total=len(self.fake_list)):
            img = np.array(img).transpose(1, 2, 0)*255
            name = self.classes[i%self.n_classes]
            img_path = f'{self.project_name}/images/{name}/{name}_{i // self.n_classes}.jpg'
            img_name = f'{name}_{i // self.n_classes}.jpg'

            img_ids.append(img_name)
            img_dirs.append(img_path)
            class_ids.append(i%self.n_classes)
            class_names.append(name)
            
            os.makedirs(f'{self.project_name}/images/{name}', exist_ok=True)
            imageio.imwrite(img_path, img.astype(np.uint8))

        self.dict['img_id'] = img_ids
        self.dict['img_dir'] = img_dirs
        self.dict['class_id'] = class_ids
        self.dict['class_name'] = class_names

        # os.makedirs(f'{self.args.project_name}/annotations/', exist_ok=True)
        # annotation_df = pd.DataFrame(self.dict)
        # annotation_df.to_csv(f'{self.args.project_name}/annotations/annotations.csv', index_label=None)

    def get_real_images_paths(self, dataset_path=None):
        """
        Get paths to real images for evaluation
        
        Args:
            dataset_path: Path to dataset directory, if None uses default paths
        
        Returns:
            List of paths to real images
        """
        if dataset_path is None:
            # Try different possible paths for real images
            possible_paths = [
                'combined_dataset-F/images/train',
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    dataset_path = path
                    break
            
            if dataset_path is None:
                raise ValueError("Could not find real images directory. Please specify dataset_path.")
        
        # Get all image files
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
        image_paths = []
        
        for ext in image_extensions:
            image_paths.extend(glob.glob(os.path.join(dataset_path, ext)))
            image_paths.extend(glob.glob(os.path.join(dataset_path, '**', ext), recursive=True))
        
        return image_paths

    def get_generated_images_paths(self):
        """
        Get paths to generated images
        
        Returns:
            List of paths to generated images
        """
        image_paths = []
        images_dir = os.path.join(self.project_name, 'images')
        
        if os.path.exists(images_dir):
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
            
            for ext in image_extensions:
                image_paths.extend(glob.glob(os.path.join(images_dir, '**', ext), recursive=True))
        
        return image_paths

    def evaluation(self, real_dataset_path=None, batch_size=32):
        """
        Evaluate generated images using FID, LPIPS, and Inception Score
        
        Args:
            real_dataset_path: Path to real images directory
            batch_size: Batch size for evaluation
        
        Returns:
            Dictionary containing evaluation results
        """
        print("Starting model evaluation...")
        
        try:
            # Get image paths
            real_image_paths = self.get_real_images_paths(real_dataset_path)
            fake_image_paths = self.get_generated_images_paths()
            
            if len(real_image_paths) == 0:
                raise ValueError("No real images found for evaluation")
            
            if len(fake_image_paths) == 0:
                raise ValueError("No generated images found. Please run generation() and save() first.")
            
            print(f"Found {len(real_image_paths)} real images and {len(fake_image_paths)} generated images")
            
            # Limit number of images for evaluation if too many
            max_images = 1000
            if len(real_image_paths) > max_images:
                real_image_paths = np.random.choice(real_image_paths, max_images, replace=False).tolist()
                print(f"Limited real images to {max_images} for evaluation")
            
            if len(fake_image_paths) > max_images:
                fake_image_paths = np.random.choice(fake_image_paths, max_images, replace=False).tolist()
                print(f"Limited generated images to {max_images} for evaluation")
            
            # Run evaluation
            results = self.evaluator.full_evaluation(real_image_paths, fake_image_paths, batch_size)
            
            # Save results
            results_path = os.path.join(self.project_name, 'evaluation_results.txt')
            with open(results_path, 'w') as f:
                f.write("GAN Model Evaluation Results\n")
                f.write("="*40 + "\n")
                f.write(f"Real images: {len(real_image_paths)}\n")
                f.write(f"Generated images: {len(fake_image_paths)}\n")
                f.write("="*40 + "\n")
                
                for metric, value in results.items():
                    if value is not None:
                        f.write(f"{metric}: {value:.4f}\n")
                    else:
                        f.write(f"{metric}: Failed to calculate\n")
            
            print(f"Evaluation results saved to: {results_path}")
            return results
            
        except Exception as e:
            print(f"Error during evaluation: {e}")
            return None

    def evaluation_lpips(self, real_dataset_path=None, batch_size=16, net='alex'):
        """
        Evaluate using only LPIPS metric
        
        Args:
            real_dataset_path: Path to real images directory
            batch_size: Batch size for evaluation
            net: Network to use for LPIPS ('alex', 'vgg', 'squeeze')
        
        Returns:
            LPIPS score
        """
        print("Starting LPIPS evaluation...")
        
        try:
            # Get image paths
            real_image_paths = self.get_real_images_paths(real_dataset_path)
            fake_image_paths = self.get_generated_images_paths()
            
            if len(fake_image_paths) == 0:
                raise ValueError("No generated images found. Please run generation() and save() first.")
            
            # Limit images for evaluation
            max_images = 500  # LPIPS is more computationally expensive
            if len(real_image_paths) > max_images:
                real_image_paths = np.random.choice(real_image_paths, max_images, replace=False).tolist()
            
            if len(fake_image_paths) > max_images:
                fake_image_paths = np.random.choice(fake_image_paths, max_images, replace=False).tolist()
            
            # Calculate LPIPS
            lpips_score = self.evaluator.evaluate_lpips(real_image_paths, fake_image_paths, batch_size, net)
            
            return lpips_score
            
        except Exception as e:
            print(f"Error during LPIPS evaluation: {e}")
            return None