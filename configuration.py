### basic configurations ###
model = 'segan' # select the model to use. (["segan", "sngan", "wacgan_info"])
dataset = 'combined_dataset-F' # Dataset combiné avec 4 classes
output_dir = './results/'

### training configurations ###
diffaugment = True # activé pour améliorer l'entraînement avec peu de données

visualize_step_bin = 1 # visualization step bin
checkpoints_step_bin = 5000 # réduit pour sauvegarder plus fréquemment
iterations = 10000 # augmenté pour compenser le petit nombre de classes
z_dim = 128 # input noise dimension
batch_size = 32 # réduit pour éviter les problèmes de mémoire avec des images 640x640
lr = 0.0001 # réduit légèrement pour plus de stabilité
beta_1 = 0.5 # optimizer adam beta_1
beta_2 = 0.9 # optimizer adam beta_2
crit_repeat = 5 # augmenté pour améliorer l'entraînement du discriminateur

### model configurations ### 
channels = 3 # image channel number (RGB)
bottom_width = 5 # ajusté pour la résolution 640x640 (5*2^7 = 640)
gf_dim = 512 # réduit pour optimiser la mémoire
df_dim = 64 # discriminator dimension
g_spectral_norm = True # whether to use spectral normalization in generator
d_spectral_norm = True # whether to use spectral normalization in discriminator

### dataset configurations ###
img_dir = f'./combined_dataset-F/images/train' # dataset image directory
annotation_dir = './train_labels.csv' # dataset annotation CSV file
pad_size = 640 # padding size for image preprocessing
img_size = 640 # input image size (déjà correct)

# Classes de votre dataset combined_dataset-F (mappées 0-3 pour le modèle)
classes = [
    'Class_1',   # Original ID: 1 -> Model ID: 0
    'Class_7',   # Original ID: 7 -> Model ID: 1 
    'Class_18',  # Original ID: 18 -> Model ID: 2
    'Class_20'   # Original ID: 20 -> Model ID: 3
]

# Mapping des classes originales vers les indices du modèle
class_mapping = {1: 0, 7: 1, 18: 2, 20: 3}
n_classes = len(classes) # number of classes = 4

### configurations supplémentaires recommandées pour 4 classes ###
# Augmentation du learning rate scheduling
lr_decay = True
lr_decay_step = 20000
lr_decay_rate = 0.8

# Configuration pour l'équilibrage des classes
class_weights = [1.0, 1.0, 1.0, 1.0]  # ajustez selon la distribution de vos données

# Paramètres de validation
validation_split = 0.2
early_stopping_patience = 10000

print(f"Configuration chargée pour {n_classes} classes:")
for i, cls in enumerate(classes):
    print(f"  {i}: {cls}")
print(f"Taille des images: {img_size}x{img_size}")
print(f"Batch size: {batch_size}")
print(f"Iterations totales: {iterations}")