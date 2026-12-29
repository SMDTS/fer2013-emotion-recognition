"""Image preprocessing shared by training, evaluation and the webcam app."""
from torchvision import transforms

# Maps pixel values from [0, 1] to [-1, 1].
MEAN = [0.5]
STD = [0.5]


def get_eval_transform(image_size=48):
    """Preprocessing for validation, test and webcam images (PIL input)."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_train_transform(image_size=48, augment=False):
    """Preprocessing for training images, with optional data augmentation."""
    if not augment:
        return get_eval_transform(image_size)

    # Small, realistic changes: faces in the webcam app are also mirrored,
    # slightly tilted, off-centre and at different distances or lighting.
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
