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
    """Preprocessing for training images."""
    if augment:
        raise NotImplementedError("Added later in the exp/augmentation branch.")
    return get_eval_transform(image_size)