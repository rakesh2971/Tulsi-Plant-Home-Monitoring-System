import cv2
import numpy as np
try:
    import albumentations as A
except ImportError:
    # Fallback if albumentations is missing
    A = None

class ImageProcessor:
    """
    Handles robust preprocessing of NIR and RGB leaf images captured in field conditions.
    Features: GrabCut background removal, CLAHE normalization, and augmentation.
    """
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
        if A is not None:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.06, scale_limit=0.1, rotate_limit=45, p=0.5),
                A.GaussianBlur(blur_limit=(3, 7), p=0.3)
            ])
        else:
            self.transform = None
        
    def remove_background(self, img):
        """
        Isolates the plant leaf from soil/background using GrabCut algorithm.
        """
        mask = np.zeros(img.shape[:2], np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        
        # Define a bounding box slightly smaller than the image
        h, w = img.shape[:2]
        rect = (int(w*0.05), int(h*0.05), int(w*0.9), int(h*0.9))
        
        try:
            cv2.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
            # mask==2 is probable background, mask==0 is definite background
            mask2 = np.where((mask==2)|(mask==0), 0, 1).astype('uint8')
            img_nobg = img * mask2[:, :, np.newaxis]
            return img_nobg
        except Exception:
            return img # Fallback to original image if GrabCut fails

    def normalize_illumination(self, img):
        """
        Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) 
        to handle variable sunlight and cloud shadows.
        """
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return self.clahe.apply(img)

    def process(self, img_path, apply_augmentation=False):
        """
        Executes the full pipeline on a single image.
        Returns a normalized [0,1] numpy array resized to target_size.
        """
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Could not read image: {img_path}")
            
        img = self.remove_background(img)
        
        if apply_augmentation and self.transform:
            img = self.transform(image=img)['image']
            
        img = self.normalize_illumination(img)
        img = cv2.resize(img, self.target_size)
        
        # Normalize to [0, 1] for ML models
        img = img.astype(np.float32) / 255.0
        
        # If model expects 3 channels (e.g. standard CNNs), duplicate the grayscale channel
        img = np.stack((img,)*3, axis=-1)
        
        return img
