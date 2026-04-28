import os
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import random
from typing import Tuple

class ImageAugmentor:
    def __init__(self, source_image_path: str, output_dir: str):
        """
        Initialize the image augmentor
        
        Args:
            source_image_path (str): Path to the source image
            output_dir (str): Directory to save augmented images
        """
        self.source_image_path = source_image_path
        self.output_dir = output_dir
        
        # Load the source image
        self.source_image = Image.open(source_image_path).convert('RGB')
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
    def add_noise(self, image: Image.Image, noise_factor: float = 0.1) -> Image.Image:
        """Add random noise to the image"""
        img_array = np.array(image)
        noise = np.random.randint(-int(255 * noise_factor), int(255 * noise_factor), img_array.shape)
        noisy_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy_array)
    
    def adjust_brightness(self, image: Image.Image, factor_range: Tuple[float, float] = (0.8, 1.2)) -> Image.Image:
        """Adjust image brightness"""
        factor = random.uniform(factor_range[0], factor_range[1])
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(factor)
    
    def adjust_contrast(self, image: Image.Image, factor_range: Tuple[float, float] = (0.8, 1.2)) -> Image.Image:
        """Adjust image contrast"""
        factor = random.uniform(factor_range[0], factor_range[1])
        enhancer = ImageEnhance.Contrast(image)
        return enhancer.enhance(factor)
    
    def adjust_saturation(self, image: Image.Image, factor_range: Tuple[float, float] = (0.8, 1.2)) -> Image.Image:
        """Adjust image color saturation"""
        factor = random.uniform(factor_range[0], factor_range[1])
        enhancer = ImageEnhance.Color(image)
        return enhancer.enhance(factor)
    
    def rotate_image(self, image: Image.Image, angle_range: Tuple[float, float] = (-15, 15)) -> Image.Image:
        """Rotate image by a random angle with better background handling"""
        angle = random.uniform(angle_range[0], angle_range[1])
        
        # Get the dominant color from edges for better fill color
        img_array = np.array(image)
        edge_pixels = np.concatenate([
            img_array[0, :].reshape(-1, 3),   # Top edge
            img_array[-1, :].reshape(-1, 3),  # Bottom edge
            img_array[:, 0].reshape(-1, 3),   # Left edge
            img_array[:, -1].reshape(-1, 3)   # Right edge
        ])
        
        # Use median color of edges as fill color instead of pure white
        fill_color = tuple(np.median(edge_pixels, axis=0).astype(int))
        
        # Rotate with the calculated fill color
        rotated = image.rotate(angle, expand=False, fillcolor=fill_color, resample=Image.Resampling.BILINEAR)
        
        return rotated
    
    def add_blur(self, image: Image.Image, blur_range: Tuple[float, float] = (0.5, 2.0)) -> Image.Image:
        """Add slight blur to the image"""
        blur_radius = random.uniform(blur_range[0], blur_range[1])
        return image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    
    def crop_and_resize(self, image: Image.Image, crop_factor_range: Tuple[float, float] = (0.85, 0.95)) -> Image.Image:
        """Randomly crop and resize back to original size"""
        width, height = image.size
        crop_factor = random.uniform(crop_factor_range[0], crop_factor_range[1])
        
        new_width = int(width * crop_factor)
        new_height = int(height * crop_factor)
        
        left = random.randint(0, width - new_width)
        top = random.randint(0, height - new_height)
        right = left + new_width
        bottom = top + new_height
        
        cropped = image.crop((left, top, right, bottom))
        return cropped.resize((width, height), Image.Resampling.LANCZOS)
    
    def add_perspective_distortion(self, image: Image.Image, distortion_factor: float = 0.05) -> Image.Image:
        """Add slight perspective distortion"""
        width, height = image.size
        
        # Reduced distortion to prevent extreme transformations
        distortion = int(min(width, height) * distortion_factor)
        
        # More conservative distortion for each corner
        coeffs = [
            random.randint(-distortion//2, distortion//2),  # top-left x
            random.randint(-distortion//2, distortion//2),  # top-left y
            width + random.randint(-distortion//2, distortion//2),  # top-right x
            random.randint(-distortion//2, distortion//2),  # top-right y
            width + random.randint(-distortion//2, distortion//2),  # bottom-right x
            height + random.randint(-distortion//2, distortion//2),  # bottom-right y
            random.randint(-distortion//2, distortion//2),  # bottom-left x
            height + random.randint(-distortion//2, distortion//2)   # bottom-left y
        ]
        
        try:
            transformed = image.transform((width, height), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.LANCZOS)
            # Validate the transformation didn't destroy the image
            if self.is_valid_image(transformed):
                return transformed
            else:
                return image
        except:
            # If transform fails, return original image
            return image
    
    def is_valid_image(self, image: Image.Image, min_color_variance: float = 100.0) -> bool:
        """
        Check if an image has sufficient color content and isn't just black/white
        
        Args:
            image: PIL Image to validate
            min_color_variance: Minimum color variance required
            
        Returns:
            bool: True if image is valid (has color content)
        """
        try:
            # Convert to numpy array
            img_array = np.array(image)
            
            # Check if image is not mostly black or white
            mean_brightness = np.mean(img_array)
            if mean_brightness < 20 or mean_brightness > 235:  # Too dark or too light
                return False
            
            # Check color variance across channels
            if len(img_array.shape) == 3:  # RGB image
                r_channel = img_array[:, :, 0]
                g_channel = img_array[:, :, 1] 
                b_channel = img_array[:, :, 2]
                
                # Calculate variance within each channel
                r_var = np.var(r_channel)
                g_var = np.var(g_channel)
                b_var = np.var(b_channel)
                
                # Check if there's sufficient variation
                total_variance = r_var + g_var + b_var
                if total_variance < min_color_variance:
                    return False
                
                # Check color channel differences (should have some color, not just grayscale)
                rg_diff = np.mean(np.abs(r_channel.astype(float) - g_channel.astype(float)))
                rb_diff = np.mean(np.abs(r_channel.astype(float) - b_channel.astype(float)))
                gb_diff = np.mean(np.abs(g_channel.astype(float) - b_channel.astype(float)))
                
                color_difference = (rg_diff + rb_diff + gb_diff) / 3
                if color_difference < 5:  # Too similar across channels (grayscale)
                    return False
            
            return True
            
        except Exception:
            return False
    
    def enhance_color_preservation(self, image: Image.Image) -> Image.Image:
        """
        Ensure the image maintains good color properties
        
        Args:
            image: PIL Image to enhance
            
        Returns:
            Enhanced PIL Image
        """
        # Slightly boost saturation to prevent desaturation
        enhancer = ImageEnhance.Color(image)
        image = enhancer.enhance(1.05)  # 5% saturation boost
        
        # Ensure brightness is in reasonable range
        img_array = np.array(image)
        mean_brightness = np.mean(img_array)
        
        if mean_brightness < 50:  # Too dark
            brightness_enhancer = ImageEnhance.Brightness(image)
            image = brightness_enhancer.enhance(1.2)
        elif mean_brightness > 200:  # Too bright
            brightness_enhancer = ImageEnhance.Brightness(image)
            image = brightness_enhancer.enhance(0.9)
        
        return image

    def generate_variation(self, variation_id: int) -> Image.Image:
        """
        Generate a single variation of the source image
        
        Args:
            variation_id (int): ID for this variation
            
        Returns:
            PIL Image: Augmented image
        """
        # Start with the original image
        image = self.source_image.copy()
        
        # Apply random combinations of augmentations with validation
        augmentations = []
        max_attempts = 5  # Maximum attempts to generate a valid image
        
        for attempt in range(max_attempts):
            temp_image = image.copy()
            temp_augmentations = []
            
            # Brightness (60% chance, more conservative)
            if random.random() < 0.6:
                temp_image = self.adjust_brightness(temp_image, (0.90, 1.10))
                temp_augmentations.append("brightness")
            
            # Contrast (50% chance, more conservative)
            if random.random() < 0.5:
                temp_image = self.adjust_contrast(temp_image, (0.90, 1.10))
                temp_augmentations.append("contrast")
            
            # Saturation (70% chance, always preserve some color)
            if random.random() < 0.7:
                temp_image = self.adjust_saturation(temp_image, (0.95, 1.15))
                temp_augmentations.append("saturation")
            
            # Rotation (70% chance, smaller angles)
            if random.random() < 0.7:
                temp_image = self.rotate_image(temp_image, (-8, 8))
                temp_augmentations.append("rotation")
            
            # Noise (30% chance, less aggressive)
            if random.random() < 0.3:
                temp_image = self.add_noise(temp_image, 0.03)
                temp_augmentations.append("noise")
            
            # Blur (20% chance, lighter blur)
            if random.random() < 0.2:
                temp_image = self.add_blur(temp_image, (0.2, 0.8))
                temp_augmentations.append("blur")
            
            # Crop and resize (50% chance, less aggressive)
            if random.random() < 0.5:
                temp_image = self.crop_and_resize(temp_image, (0.92, 0.99))
                temp_augmentations.append("crop")
            
            # Perspective distortion (30% chance, much smaller distortion)
            if random.random() < 0.3:
                temp_image = self.add_perspective_distortion(temp_image, 0.03)
                temp_augmentations.append("perspective")
            
            # Enhance color preservation
            temp_image = self.enhance_color_preservation(temp_image)
            
            # Validate the result
            if self.is_valid_image(temp_image):
                augmentations = temp_augmentations
                image = temp_image
                break
            else:
                # If validation fails, try again with different random choices
                continue
        
        # If we couldn't generate a valid variation after max attempts, use a minimal variation
        if not augmentations:
            # Apply only safe transformations
            image = self.adjust_saturation(image, (1.0, 1.05))
            image = self.adjust_brightness(image, (0.98, 1.02))
            image = self.enhance_color_preservation(image)
            augmentations = ["minimal_safe"]
        
        print(f"Variation {variation_id}: Applied {', '.join(augmentations) if augmentations else 'minimal changes'}")
        
        return image
    
    def generate_variations(self, num_variations: int = 20, prefix: str = "monopoly_1_var"):
        """
        Generate multiple variations of the source image
        
        Args:
            num_variations (int): Number of variations to generate
            prefix (str): Prefix for generated filenames
        """
        print(f"Generating {num_variations} variations of {self.source_image_path}")
        print(f"Original image size: {self.source_image.size}")
        print(f"Output directory: {self.output_dir}")
        print("-" * 50)
        
        for i in range(num_variations):
            # Generate variation
            variation = self.generate_variation(i + 1)
            
            # Save with unique filename
            filename = f"{prefix}_{i+1:02d}.png"
            output_path = os.path.join(self.output_dir, filename)
            variation.save(output_path, 'PNG', quality=95)
            
            print(f"Saved: {filename}")
        
        print("-" * 50)
        print(f"✅ Successfully generated {num_variations} variations!")
        print(f"📁 Check the output directory: {self.output_dir}")

def main():
    print('Generate variations of money images')
    source = input('Enter path to source image: ')
    output = input('Enter output directory for variations: ')
    num_images = int(input('Enter number of variations to generate: '))
    prefix = input('Enter prefix for generated filenames: ')

    source_path = os.path.join(
        os.path.dirname(__file__),
        source
    )

    output_path = os.path.join(
        os.path.dirname(__file__),
        output
    )

    if not os.path.exists(source_path):
        print(f'❌ Source image not found: {source_path}')
        return
    
    # Create augmentor and generate variations
    augmentor = ImageAugmentor(source_path, output_path)
    augmentor.generate_variations(num_images, prefix)
    
    # Show final statistics
    total_images = len([f for f in os.listdir(output_path) if f.endswith(('.png', '.jpg', '.jpeg'))])
    print(f"\n📊 Total images in {output}: {total_images}")

if __name__ == '__main__':
    main()