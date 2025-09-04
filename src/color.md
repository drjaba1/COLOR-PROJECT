import matplotlib.image as mpimg
import numpy as np

def rgb_to_hsv(rgb):
    """
    Convert a single RGB pixel (array of 3 values) to HSV.
    RGB values should be in [0, 255].
    Returns (h, s, v) where h is [0, 360), s and v are [0, 1].
    """
    r, g, b = rgb / 255.0
    cmax = np.max([r, g, b])
    cmin = np.min([r, g, b])
    delta = cmax - cmin

    if delta == 0:
        h = 0
    elif cmax == r:
        h = 60 * (((g - b) / delta) % 6)
    elif cmax == g:
        h = 60 * (((b - r) / delta) + 2)
    elif cmax == b:
        h = 60 * (((r - g) / delta) + 4)

    s = 0 if cmax == 0 else delta / cmax
    v = cmax

    return np.array([h, s, v])

def extract_color_params(image_path, mask=None):
    """
    Extract color parameters from an image of a fruit.
    
    Parameters:
    - image_path: str, path to the image file (supports PNG, JPG, etc., via matplotlib).
    - mask: optional numpy array (same shape as image, boolean), to segment the fruit.
      If None, uses the entire image (assuming the fruit dominates the image).
    
    Returns:
    A dictionary with color statistics in RGB and HSV spaces:
    - mean_rgb: average RGB values [R, G, B]
    - std_rgb: standard deviation of RGB values
    - median_rgb: median RGB values
    - mean_hsv: average HSV values [H, S, V]
    - std_hsv: standard deviation of HSV values
    - median_hsv: median HSV values
    
    Note: For better results, provide a mask to isolate the fruit (e.g., via manual cropping or
    external segmentation). This function assumes the image is RGB.
    """
    # Load the image
    img = mpimg.imread(image_path)
    
    # If the image is in float [0,1], convert to uint8 [0,255]
    if img.dtype == np.float32 or img.dtype == np.float64:
        img = (img * 255).astype(np.uint8)
    
    # Ensure it's RGB (discard alpha if present)
    if img.shape[-1] == 4:
        img = img[:, :, :3]
    
    # Apply mask if provided
    if mask is not None:
        if mask.shape != img.shape[:2]:
            raise ValueError("Mask shape must match image height and width.")
        pixels = img[mask]
    else:
        # Flatten all pixels
        pixels = img.reshape(-1, 3)
    
    if len(pixels) == 0:
        raise ValueError("No pixels available after masking.")
    
    # RGB statistics
    mean_rgb = np.mean(pixels, axis=0)
    std_rgb = np.std(pixels, axis=0)
    median_rgb = np.median(pixels, axis=0)
    
    # Convert all pixels to HSV
    hsv_pixels = np.apply_along_axis(rgb_to_hsv, 1, pixels)
    
    # HSV statistics
    # Note: Hue is circular, but for simplicity, we compute linear mean/std/median.
    # For fruits with consistent hues, this should be fine; otherwise, use circular stats.
    mean_hsv = np.mean(hsv_pixels, axis=0)
    std_hsv = np.std(hsv_pixels, axis=0)
    median_hsv = np.median(hsv_pixels, axis=0)
    
    return {
        'mean_rgb': mean_rgb.tolist(),
        'std_rgb': std_rgb.tolist(),
        'median_rgb': median_rgb.tolist(),
        'mean_hsv': mean_hsv.tolist(),
        'std_hsv': std_hsv.tolist(),
        'median_hsv': median_hsv.tolist()
    }

# Example usage:
# result = extract_color_params('path/to/fruit_image.jpg')
# print(result)

# Optional: To create a simple mask (e.g., threshold on color), you could add:
# But this is basic and may need tuning for specific fruits.
# For example, for red apples:
# lower_red = np.array([100, 0, 0])
# upper_red = np.array([255, 100, 100])
# mask = np.all((img >= lower_red) & (img <= upper_red), axis=2)13.5sHow can Grok help?