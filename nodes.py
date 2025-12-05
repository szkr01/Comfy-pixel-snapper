import torch
import numpy as np
from .pixel_snapper import process_image, Config

class PixelSnapperNode:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "k_colors": ("INT", {
                    "default": 16, 
                    "min": 1,
                    "max": 256, 
                    "step": 1,
                    "display": "number" 
                }),
                "k_seed": ("INT", {
                    "default": 42, 
                    "min": 0, 
                    "max": 0xffffffffffffffff,
                    "step": 1,
                    "display": "number" 
                }),
            },
            "optional": {
                "max_kmeans_iterations": ("INT", {"default": 15, "min": 1, "max": 100}),
                "peak_threshold_multiplier": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01}),
                "walker_strength_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "snap"
    CATEGORY = "SpriteFusion"

    def snap(self, image, k_colors, k_seed, max_kmeans_iterations=15, peak_threshold_multiplier=0.2, walker_strength_threshold=0.5):
        # image is (B, H, W, C) in float32 0..1 range
        
        batch_size, h, w, c = image.shape
        out_images = []
        
        config = Config.default()
        config.k_colors = k_colors
        config.k_seed = k_seed
        config.max_kmeans_iterations = max_kmeans_iterations
        config.peak_threshold_multiplier = peak_threshold_multiplier
        config.walker_strength_threshold = walker_strength_threshold
        
        for i in range(batch_size):
            # Convert to numpy uint8 (0-255)
            # Ensure we clamp first just in case
            img_np = (image[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            
            # Process
            try:
                snapped_np = process_image(img_np, config)
            except Exception as e:
                print(f"PixelSnapper Error: {e}")
                # Fallback to original if error? or re-raise?
                # Let's re-raise to be informative.
                raise e
            
            # Convert back to float32 0..1
            snapped_float = snapped_np.astype(np.float32) / 255.0
            
            # Append to list (we will stack later, but sizes might differ!)
            # Wait, if we have a batch, can we return different sizes?
            # ComfyUI usually expects consistent batch sizes if stacked.
            # But process_image could result in different grid sizes if the inputs are different 
            # (though usually batch inputs are same size).
            # IF inputs are same size, grid detection *should* be consistent if content is similar.
            # But if content differs drastically, grid result might differ slightly?
            # Rust logic: stabilization stabilizes within 1 image.
            # For a batch, we must return a Tensor. Tensor must have fixed dimensions.
            # If dimensions differ, we can't stack.
            # ComfyUI nodes typically process batches. If the result is variable size per item, we have a problem.
            # However, usually users pass a batch of frames (animation).
            # In that case, we should probably enforce a common grid? or perhaps just run independently.
            # If running independently results in different sizes, we cannot stack.
            
            # For now, let's assume we implement standard batch processing. 
            # If sizes differ, we might need to pad or error. 
            # Or better, we only return the first image? No.
            # Let's verify behavior. Ideally for animation, the grid is constant. 
            # The tool in Rust is single image.
            # We will process each. If sizes mismatch, we might have to error or force pad.
            # Since this is "Pixel Snapper", the grid size basically depends on the content frequency.
            # If we process a batch, we hope they result in same size.
            
            out_images.append(snapped_float)

        # Check sizes
        if not out_images:
            return (torch.empty(0),)
            
        first_shape = out_images[0].shape
        for idx, img in enumerate(out_images):
            if img.shape != first_shape:
                # Mismatch found
                raise ValueError(f"Batch processing resulted in different image sizes at index {idx}. Cannot stack tensors.")
                
        # Stack
        result = torch.from_numpy(np.stack(out_images))
        return (result,)

NODE_CLASS_MAPPINGS = {
    "SpriteFusionPixelSnapper": PixelSnapperNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SpriteFusionPixelSnapper": "Pixel Snapper"
}
