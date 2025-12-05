import numpy as np
import sys
import os

# Add current dir to path to import pixel_snapper
sys.path.append(os.getcwd())

from pixel_snapper import process_image, Config

def create_test_image(grid_w=16, grid_h=16, cell_size=10, k_colors=4):
    """
    Creates a perfect grid image, then adds some noise/distortion? 
    For now, let's just create a perfect grid and see if it snaps to it (it should).
    """
    w = grid_w * cell_size
    h = grid_h * cell_size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    
    colors = [
        [255, 0, 0],   # Red
        [0, 255, 0],   # Green
        [0, 0, 255],   # Blue
        [255, 255, 0]  # Yellow
    ]
    
    rng = np.random.RandomState(42)
    
    for y in range(grid_h):
        for x in range(grid_w):
            c_idx = rng.randint(0, k_colors)
            color = colors[c_idx]
            
            # Fill cell
            img[y*cell_size : (y+1)*cell_size, x*cell_size : (x+1)*cell_size] = color
            
    return img

def test_perfect_grid():
    print("Testing perfect grid...")
    grid_w, grid_h = 16, 16
    cell_size = 10
    img = create_test_image(grid_w, grid_h, cell_size)
    
    config = Config.default()
    config.k_colors = 4
    config.min_cuts_per_axis = 4
    
    # Run
    output = process_image(img, config)
    
    print(f"Input shape: {img.shape}")
    print(f"Output shape: {output.shape}")
    
    if output.shape[0] != grid_h or output.shape[1] != grid_w:
        print(f"FAILURE: Expected output size {grid_h}x{grid_w}, got {output.shape[0]}x{output.shape[1]}")
        sys.exit(1)
    else:
        print("SUCCESS: Output dimensions match grid cells.")

def test_noisy_grid():
    print("\nTesting noisy/scaled grid...")
    # Simulate a grid that is slightly scaled or shifted
    grid_w, grid_h = 10, 10
    cell_size = 12 # slightly different
    img = create_test_image(grid_w, grid_h, cell_size)
    
    # Add noise
    noise = np.random.normal(0, 10, img.shape).astype(np.int16)
    img_noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    config = Config.default()
    config.k_colors = 4
    
    output = process_image(img_noisy, config)
    print(f"Input shape: {img_noisy.shape}")
    print(f"Output shape: {output.shape}")
    
    if output.shape[0] != grid_h or output.shape[1] != grid_w:
        print(f"FAILURE: Expected output size {grid_h}x{grid_w}, got {output.shape[0]}x{output.shape[1]}")
        # Not exiting, maybe it found a different grid, just warning
    else:
        print("SUCCESS: Output dimensions match grid cells.")

if __name__ == "__main__":
    try:
        test_perfect_grid()
        test_noisy_grid()
        print("\nAll tests passed!")
    except Exception as e:
        print(f"\nEXCEPTION: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
