import numpy as np
from PIL import Image
from dataclasses import dataclass
from typing import List, Tuple, Optional
import math

@dataclass
class Config:
    k_colors: int = 16
    k_seed: int = 42
    max_kmeans_iterations: int = 15
    peak_threshold_multiplier: float = 0.2
    peak_distance_filter: int = 4
    walker_search_window_ratio: float = 0.35
    walker_min_search_window: float = 2.0
    walker_strength_threshold: float = 0.5
    min_cuts_per_axis: int = 4
    fallback_target_segments: int = 64
    max_step_ratio: float = 1.8

    @staticmethod
    def default():
        return Config()

class PixelSnapperError(Exception):
    pass

def validate_image_dimensions(width: int, height: int):
    if width == 0 or height == 0:
        raise PixelSnapperError("Image dimensions cannot be zero")
    if width > 10000 or height > 10000:
        raise PixelSnapperError("Image dimensions too large (max 10000x10000)")

def quantize_image(img_arr: np.ndarray, config: Config) -> np.ndarray:
    """
    img_arr: (H, W, 3) float32 array, range can be 0-255 or anything really, but we assume 0-255 here to match Rust logic (implied bytes).
    Actually Rust converts to f32.
    """
    if config.k_colors == 0:
        raise PixelSnapperError("Number of colors must be greater than 0")

    h, w, c = img_arr.shape
    pixels = img_arr.reshape(-1, 3).astype(np.float32)
    n_pixels = len(pixels)
    
    if n_pixels == 0:
        raise PixelSnapperError("Image has no pixels")

    k = min(config.k_colors, n_pixels)
    
    # Init centroids with seed
    rng = np.random.RandomState(config.k_seed)
    
    # KMeans++ initialization is used in Rust code (sort of, it uses probability proportional to distance squared)
    centroids = []
    # Pick first center
    first_idx = rng.randint(0, n_pixels)
    centroids.append(pixels[first_idx])
    
    distances = np.full(n_pixels, np.inf, dtype=np.float32)
    
    for _ in range(1, k):
        last_c = centroids[-1]
        dist_sq = np.sum((pixels - last_c)**2, axis=1)
        distances = np.minimum(distances, dist_sq)
        
        sum_sq_dist = np.sum(distances)
        if sum_sq_dist <= 0:
            idx = rng.randint(0, n_pixels)
            centroids.append(pixels[idx])
        else:
            probs = distances / sum_sq_dist
            idx = rng.choice(n_pixels, p=probs)
            centroids.append(pixels[idx])
            
    centroids = np.array(centroids)
    prev_centroids = centroids.copy()
    
    # KMeans iteration
    for iteration in range(config.max_kmeans_iterations):
        # Assign pixels to nearest centroid
        # Using broadcasting can be memory intensive for large images. 
        # Let's use a simpler approach or chunks if needed. For now simplest:
        
        # Distance matrix: (N, K)
        # To avoid massive memory, iterate over centroids
        labels = np.zeros(n_pixels, dtype=np.int32)
        min_dists = np.full(n_pixels, np.inf, dtype=np.float32)
        
        for i, c_val in enumerate(centroids):
            dist = np.sum((pixels - c_val)**2, axis=1)
            mask = dist < min_dists
            min_dists[mask] = dist[mask]
            labels[mask] = i
            
        # Update centroids
        counts = np.bincount(labels, minlength=k)
        new_centroids = np.zeros_like(centroids)
        
        for i in range(k):
            if counts[i] > 0:
                new_centroids[i] = np.mean(pixels[labels == i], axis=0)
            else:
                 new_centroids[i] = centroids[i] # Keep old if empty? or re-init? Rust code keeps old effectively (checks counts > 0)
        
        centroids = new_centroids
        
        # Check convergence
        if iteration > 0:
            movements = np.sum((centroids - prev_centroids)**2, axis=1)
            max_movement = np.max(movements)
            if max_movement < 0.01:
                break
        
        prev_centroids = centroids.copy()

    # Final assignment
    final_img = np.zeros_like(pixels)
    min_dists = np.full(n_pixels, np.inf, dtype=np.float32)
    best_colors = np.zeros((n_pixels, 3), dtype=np.uint8)
    
    # Rust snaps centroids to u8 immediately for output
    rounded_centroids = np.clip(np.round(centroids), 0, 255).astype(np.uint8)

    for i, c_val in enumerate(centroids): # Use float centroids for distance
        dist = np.sum((pixels - c_val)**2, axis=1)
        mask = dist < min_dists
        min_dists[mask] = dist[mask]
        best_colors[mask] = rounded_centroids[i]
        
    return best_colors.reshape(h, w, 3)

def compute_profiles(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h, w, _ = img.shape
    if w < 3 or h < 3:
        raise PixelSnapperError("Image too small (minimum 3x3)")
        
    # Convert to grayscale
    gray = 0.299 * img[:,:,0] + 0.587 * img[:,:,1] + 0.114 * img[:,:,2]
    gray = gray.astype(np.float64)
    
    col_proj = np.zeros(w, dtype=np.float64)
    row_proj = np.zeros(h, dtype=np.float64)
    
    # Gradients - simplified vectorization
    # x gradient: abs(right - left)
    # Rust loop: x from 1 to w-1
    grad_x = np.abs(gray[:, 2:] - gray[:, :-2]) # width is w-2, corresponds to indices 1..w-1
    col_proj[1:-1] = np.sum(grad_x, axis=0)
    
    # y gradient: abs(bottom - top)
    # Rust loop: y from 1 to h-1
    grad_y = np.abs(gray[2:, :] - gray[:-2, :])
    row_proj[1:-1] = np.sum(grad_y, axis=1)
    
    return col_proj, row_proj

def estimate_step_size(profile: np.ndarray, config: Config) -> Optional[float]:
    if len(profile) == 0:
        return None
        
    max_val = np.max(profile)
    if max_val == 0:
        return None
        
    threshold = max_val * config.peak_threshold_multiplier
    
    # Find peaks: > threshold, >= prev, >= next
    # indices 1..len-1
    peaks = []
    for i in range(1, len(profile) - 1):
        if (profile[i] > threshold and 
            profile[i] >= profile[i-1] and 
            profile[i] >= profile[i+1]):
            peaks.append(i)
            
    if len(peaks) < 2:
        return None
        
    clean_peaks = [peaks[0]]
    for p in peaks[1:]:
        if p - clean_peaks[-1] > (config.peak_distance_filter - 1):
            clean_peaks.append(p)
            
    if len(clean_peaks) < 2:
        return None
        
    diffs = np.diff(clean_peaks)
    median_diff = float(np.median(diffs))
    return median_diff

def resolve_step_sizes(
    step_x_opt: Optional[float],
    step_y_opt: Optional[float],
    width: int,
    height: int,
    config: Config
) -> Tuple[float, float]:
    
    if step_x_opt is not None and step_y_opt is not None:
        sx, sy = step_x_opt, step_y_opt
        ratio = sx / sy if sx > sy else sy / sx
        if ratio > config.max_step_ratio:
            smaller = min(sx, sy)
            return (smaller, smaller)
        else:
            avg = (sx + sy) / 2.0
            return (avg, avg)
            
    elif step_x_opt is not None:
        return (step_x_opt, step_x_opt)
    
    elif step_y_opt is not None:
        return (step_y_opt, step_y_opt)
        
    else:
        fallback = max(1.0, float(min(width, height)) / float(config.fallback_target_segments))
        return (fallback, fallback)

def walk(profile: np.ndarray, step_size: float, limit: int, config: Config) -> List[int]:
    if len(profile) == 0:
        raise PixelSnapperError("Cannot walk on empty profile")
        
    cuts = [0]
    current_pos = 0.0
    search_window = max(step_size * config.walker_search_window_ratio, config.walker_min_search_window)
    mean_val = float(np.mean(profile))
    
    while current_pos < limit:
        target = current_pos + step_size
        if target >= limit:
            cuts.append(limit)
            break
            
        start_search = int(max(target - search_window, current_pos + 1.0))
        end_search = int(min(target + search_window, float(limit)))
        
        if end_search <= start_search:
            current_pos = target
            continue

        # Find max in window with tie-breaking for distance to target
        best_val = -1.0
        best_idx = start_search
        
        # Iterate to find best
        # Optimization: use numpy for value check, then handle ties? 
        # Or just simple loop, window is usually small.
        for i in range(start_search, end_search):
            val = profile[i]
            if val > best_val:
                best_val = val
                best_idx = i
            elif val == best_val:
                # Tie: pick closest to target
                if abs(i - target) < abs(best_idx - target):
                    best_idx = i
        
        max_val = best_val
        max_idx = best_idx
        
        if max_val > mean_val * config.walker_strength_threshold:
            cuts.append(max_idx)
            current_pos = float(max_idx)
        else:
            cuts.append(int(target))
            current_pos = target
            
    return cuts

def sanitize_cuts(cuts: List[int], limit: int) -> List[int]:
    if limit == 0:
        return [0]
        
    cuts_arr = np.array(cuts)
    
    # Clip and handle 0
    cuts_arr = np.clip(cuts_arr, 0, limit)
    
    if not np.any(cuts_arr == 0):
        cuts_arr = np.insert(cuts_arr, 0, 0)
    if not np.any(cuts_arr == limit):
        cuts_arr = np.append(cuts_arr, limit)
        
    # Sort and unique
    return sorted(list(set(cuts_arr)))

def snap_uniform_cuts(
    profile: np.ndarray,
    limit: int,
    target_step: float,
    config: Config,
    min_required: int,
) -> List[int]:
    if limit == 0: return [0]
    if limit == 1: return [0, 1]
    
    if math.isfinite(target_step) and target_step > 0.0:
        desired_cells = int(round(limit / target_step))
    else:
        desired_cells = 0
        
    desired_cells = max(desired_cells, max(1, min_required - 1))
    desired_cells = min(desired_cells, limit)
    
    cell_width = limit / float(desired_cells)
    search_window = max(cell_width * config.walker_search_window_ratio, config.walker_min_search_window)
    mean_val = np.mean(profile) if len(profile) > 0 else 0.0
    
    cuts = [0]
    for idx in range(1, desired_cells):
        target = cell_width * float(idx)
        prev = cuts[-1]
        
        if prev + 1 >= limit:
            break
            
        start = int(max(math.floor(target - search_window), prev + 1, 0))
        end = int(min(math.ceil(target + search_window), limit - 1))
        
        if end < start:
            start = prev + 1
            end = start
            
        best_idx = min(start, max(0, len(profile) - 1))
        best_val = -1.0
        
        # Search range inclusive of end in Rust logic? 
        # Rust: for i in start..=end.min(...) -> inclusive
        search_limit = min(end, len(profile) - 1)
        
        # Optimize with slice
        if start <= search_limit:
             sl = profile[start:search_limit+1]
             if len(sl) > 0:
                 local_arg = np.argmax(sl)
                 best_val = sl[local_arg]
                 best_idx = start + local_arg
        
        strength_threshold = mean_val * config.walker_strength_threshold
        
        if best_val < strength_threshold:
            fallback_idx = int(round(target))
            if fallback_idx <= prev:
                fallback_idx = prev + 1
            if fallback_idx >= limit:
                fallback_idx = max(limit - 1, prev + 1)
            best_idx = fallback_idx
            
        cuts.append(best_idx)
        
    if cuts[-1] != limit:
        cuts.append(limit)
        
    return sanitize_cuts(cuts, limit)

def stabilize_cuts(
    profile: np.ndarray,
    cuts: List[int],
    limit: int,
    sibling_cuts: List[int],
    sibling_limit: int,
    config: Config
) -> List[int]:
    if limit == 0: return [0]
    
    cuts = sanitize_cuts(cuts, limit)
    min_required = min(limit + 1, max(config.min_cuts_per_axis, 2))
    
    axis_cells = max(0, len(cuts) - 1)
    sibling_cells = max(0, len(sibling_cuts) - 1)
    
    sibling_has_grid = (sibling_limit > 0 and 
                        sibling_cells >= max(0, min_required - 1) and 
                        sibling_cells > 0)
                        
    steps_skewed = False
    if sibling_has_grid and axis_cells > 0:
        axis_step = float(limit) / axis_cells
        sibling_step = float(sibling_limit) / sibling_cells
        step_ratio = axis_step / sibling_step
        if step_ratio > config.max_step_ratio or step_ratio < (1.0 / config.max_step_ratio):
            steps_skewed = True

    has_enough = len(cuts) >= min_required
    
    if has_enough and not steps_skewed:
        return cuts
        
    # Calculate target step
    if sibling_has_grid:
        target_step = float(sibling_limit) / sibling_cells
    elif config.fallback_target_segments > 1:
        target_step = float(limit) / config.fallback_target_segments
    elif axis_cells > 0:
        target_step = float(limit) / axis_cells
    else:
        target_step = float(limit)
        
    if not math.isfinite(target_step) or target_step <= 0.0:
        target_step = 1.0
        
    return snap_uniform_cuts(profile, limit, target_step, config, min_required)

def stabilize_both_axes(
    profile_x: np.ndarray,
    profile_y: np.ndarray,
    raw_col_cuts: List[int],
    raw_row_cuts: List[int],
    width: int,
    height: int,
    config: Config
) -> Tuple[List[int], List[int]]:
    
    col_cuts_pass1 = stabilize_cuts(profile_x, raw_col_cuts, width, raw_row_cuts, height, config)
    row_cuts_pass1 = stabilize_cuts(profile_y, raw_row_cuts, height, raw_col_cuts, width, config)
    
    col_cells = max(1, len(col_cuts_pass1) - 1)
    row_cells = max(1, len(row_cuts_pass1) - 1)
    
    col_step = float(width) / col_cells
    row_step = float(height) / row_cells
    
    ratio = col_step / row_step if col_step > row_step else row_step / col_step
    
    if ratio > config.max_step_ratio:
        target_step = min(col_step, row_step)
        
        final_col_cuts = col_cuts_pass1
        if col_step > target_step * 1.2:
            final_col_cuts = snap_uniform_cuts(profile_x, width, target_step, config, config.min_cuts_per_axis)
            
        final_row_cuts = row_cuts_pass1
        if row_step > target_step * 1.2:
            final_row_cuts = snap_uniform_cuts(profile_y, height, target_step, config, config.min_cuts_per_axis)
            
        return final_col_cuts, final_row_cuts
    else:
        return col_cuts_pass1, row_cuts_pass1

def resample(img: np.ndarray, cols: List[int], rows: List[int]) -> np.ndarray:
    if len(cols) < 2 or len(rows) < 2:
        raise PixelSnapperError("Insufficient grid cuts for resampling")
        
    out_w = max(1, len(cols) - 1)
    out_h = max(1, len(rows) - 1)
    
    final_img = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    
    # We iterate over the grid cells
    # Optimization: using bincount or similar is tricky on 3D colors.
    # Simple loop is fine for pixel art sizes usually. 
    # If slow, we can optimize.
    
    for y_i in range(out_h):
        ys, ye = rows[y_i], rows[y_i+1]
        for x_i in range(out_w):
            xs, xe = cols[x_i], cols[x_i+1]
            
            if xe <= xs or ye <= ys:
                continue
            
            # Extract block
            block = img[ys:ye, xs:xe, :]
            
            # Flatten to list of colors
            pixels = block.reshape(-1, 3)
            
            # Count occurrences using unique
            # Convert to void type to count rows easily
            # actually simple way:
            colors, counts = np.unique(pixels, axis=0, return_counts=True)
            
            if len(colors) > 0:
                most_freq_idx = np.argmax(counts)
                # If tie, we might want consistent tie breaking, but numpy's argmax takes first.
                # Rust does sort by count then color. Numpy unique returns sorted unique elements.
                # So if counts are equal, it picks based on color sort order (implicit).
                # But we need primary sort key = count desc.
                # Let's match Rust roughly:
                
                # Sort by count desc, then color asc
                # structured
                dtype = [('count', int), ('r', int), ('g', int), ('b', int)]
                structured = np.zeros(len(colors), dtype=dtype)
                structured['count'] = counts
                structured['r'] = colors[:, 0]
                structured['g'] = colors[:, 1]
                structured['b'] = colors[:, 2]
                
                # We want descending count.
                # np.sort orders ascending.
                # So we can Negate count if we want
                # Actually let's just use lexsort?
                # lexsort keys: (secondary, primary) -> (r, g, b, -count)
                # But color sort logic in Rust was a.0.cmp(&b.0) for ties. a.0 is [u8;3].
                
                # Just taking max count is usually enough for visual diffs, but for 1:1 port:
                # We can just pick the one with max count. If there are multiple max counts, we want the "smallest" color.
                
                max_c = np.max(counts)
                candidates_mask = counts == max_c
                candidates = colors[candidates_mask]
                
                # Find smallest color by lexicographical order
                # candidates is already sorted by color because np.unique returns sorted unique elements!
                # So the first candidate is the smallest color.
                winner = candidates[0]
                final_img[y_i, x_i] = winner
                
    return final_img

def process_image(input_img: np.ndarray, config: Optional[Config] = None) -> np.ndarray:
    """
    input_img: (H, W, 3) numpy array, uint8.
    Returns: (NewH, NewW, 3) numpy array, uint8.
    """
    if config is None:
        config = Config.default()
        
    h, w, c = input_img.shape
    validate_image_dimensions(w, h)
    
    # Quantize
    quantized_img = quantize_image(input_img.astype(np.float32), config)
    
    # Compute profiles
    profile_x, profile_y = compute_profiles(quantized_img)
    
    # Estimate steps
    step_x_opt = estimate_step_size(profile_x, config)
    step_y_opt = estimate_step_size(profile_y, config)
    
    step_x, step_y = resolve_step_sizes(step_x_opt, step_y_opt, w, h, config)
    
    # Walk
    raw_col_cuts = walk(profile_x, step_x, w, config)
    raw_row_cuts = walk(profile_y, step_y, h, config)
    
    # Stabilize
    col_cuts, row_cuts = stabilize_both_axes(
        profile_x, profile_y, raw_col_cuts, raw_row_cuts, w, h, config
    )
    
    # Resample
    output_img = resample(quantized_img, col_cuts, row_cuts)
    
    return output_img
