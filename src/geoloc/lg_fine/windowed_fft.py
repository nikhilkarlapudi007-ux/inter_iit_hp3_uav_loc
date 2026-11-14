"""Translation-only FFT proposals for queries larger than a reference tile."""
from fine_core import query_fft


def templates(structural, mask, tile_shape, window_size):
    full = query_fft(structural, mask, tile_shape)
    if full is not None:
        return [(0, 0, full)]
    height, width = mask.shape
    _, tile_h, tile_w = tile_shape
    if not window_size or (height <= tile_h and width <= tile_w):
        return []
    h, w = min(height, tile_h, window_size), min(width, tile_w, window_size)
    dy, dx = height - h, width - w
    center = (dy // 2, dx // 2)
    if height >= width:
        origins = [center, (dy // 4, center[1]), (3 * dy // 4, center[1])]
    else:
        origins = [center, (center[0], dx // 4), (center[0], 3 * dx // 4)]
    result = []
    for r, c in dict.fromkeys(origins):
        valid = mask[r:r+h, c:c+w]
        if valid.mean() < .5:
            continue
        spectrum = query_fft(structural[:, r:r+h, c:c+w], valid, tile_shape)
        if spectrum is not None:
            result.append((r, c, spectrum))
    return result


def full_origin(peak_row, peak_col, window_row, window_col):
    return peak_row - window_row, peak_col - window_col
