import numpy as np

def add_3d_coordinates(df, add_random_spread=False, spread_mm=2.5):
    # add z coordinates based on slice numbers
    def get_slice_number(slice_name):
        try:
            return int(slice_name.split('_')[1])
        except:
            return None
    df['slice_number'] = df['slice'].apply(get_slice_number)
    print(f"\nSlice numbers found: {sorted(df['slice_number'].unique())}")
    print("\nData points per slice:")
    slice_counts = df['slice_number'].value_counts().sort_index()
    for slice_num, count in slice_counts.items():
        print(f"Slice {slice_num}: {count} data points")
    
    # compute z range
    slice_min = df['slice_number'].min()
    slice_max = df['slice_number'].max()
    num_slices = slice_max - slice_min + 1 if slice_max is not None and slice_min is not None else 1
    z_range = (num_slices - 1) * 5  # 5mm per slice
    df['z_mm'] = ((df['slice_number'] - slice_min) / (slice_max - slice_min) * z_range + 2.5) if num_slices > 1 else 2.5
    if add_random_spread:
        np.random.seed(24254673)
        random_spread = np.random.uniform(-spread_mm, spread_mm, len(df))
        df['z_mm'] = df['z_mm'] + random_spread
        df['z_mm'] = np.maximum(0, df['z_mm'])
        print("\nAdded random Z spread (±2.5mm).")
    else:
        print("\nNo random Z spread added.")
    
    # set x and y from centroids
    df['x_mm'] = df['centroid_x']
    df['y_mm'] = df['centroid_y']
    print(f"\nCoordinate ranges before scaling:")
    print(f"X: {df['x_mm'].min():.3f} to {df['x_mm'].max():.3f} pixels")
    print(f"Y: {df['y_mm'].min():.3f} to {df['y_mm'].max():.3f} pixels")
    print(f"Z: {df['z_mm'].min():.3f} to {df['z_mm'].max():.3f} mm")
    return df

def scale_xy_to_z_range(df):
    # scale x and y to match z range
    z_min, z_max = df['z_mm'].min(), df['z_mm'].max()
    z_range = z_max - z_min
    x_min, x_max = df['x_mm'].min(), df['x_mm'].max()
    y_min, y_max = df['y_mm'].min(), df['y_mm'].max()
    x_range = x_max - x_min
    y_range = y_max - y_min
    max_pixel_range = max(x_range, y_range)
    scale_factor = z_range / max_pixel_range if max_pixel_range > 0 else 1.0
    df['x_mm'] = (df['x_mm'] - x_min) * scale_factor + z_min
    df['y_mm'] = (df['y_mm'] - y_min) * scale_factor + z_min
    print(f"\nCoordinate ranges after uniform scaling x and y to Z range:")
    print(f"X: {df['x_mm'].min():.3f} to {df['x_mm'].max():.3f} mm")
    print(f"Y: {df['y_mm'].min():.3f} to {df['y_mm'].max():.3f} mm")
    print(f"Z: {df['z_mm'].min():.3f} to {df['z_mm'].max():.3f} mm")
    return df

def scale_features(df, feature_cols):
    # scale features to max coordinate range
    coord_cols = ['x_mm', 'y_mm', 'z_mm']
    max_range = max(df[col].max() - df[col].min() for col in coord_cols)
    for feature in feature_cols:
        feat_min = df[feature].min()
        feat_range = df[feature].max() - feat_min
        if feat_range > 0:
            df[f"{feature}_scaled"] = (df[feature] - feat_min) / feat_range * max_range
        else:
            df[f"{feature}_scaled"] = 0
    return df