import ee
import numpy as np
from tqdm import tqdm

from gee.data_preprocess import load_s2
from gee.feature_extraction import add_ndvi
from python.02_ms_twdtw import dtw

ee.Initialize()

# ===== Candidate point generation =====
def generate_points(roi, n=100):
    """
    Randomly generate candidate sample points within a bounding box.

    Parameters:
        roi : [min_lon, min_lat, max_lon, max_lat]
        n   : number of points

    Returns:
        ee.FeatureCollection of random points
    """
    pts = []
    for _ in range(n):
        lon = np.random.uniform(roi[0], roi[2])
        lat = np.random.uniform(roi[1], roi[3])
        pts.append(ee.Feature(ee.Geometry.Point([lon, lat])))
    return ee.FeatureCollection(pts)

# ===== Example ROI =====
roi = [115, 35, 118, 38]
points = generate_points(roi)

# ===== Sentinel-2 processing =====
s2 = load_s2('2024-03-01', '2024-11-30', points.geometry())
s2 = s2.map(add_ndvi)

# ===== Continue with the original workflow =====
print("Grid transfer module completed")