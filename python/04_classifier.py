import ee
import numpy as np

ee.Initialize()

# ==============================
# Parameters
# ==============================
START_DATE = '2024-05-01'
END_DATE   = '2024-09-01'
SCALE = 10
LABEL = 'Label_re'
TARGET_CLASS = 2   # e.g., peanut

# ==============================
# Load Data
# ==============================
local_roi_file = "../data/roi_file"
roi = geemap.shp_to_ee(local_roi_file)
local_point_file = "../data/samples.shp"
points = geemap.shp_to_ee(local_point_file)

AOI = roi.geometry()

# ==============================
# Relabel samples (binary classification)
# ==============================
def relabel(fc, target):
    def f(feat):
        return feat.set(LABEL, ee.Number(feat.get('Label')).eq(target))
    return fc.map(f)

train_points = relabel(points, TARGET_CLASS)

# ==============================
# Sentinel-2 preprocessing
# ==============================
def get_s2_collection(aoi, start, end):
    s2 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
          .filterBounds(aoi)
          .filterDate(start, end)
          .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', 40)))
    return s2

# ==============================
# Feature Engineering
# ==============================
def add_indices(img):
    """
    Add spectral indices and CNDVI feature
    """

    # NDVI
    ndvi = img.normalizedDifference(['B8','B4']).rename('ndvi')

    # LSWI
    lswi = img.normalizedDifference(['B8','B11']).rename('lswi')

    # ==========================
    # Texture (GLCM)
    # ==========================
    texture = (img.select('B8')
               .toInt()
               .glcmTexture(1)
               .select(['B8_contrast']))

    # ==========================
    # CNDVI (Core Feature)
    # ==========================
    # CNDVI = NDVI variant with texture constraint
    cndvi = (img.select('B8')
             .subtract(img.select('B4'))
             .divide(
                img.select('B8')
                .add(img.select('B4'))
                .subtract(img.select('B2'))
             )
             .multiply(texture.multiply(0.00002).add(2))
             .rename('cndvi'))

    return img.addBands([ndvi, lswi, texture, cndvi])

# ==============================
# Terrain Features
# ==============================
def add_terrain():
    srtm = ee.Image("USGS/SRTMGL1_003")
    dem = ee.Algorithms.Terrain(srtm)
    return dem.select('elevation'), dem.select('slope')

# ==============================
# Build Feature Image
# ==============================
def build_image(aoi):
    s2 = get_s2_collection(aoi, START_DATE, END_DATE)

    img = (s2
           .map(add_indices)
           .median()
           .clip(aoi))

    elevation, slope = add_terrain()

    return img.addBands([elevation, slope])

image = build_image(AOI)

# ==============================
# Feature Bands
# ==============================
bands = [
    'B2','B3','B4','B8',
    'ndvi','lswi',
    'B8_contrast',   # texture
    'cndvi',         # ⭐ core feature
    'elevation','slope'
]

# ==============================
# Sample Extraction
# ==============================
sample = image.select(bands).sampleRegions(
    collection=train_points,
    properties=[LABEL],
    scale=SCALE
)

# ==============================
# Train / Validation Split
# ==============================
seed = np.random.randint(0,100)
sample = sample.randomColumn('rand', seed)

train = sample.filter(ee.Filter.lt('rand', 0.8))
val   = sample.filter(ee.Filter.gte('rand', 0.8))

# ==============================
# Hyperparameter Tuning
# ==============================
trees = ee.List.sequence(20, 120, 20)

def evaluate_tree(t):
    clf = ee.Classifier.smileRandomForest(t).train(
        features=train,
        classProperty=LABEL,
        inputProperties=bands
    )
    return val.classify(clf).errorMatrix(LABEL, 'classification').accuracy()

acc_list = trees.map(evaluate_tree).getInfo()
tree_list = trees.getInfo()

best_tree = tree_list[acc_list.index(max(acc_list))]

print("Best tree number:", best_tree)

# ==============================
# Train Final Model
# ==============================
classifier = ee.Classifier.smileRandomForest(best_tree).train(
    features=train,
    classProperty=LABEL,
    inputProperties=bands
)

# ==============================
# Classification
# ==============================
result = image.select(bands).classify(classifier.setOutputMode('PROBABILITY'))

# ==============================
# Post-processing
# ==============================
threshold = 0.7
binary = result.gt(threshold)

# Morphological filtering (noise removal)
clean = binary.focal_min(1).focal_max(1)

print("Classification finished.")