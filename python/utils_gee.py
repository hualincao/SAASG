import ee

# =============================
# Sentinel-2 Collection
# =============================
def get_s2_collection(aoi, start, end, cloud=40):
    return (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
            .filterBounds(aoi)
            .filterDate(start, end)
            .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', cloud)))


# =============================
# Spectral Indices
# =============================
def add_spectral_indices(img):

    ndvi = img.normalizedDifference(['B8','B4']).rename('ndvi')

    lswi = img.normalizedDifference(['B8','B11']).rename('lswi')

    gcvi = img.expression(
        'NIR / GREEN - 1',
        {'NIR': img.select('B8'), 'GREEN': img.select('B3')}
    ).rename('gcvi')

    mndwi = img.normalizedDifference(['B2','B11']).rename('mndwi')

    ndbi = img.normalizedDifference(['B11','B8']).rename('ndbi')

    # Tasseled Cap Brightness (TCB)
    tcb = img.expression(
        "0.3029*B2 + 0.2786*B3 + 0.4733*B4 + 0.5599*B8 + 0.508*B11 + 0.1872*B12",
        {
            'B2': img.select('B2'),
            'B3': img.select('B3'),
            'B4': img.select('B4'),
            'B8': img.select('B8'),
            'B11': img.select('B11'),
            'B12': img.select('B12')
        }
    ).rename('tcb')

    return img.addBands([ndvi, lswi, gcvi, mndwi, ndbi, tcb])


# =============================
# Texture + CNDVI
# =============================
def add_texture_cndvi(img):

    texture = (img.select('B8')
               .toInt()
               .glcmTexture(1)
               .select(['B8_contrast','B8_ent','B8_corr','B8_asm']))

    cndvi = (img.select('B8')
             .subtract(img.select('B4'))
             .divide(
                img.select('B8')
                .add(img.select('B4'))
                .subtract(img.select('B2'))
             )
             .multiply(texture.select('B8_contrast').multiply(0.00002).add(2))
             .rename('cndvi'))

    return img.addBands(texture).addBands(cndvi)


# =============================
# Multi-temporal S2 Stack
# =============================
def build_s2_stack(aoi, year, months=[4,5,6,8]):

    img_list = []

    for m in months:
        start = ee.Date(f'{year}-{m:02d}-01')
        end   = start.advance(30, 'day')

        s2 = get_s2_collection(aoi, start, end)

        img = (s2
               .map(add_spectral_indices)
               .map(add_texture_cndvi)
               .median())

        # rename bands with month suffix
        bands = img.bandNames()
        new_names = bands.map(lambda b: ee.String(b).cat(f'_{m}'))
        img = img.rename(new_names)

        img_list.append(img)

    return ee.Image.cat(img_list)


# =============================
# Sentinel-1 Features
# =============================
def build_s1_stack(aoi, year, months=[4,5,6,7,8]):

    vh_list = []
    vv_list = []
    rvi_list = []
    vvvh_list = []

    for m in months:
        start = ee.Date(f'{year}-{m:02d}-01')
        end   = start.advance(30, 'day')

        s1 = (ee.ImageCollection("COPERNICUS/S1_GRD")
              .filter(ee.Filter.eq('instrumentMode', 'IW'))
              .filter(ee.Filter.eq('orbitProperties_pass', 'ASCENDING'))
              .filterBounds(aoi)
              .filterDate(start, end))

        vh = s1.select('VH').mean().rename(f'VH_{m}')
        vv = s1.select('VV').mean().rename(f'VV_{m}')

        rvi = vh.divide(vh.add(vv)).multiply(4).rename(f'RVI_{m}')
        vvvh = vh.divide(vv).rename(f'VVVH_{m}')

        vh_list.append(vh)
        vv_list.append(vv)
        rvi_list.append(rvi)
        vvvh_list.append(vvvh)

    return ee.Image.cat(vh_list + vv_list + rvi_list + vvvh_list)


# =============================
# NDVI Temporal Difference
# =============================
def add_ndvi_diff(aoi):

    s2_1 = get_s2_collection(aoi, '2024-08-01', '2024-08-15')
    s2_2 = get_s2_collection(aoi, '2024-08-15', '2024-08-30')

    img1 = s2_1.map(add_spectral_indices).median()
    img2 = s2_2.map(add_spectral_indices).median()

    ndvi_diff = (img1.select('ndvi')
                 .subtract(img2.select('ndvi'))
                 .divide(img1.select('ndvi').add(img2.select('ndvi')))
                 .rename('ndvi_diff'))

    return ndvi_diff


# =============================
# Terrain
# =============================
def add_terrain():
    srtm = ee.Image("USGS/SRTMGL1_003")
    dem = ee.Algorithms.Terrain(srtm)
    return dem.select('elevation'), dem.select('slope')


# =============================
# Full Feature Image
# =============================
def build_feature_image(aoi, year=2024):

    s2_stack = build_s2_stack(aoi, year)
    s1_stack = build_s1_stack(aoi, year)

    elevation, slope = add_terrain()
    ndvi_diff = add_ndvi_diff(aoi)

    return (s2_stack
            .addBands(s1_stack)
            .addBands(elevation)
            .addBands(slope)
            .addBands(ndvi_diff)
            .clip(aoi))