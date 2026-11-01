"""Run with python -m unittest -v test_pipeline. Raster tests skip if unavailable."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from shapely.geometry import Point, box
from geo_utils import (GEOD, TileIndex, body_to_ned, candidate_indices, choose_utm,
                       estimate_footprint, make_transformers, noisy_location,
                       undistort_normalized)
from generate_csvs import generate_approx_locations, generate_candidates


def camera_row(**updates):
    """Create a small zero-distortion camera fixture for geometry checks."""
    values = dict(filename="query.png", lat_gtruth=19.12, lon_gtruth=73.08, alt=100.,
                  yaw=0., pitch=0., roll=0., cam_fx=200., cam_fy=200.,
                  cam_cx=159.5, cam_cy=127.5, cam_k1=0., cam_k2=0., cam_k3=0.,
                  cam_p1=0., cam_p2=0.)
    values.update(updates)
    return SimpleNamespace(**values)


class GeometryTests(unittest.TestCase):
    def test_rotation(self):
        np.testing.assert_allclose(body_to_ned(0, 0, 0), np.eye(3))
        np.testing.assert_allclose(body_to_ned(90, 0, 0) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(body_to_ned(360, 0, 360), np.eye(3), atol=1e-12)

    def test_undistortion(self):
        row = camera_row(cam_k1=-0.1, cam_k2=0.01, cam_p1=0.001, cam_p2=-0.002)
        xy = np.array([[0.3, 0.4], [-0.5, 0.2], [0., 0.]])
        x, y = xy.T
        r2 = x*x+y*y
        radial = 1+row.cam_k1*r2+row.cam_k2*r2*r2
        distorted = np.column_stack([x*radial+2*row.cam_p1*x*y+row.cam_p2*(r2+2*x*x),
                                     y*radial+row.cam_p1*(r2+2*y*y)+2*row.cam_p2*x*y])
        pixels = distorted*[row.cam_fx, row.cam_fy]+[row.cam_cx, row.cam_cy]
        np.testing.assert_allclose(undistort_normalized(pixels, row), xy, atol=1e-8)

    def test_footprint_and_altitude_scale(self):
        row = camera_row()
        tm, _ = make_transformers(choose_utm(row.lon_gtruth, row.lat_gtruth))
        f1 = estimate_footprint(row, tm)
        f2 = estimate_footprint(camera_row(alt=200), tm)
        self.assertTrue(f1.covers(Point(*tm.transform(row.lon_gtruth, row.lat_gtruth))))
        self.assertAlmostEqual(f2.area/f1.area, 4, places=4)
        self.assertAlmostEqual(f1.area, (319/200*100)*(255/200*100), delta=25)

    def test_horizon_rejected(self):
        row = camera_row(pitch=90)
        tm, _ = make_transformers(choose_utm(row.lon_gtruth, row.lat_gtruth))
        with self.assertRaises(ValueError):
            estimate_footprint(row, tm)

    def test_noise_reproducible_and_bounded(self):
        a = noisy_location(73.08, 19.12, "a", 42)
        self.assertEqual(a, noisy_location(73.08, 19.12, "a", 42))
        self.assertNotEqual(a, noisy_location(73.08, 19.12, "b", 42))
        _, _, d = GEOD.inv(73.08, 19.12, a[0], a[1])
        self.assertLessEqual(d, 5000)
        self.assertAlmostEqual(d, a[2], places=5)
        samples = [noisy_location(73.08, 19.12, str(i), 42)[2] for i in range(2000)]
        self.assertAlmostEqual(np.mean((np.array(samples)/5000)**2), 0.5, delta=0.025)

    def test_boundary_candidates_not_centres(self):
        tm, _ = make_transformers(choose_utm(73.08, 19.12))
        x, y = tm.transform(73.08, 19.12)
        tiles = [dict(bounds=[x+4900,y-100,x+5700,y+700]),
                 dict(bounds=[x+7000,y-100,x+7800,y+700])]
        result = candidate_indices(TileIndex(tiles), 73.08,19.12,tm)
        self.assertEqual(result, [0])

    def test_multi_tile_membership(self):
        tiles = [dict(bounds=[0,0,800,800]),dict(bounds=[400,0,1200,800])]
        index = TileIndex(tiles)
        self.assertEqual(index.intersecting(box(500,100,700,300)),[0,1])

    def test_csv_generation(self):
        tm, _ = make_transformers(choose_utm(73.08,19.12))
        x,y = tm.transform(73.08,19.12)
        manifest = dict(crs="EPSG:32643",tiles=[dict(grid_id="a", bounds=[x-6000,y-6000,x+6000,y+6000],
                          tile_path="tiles/a.tif",preview_path="",center_lon=73.08,center_lat=19.12)])
        df = pd.DataFrame([vars(camera_row())])
        with tempfile.TemporaryDirectory() as d:
            approx = generate_approx_locations(df,Path(d)/"approx.csv")
            ids = generate_candidates(approx,manifest,Path(d)/"candidates.csv")
            self.assertEqual(ids["query.png"],{"a"})
            self.assertEqual(len(pd.read_csv(Path(d)/"approx.csv")),1)


@unittest.skipUnless(importlib.util.find_spec("rasterio"), "Rasterio is not installed")
class RasterTests(unittest.TestCase):
    def test_cross_source_patch_and_masks(self):
        """A patch crossing two TIFFs must include pixels from both sources."""
        import rasterio
        from rasterio.transform import from_origin
        from tile_satellite import create_tiles
        from generate_csvs import generate_ground_truth
        with tempfile.TemporaryDirectory() as d:
            source, out = Path(d)/"source", Path(d)/"out"
            source.mkdir()
            for i,value in enumerate([11,22]):
                with rasterio.open(source/f"{i}.tif","w",driver="GTiff",count=3,
                                   width=400,height=800,dtype="uint16",crs="EPSG:32643",
                                   transform=from_origin(500000+400*i,2100000,1,1)) as dst:
                    dst.write(np.full((3,800,400),value,dtype="uint16"))
            manifest = create_tiles(source,out,target_crs="EPSG:32643")
            self.assertEqual(len(manifest["tiles"]),1)
            with rasterio.open(out/manifest["tiles"][0]["tile_path"]) as src:
                self.assertEqual(src.read(1)[400,200],11)
                self.assertEqual(src.read(1)[400,600],22)
                self.assertTrue((src.dataset_mask()>0).all())
            _,tg = make_transformers("EPSG:32643")
            lon,lat = tg.transform(500400,2099600)
            df = pd.DataFrame([vars(camera_row(lon_gtruth=lon,lat_gtruth=lat))])
            ids={"query.png":{manifest["tiles"][0]["grid_id"]}}
            summary=generate_ground_truth(df,manifest,out,ids)
            self.assertEqual(summary["images_without_positives"],0)
            gt=pd.read_csv(out/"ground_truth.csv")
            self.assertTrue(gt.is_positive.iloc[0])
            self.assertGreater(gt.valid_footprint_coverage.iloc[0],0.98)


if __name__ == "__main__":
    unittest.main()
