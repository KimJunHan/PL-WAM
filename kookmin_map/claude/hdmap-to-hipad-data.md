# HD map → HiP-AD training data conversion (decisions)

Written: 2026-11-20. Records the conversion flow and rules set by the user. For the map production pipeline (stages 0 to 7), see `claude/hdmap-pipeline.md`.

## Conversion flow

1. Interpolate the GLIM poses at the camera timestamps to obtain the ego pose of each frame.
2. For each frame, crop the area around the ego (x ±15 m, y ±30 m, MapTR convention) and transform it to ego coordinates.
3. Map the classes.
   - lane_divider → divider
   - road_boundary → boundary
   - crosswalk → ped_crossing
   - stop_line is kept as an extension class.
4. Resample each polyline to 20 points at fixed spacing and store it in `map_annos` of the info pkl.

## Caution: the map alone is not enough to train all of HiP-AD

Also required:
- Surround camera images and calibration (`sonata/sonata_6cam_calib.yaml`, /cam0 to 5 in the bag)
- Ego future trajectory and driving commands, made from the GLIM trajectory.
- 3D boxes and track ids, which must be auto labeled separately and take the most work.

## Versioning rules

- Map data are stored with the inspection date as the version (e.g. `kookmin_hdmap_v2026-11-20.gpkg`).
- For a re-inspected area, only the frames that overlap that area are regenerated.
