# Additional Kookmin University map: data collection plan (2026-11-20)

The current HD map (based on LiDAR and RGB) covers only the sections actually driven in the 2026-11-17 night-time bag.
This document lists the sections still missing within the work boundary (`sonata/map/kookmin/국민대_작업경계.shp`, file name meaning "Kookmin University work boundary") and how to collect them.

## Missing sections
| Section | Length | Current state |
|---|---|---|
| r4 east loop road (behind Bugak Hall → east of the gymnasium → r8b) | about 529 m | Lanelet2 only (based on the orthophoto, flat, no curbs) |
| r9 south (in front of the Arts Hall and Mirae Hall) | about 177 m | Same |
| North end of r1 → access road to Sungkok Library | about 30–50 m | No map |
| Connection to Jeongneung-ro near the East Gate (public road east of the gymnasium) | about 100–150 m | No map, inside the work boundary |
| Opposite direction of roads already driven | — | Where only one direction was recorded, occlusion by curbs and parked vehicles remains |

## Recording conditions
- Daytime (solar elevation of 5° or more): required for HiP-AD frame GT and for road marking extraction. Night-time bags are currently excluded from GT.
- No rain: water drops on the cameras and reflections from the wet road degrade RGB segmentation and intensity road markings.
- Topics: same as before (`/velodyne_points`, `/cam0..5/image_raw/compressed`, `/ARN_*` RTK-INS, `/can/*`).
- Start and end with 30 m or more of straight driving in an open surface area with an RTK fixed solution (near the r3 plaza): needed to initialise the GLIM GNSS prior.
- At least 2 round trips on each section, both lane directions. Low speed (15–20 km/h).
- If the underground car park is recorded again: include enough of the surface sections before and after entry, drive all aisles in both directions, and avoid repeated stopping and starting.

## Processing
Every new bag is placed in the same EPSG:5186 frame through GLIM → georef (RTK). To combine several bags,
a step that merges the label LAS files (recomputing the label majority vote) must be added (run_full.sh currently assumes 1 bag).
