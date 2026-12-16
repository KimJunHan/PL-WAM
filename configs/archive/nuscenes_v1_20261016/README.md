# Archive of the nuScenes v1 configs (2026-10-16)

User instruction (2026-10-16): "The v1 training configs may be removed (they do not perform well)." The v2 training configs are the reference.
The files in this folder are kept only as **a record of the already reported v1 results (results/hipad_nusc_laq_stage{1,2}*, evaluation/hipad_nusc_laq_stage{1,2}*)**. They are not used for new training.

- The body of the v1 training configs is `configs/nuscenes/stage{1,2}/_base_common.py` (formerly `train.py`, same content — only 2 comment lines were added at the top). The v2 training configs inherit this file through `_base_`.
- In the files here, only the path in `_base_` was changed so that it points to the file above. After the change, the result of `Config.fromfile` was confirmed to be the same as before the move.
- Moved files: stage1/test.py, stage1/train_2gpu.py, stage2/test.py, stage2/nodiff_train.py, stage2/nodiff_test.py
