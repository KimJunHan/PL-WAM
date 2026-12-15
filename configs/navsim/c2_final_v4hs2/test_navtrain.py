# 신규(2026-12-15): navtrain 덤프(MCMC 목표·선택 스택) 전용 — ./test.py 와 같고 교사 기하는 navtrain npz 만. make_configs.py 생성.
_base_ = ["./test.py"]
model = dict(head=dict(onedecoder_head=dict(c2r=dict(geom="results/navsim_pipeline_v4hs2/geom/teacher_geom_navtrain.npz"))))
c2_geom = "results/navsim_pipeline_v4hs2/geom/teacher_geom_navtrain.npz"
