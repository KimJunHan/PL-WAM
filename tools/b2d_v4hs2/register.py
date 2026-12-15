# 신규(2026-12-15): B2D 현재 모델 등록 — B2D 디코더·데이터셋(tools.c2_b2d_register) + reghead 은닉 입력(tools.c2_final_v4h_A_register)
#   + 새 캐시 로더·교사 카메라 저장(loading_b2d_rh) + B2D 학습형 지도 사전(lang_map_b2d). 기존 파일은 무수정.
import tools.c2_b2d_register  # noqa: F401
import tools.c2_final_v4h_A_register  # noqa: F401
import tools.b2d_v4hs2.loading_b2d_rh  # noqa: F401
import tools.b2d_v4hs2.lang_map_b2d  # noqa: F401
