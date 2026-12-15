# 신규(2026-12-15): NAVSIM v4HS2 학생 등록 — tools.c2_navsim_register(데이터셋·DN·C2-RPE) + 선택 A 로더·reghead 은닉 입력(tools.c2_final_v4h_A_register)
#   + NAVSIM 학습형 지도 사전. 기존 파일은 무수정. config: custom_imports = dict(imports=["tools.navsim.pipeline_v4hs2.register"], ...)
import tools.c2_navsim_register  # noqa: F401
import tools.c2_final_v4h_A_register  # noqa: F401
import tools.navsim.pipeline_v4hs2.lang_map_navsim  # noqa: F401
