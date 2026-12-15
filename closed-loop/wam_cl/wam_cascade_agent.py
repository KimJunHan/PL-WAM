# WAM 폐쇄루프 에이전트 — 제어기만 교체: LaQTeacherSparseAgent(학생 + 교사 서버)가 낸 계획(plan_speed_5hz, plan_spat_2m)을
#   B2D PID 대신 rl/pid_track 의 계층 제어(상위 MPC → 하위 PP+PID → 페달 역맵, controllers.Cascade) + 선택 잔차 PPO 로 추종.
#   계획·교사·학생 계산은 기반 run_step 그대로(B2D PID 출력은 계산만 되고 버려짐). 잔차 관측·적용 순서는 baseline.py(벤치마크)와 같다.
#   환경변수: WAM_RES_POLICY = 잔차 PPO zip(비우면 잔차 없음 = cascade 단독).
#              (관측 43 차원 = v3: 앞차·급정지·정지 깜빡임 환경에서 학습, 정지 신호 기억 입력, 감속 잔차 −5 m/s² 까지. WAM_SAFE=1 WAM_SAFE_LAUNCH=1 과 함께 쓴다)
#            WAM_SAFE=1 안전 병합: 같은 계획의 그림자 B2D PID 가 제동할 때
#              정지 계획(desired<0.4 m/s) 또는 급감속(v/desired > WAM_SAFE_RATIO, 기본 1.25) → B2D 제동(1.0)·가속 0,
#              그 외 B2D 제동(1.1<v/desired≤비율) → 가속만 0(제동은 cascade). 조향은 항상 cascade.
#            WAM_SAFE_HOLD=초 강제 제동 뒤 이 시간 동안 제동 1.0 유지(기본 0, 계획의 정지 신호 깜빡임 대응). merge 기록: 1 가속 차단, 2 강제 제동, 3 유지, 4 출발 보조
#            WAM_GUARD=1 앞차 제약(WAM_DET=1 필요): 학생 3D 검출의 앞 물체 간격으로 속도 계획을 줄인 뒤 cascade·그림자 PID 에 넣음(front_guard.py)
#              관측 49 차원 정책 = v4(앞 물체 간격 입력, residual_env_v4)
#            WAM_LITE_PRE=1 학생 전처리 경량화(student_lite.py), WAM_LITE_IO=1 시각화·매 틱 json 끔(stage_timer.py)
#            WAM_STUDENT_HZ=10/4/2 학생을 2·5·10 틱마다만 추론(뱅크 번호 유지 → 추론 틱 출력은 20 Hz 와 비트 동일, 사이 틱은 직전 계획 당김),
#            WAM_STUDENT_GRAPH=1 학생 프레임 전체 CUDA Graph(student_graph.py, 출력 비트 동일)
#            WAM_RECORD=<폴더> 학생 입력·출력 틱별 기록(recorder.py, 오프라인 경량화 비교용)
#            WAM_SAFE_LAUNCH=1 v<1 m/s 에서 그림자 B2D 가속이 더 크면 그것을 사용(강제 제동으로 선 뒤 cascade 가 출발 못 하는 문제)
#   평가기 --agent 로 이 파일을 준다(run_cl.sh 셋째 인자). 틱별 기록: $SAVE_PATH/ctrl_<경로>.npz
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/workspace/sv/rl/pid_track")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch113_compat  # noqa: E402,F401
import controllers as C  # noqa: E402
import residual_env as RE  # noqa: E402
import front_guard as FG  # noqa: E402
import front_obstacle as FO  # noqa: E402
import safe_merge as SM  # noqa: E402
from b2d_pid import B2DPID  # noqa: E402
import stage_timer  # noqa: E402
from hipad_b2d_laq_teacher_agent import LaQTeacherSparseAgent  # noqa: E402


def get_entry_point():
    return "WamCascadeAgent"


class _EnvShim:
    """residual_env.features 가 읽는 env 속성만(cur·pid·prev_steer)."""

    def __init__(self, ctrl):
        self.pid, self.cur, self.prev_steer = ctrl, None, 0.0


class WamCascadeAgent(LaQTeacherSparseAgent):

    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        self.ctrl = C.Cascade()
        self.env_shim = _EnvShim(self.ctrl)
        p = os.environ.get("WAM_RES_POLICY", "")
        self.pol = None
        if p:
            from stable_baselines3 import PPO
            self.pol = PPO.load(p, device="cpu")
        self.v3 = self.pol is not None and self.pol.observation_space.shape[0] == RE.OBS_DIM + SM.StopMemory.DIM
        self.v4 = self.pol is not None and self.pol.observation_space.shape[0] == RE.OBS_DIM + SM.StopMemory.DIM + FG.FrontTracker.DIM
        self.v3 = self.v3 or self.v4
        self.mem = SM.StopMemory()
        self.guard = os.environ.get("WAM_GUARD", "0") == "1"
        if self.guard and os.environ.get("WAM_DET", "0") != "1":
            raise RuntimeError("WAM_GUARD=1 은 WAM_DET=1 이 필요")
        if self.v4 and not self.guard:
            raise RuntimeError("v4 잔차 정책은 WAM_GUARD=1 과 함께 학습됐음")
        self.trk, self.shadow, self.n_cut, self.sh_diff = FG.FrontTracker(), B2DPID(), 0, [0, 0]
        self.yg, self.n_yield = None, 0
        self.restart, self.rs, self.n_rs, self.temp_raw = os.environ.get("WAM_RESTART", "0") == "1", FG.Restart(), [0, 0], None
        self.park = None
        if os.environ.get("WAM_PARK", "0") == "1":               # 주차 칸 출발: 회피 MPC(+ 잔차 RL) → 차로에 들어가면 WAM (rl/park_out/park_agent.py)
            sys.path.insert(0, "/workspace/sv/rl/park_out")
            from park_agent import ParkOut
            self.park = ParkOut(os.environ.get("WAM_PARK_POLICY", ""))
        self.byp = None
        if os.environ.get("WAM_BYPASS", "0") == "1":             # 내 차로를 막은 정지물 비켜 가기: 계획이 정지로 굳으면 회피 MPC(+ 잔차 RL) (rl/park_out/bypass_agent.py)
            sys.path.insert(0, "/workspace/sv/rl/park_out")
            from bypass_agent import BypassAgent
            self.byp = BypassAgent(os.environ.get("WAM_BYPASS_POLICY", ""))
        self.prev_act = np.zeros(2, np.float32)
        self.meta = None
        self.clog = []
        self._det_log = [] if os.environ.get("WAM_DET_LOG", "0") == "1" else None   # 진단 기록(det_log.py), 제어에 안 씀
        self.safe = os.environ.get("WAM_SAFE", "0") == "1"
        self.safe_ratio = float(os.environ.get("WAM_SAFE_RATIO", "1.25"))
        self.safe_hold = int(round(float(os.environ.get("WAM_SAFE_HOLD", "0")) / 0.05))   # 강제 제동 유지 틱(초 → 0.05 s 틱), 0 = 유지 없음
        self.hold_left = 0
        self.safe_launch = os.environ.get("WAM_SAFE_LAUNCH", "0") == "1"
        if os.environ.get("WAM_LITE_PRE", "0") == "1":          # 학생 전처리 경량화(JPEG 병렬 + GPU 전처리, 재학습 없음) — stage_timer 보다 먼저
            import student_lite
            student_lite.install(self)
        self.prof = stage_timer.install(self)
        if os.environ.get("WAM_STUDENT_HZ", "20") != "20" or os.environ.get("WAM_STUDENT_GRAPH", "0") == "1" or os.environ.get("WAM_TEACHER_ASYNC", "0") != "0":
            import student_graph                                 # 학생 10 Hz 추론 / CUDA Graph(재학습 없음)
            student_graph.install(self)
        if os.environ.get("WAM_RECORD"):
            import recorder
            recorder.install(self)
        if self.v3 and not (self.safe and self.safe_launch):
            raise RuntimeError("v3 잔차 정책은 WAM_SAFE=1 WAM_SAFE_LAUNCH=1 과 함께 학습됐음")
        print(f"[WamCascade] 제어기 cascade, 잔차 {p or '없음'}{' (v3)' if self.v3 else ''}, 안전 병합 {self.safe} (비율 {self.safe_ratio}, 유지 {self.safe_hold} 틱, 출발 보조 {self.safe_launch})", flush=True)

    def run_step(self, input_data, timestamp):
        self.prof["new_tick"]()
        self._stu_k = getattr(self, "_stu_k", -1) + 1             # run_step 호출 번호(student_graph.stu_skip 판단)
        tw = time.perf_counter(); gap_ms = 1000 * (tw - self._tw_prev) if getattr(self, "_tw_prev", None) else 0.0; self._tw_prev = tw
        control = super().run_step(input_data, timestamp)       # 학생 계획 + B2D PID(버림)
        base_ms = 1000 * (time.perf_counter() - tw)              # 학생 추론 (+ 0.5 s 마다 교사 호출) 벽시계 ms
        md = self.pid_metadata
        temp, spat = np.asarray(md["plan_temp"], float), np.asarray(md["plan_spat"], float)
        v = float(input_data["SPEED"][1]["speed"])
        t0 = time.perf_counter()
        if self.guard:                                            # 앞차 제약: 이후 모든 제어(cascade·그림자 PID·안전 병합)가 줄어든 계획을 쓴다
            fresh = getattr(self, "_det_k", -1) == self._stu_k and "boxes_3d" in self._last_bbox
            bb = self._last_bbox if fresh else None
            det = FO.from_boxes(spat, bb["boxes_3d"].numpy(), bb["scores_3d"].numpy(), bb["labels_3d"].numpy(), margin=0.0 if self.rs.near else 0.3) if fresh else None
            if fresh and os.environ.get("WAM_YIELD", "1") == "1":  # 교차 차량 진로 앞 정지(추론 틱마다 갱신, 사이 틱은 주행거리만큼 줄임)
                self.yg = FO.yield_from_boxes(spat, bb["boxes_3d"].numpy(), bb["scores_3d"].numpy(), bb["labels_3d"].numpy(), v)
            elif self.yg is not None:
                self.yg -= v * 0.05
            self.n_yield += self.yg is not None
            fr = self.trk.update(det, fresh, v); self.temp_raw = temp
            if self.restart:
                self.rs.update(v, fr); temp = self.rs.plan(temp, spat); self.n_rs[0] += self.rs.near; self.n_rs[1] += self.rs.creep
            near = self.rs.near
            temp, cut = FG.limit_plan(temp, fr, self.yg, *((self.rs.STOP, self.rs.V) if near else ()))
            cut = cut or near
            _, sth, sbr, sm = self.shadow(temp, spat, v)
            if self.n_cut == 0 and not cut:                       # 아직 한 번도 안 줄였으면 원본 PID 와 같아야 한다(사본 검증)
                self.sh_diff[0] += 1; self.sh_diff[1] += abs(sbr - control.brake) > 1e-3 or abs(sth - control.throttle) > 1e-3
            self.n_cut += cut
            control.throttle, control.brake = float(sth), float(sbr)
            md["desired_speed"] = sm["desired"]
        e = self.env_shim
        e.cur = dict(temp=temp, spat=spat, v=v)
        if self.meta is None:                                    # 첫 틱: 관측용 meta 를 만들고 내부 상태는 되돌린다(ResidualEnv.reset 과 같음)
            self.ctrl.res = (0.0, 0.0)
            self.meta = self.ctrl(temp, spat, v)[3]
            self.ctrl.reset()
        act = np.zeros(2, np.float32)
        if self.pol is not None:
            ob = RE.features(e, self.prev_act, self.meta)
            if self.v3:
                ob = np.r_[ob, self.mem.update(control.brake, float(md["desired_speed"]), v)].astype(np.float32)
            if self.v4:
                ob = np.r_[ob, self.trk.obs(v)].astype(np.float32)
            act = np.clip(self.pol.predict(ob, deterministic=True)[0], -1, 1).astype(np.float32)
        self.ctrl.res = SM.res_v3(act) if self.v3 else (float(act[0]) * RE.D_RES, float(act[1]) * RE.A_RES)
        st, th, br, self.meta = self.ctrl(temp, spat, v)
        e.prev_steer = st
        self.prev_act = act
        ms = 1000 * (time.perf_counter() - t0)
        self.clog.append((self.step, v, st, th, br, control.steer, control.throttle, control.brake, act[0], act[1], ms))
        merge = 0
        if self.safe and control.brake > 0:                      # 그림자 B2D PID 가 제동 중
            ds = float(md.get("desired_speed", 1e9))
            if ds < 0.4 or v / max(ds, 1e-3) > self.safe_ratio:
                th, br, merge = 0.0, max(float(br), float(control.brake)), 2
                self.hold_left = self.safe_hold
            else:
                th, merge = 0.0, 1
        elif self.safe and self.hold_left > 0 and v > 0.5:       # 계획의 정지 신호가 한두 틱만 켜졌다 꺼져도 강제 제동을 유지
            th, br, merge = 0.0, 1.0, 3
        elif self.safe_launch and v < 1.0 and control.throttle > float(th):   # 정지·저속 출발: cascade 가 출발 못 하면 B2D 가속 사용
            th, br, merge = float(control.throttle), 0.0, 4
        if merge != 2 and self.hold_left > 0: self.hold_left -= 1
        self.clog[-1] = self.clog[-1] + (merge, base_ms, gap_ms) + self.prof["row"]()
        control.steer, control.throttle, control.brake = float(np.clip(st, -1, 1)), float(np.clip(th, 0, 1)), float(np.clip(br, 0, 1))
        if self.park is not None and self.park.state in ("init", "on"):
            pos, comp = self.gps_to_location(input_data["GPS"][1][:2]), float(input_data["IMU"][1][-1])
            if self.park.state == "init":
                g = self._global_plan[0][0]; self.park.start(pos, comp, self.gps_to_location(np.array([g["lat"], g["lon"]])), v)
            fr_ = getattr(self, "_det_k", -1) == self._stu_k and "boxes_3d" in self._last_bbox; bb_ = self._last_bbox
            out = self.park.step(pos, comp, v, (bb_["boxes_3d"].numpy(), bb_["scores_3d"].numpy(), bb_["labels_3d"].numpy()) if fr_ else None)
            if out is not None:
                control.steer, control.throttle, control.brake = (float(np.clip(q, lo, 1)) for q, lo in zip(out, (-1, 0, 0))); merge = 5
                self.clog[-1] = self.clog[-1][:11] + (merge,) + self.clog[-1][12:]
                self.ctrl.reset()
                if self.guard: self.rs.__init__()
        control.reverse = False
        if self.byp is not None and (self.park is None or self.park.state not in ("init", "on")):
            pos, comp = self.gps_to_location(input_data["GPS"][1][:2]), float(input_data["IMU"][1][-1])
            fr_ = getattr(self, "_det_k", -1) == self._stu_k and "boxes_3d" in self._last_bbox; bb_ = self._last_bbox
            out = self.byp.step(pos, comp, v, (bb_["boxes_3d"].numpy(), bb_["scores_3d"].numpy(), bb_["labels_3d"].numpy()) if fr_ else None, spat)
            if out is not None:
                control.steer, control.throttle, control.brake = (float(np.clip(q, lo, 1)) for q, lo in zip(out[:3], (-1, 0, 0))); control.reverse = bool(out[3]); merge = 6
                self.clog[-1] = self.clog[-1][:11] + (merge,) + self.clog[-1][12:]
                self.ctrl.reset()
                if self.guard: self.rs.__init__()
        md.update(ctrl="cascade" + ("+res" if self.pol is not None else "") + ("+safe" if self.safe else ""), merge=merge, steer=control.steer, throttle=control.throttle,
                  brake=control.brake, res=[float(act[0]), float(act[1])], ctrl_ms=ms)
        if self._det_log is not None and getattr(self, "_det_k", -1) == self._stu_k and "boxes_3d" in self._last_bbox:
            import det_log
            det_log.log(self, spat, temp, v, merge, float(md.get("brake_traj", 0)))
        self.prev_control = control
        return control

    def destroy(self):
        if getattr(self, "_det_log", None):
            import det_log
            det_log.save(self)
            self._det_log = None
        if self.byp is not None and self.byp.log:
            np.savez_compressed(os.path.join(os.environ.get("SAVE_PATH", "."), f"byp_{os.path.basename(str(self.save_path))}.npz"), log=np.array(self.byp.log, np.float32))
        if self.park is not None and self.park.log:
            np.savez_compressed(os.path.join(os.environ.get("SAVE_PATH", "."), f"park_{os.path.basename(str(self.save_path))}.npz"), log=np.array(self.park.log, np.float32))
        if self.guard:
            print(f"[front-guard] 계획을 줄인 틱 {self.n_cut}, 교차 양보 틱 {self.n_yield}, 재출발 틱(근접/전진) {self.n_rs}, 그림자 PID 사본 불일치 {self.sh_diff[1]}/{self.sh_diff[0]}", flush=True)
        try:
            if self.clog:
                out = os.path.join(os.environ.get("SAVE_PATH", "."), f"ctrl_{os.path.basename(str(self.save_path))}_{int(time.time())}.npz")
                np.savez_compressed(out, log=np.array(self.clog, np.float32),
                                    cols=np.array("step v steer th br b2d_steer b2d_th b2d_br res_d res_a ms merge base_ms gap_ms".split() + ["t_" + k for k in stage_timer.STAGES]))
                print(f"[WamCascade] 틱 {len(self.clog)}, 제어 계산 평균 {np.mean([r[10] for r in self.clog]):.1f} ms → {out}", flush=True)
        finally:
            self.prof["flush"]()
            super().destroy()
