#수정(2026-08-03): SparseDrive 원본 이식 — nuScenes vectorized map 평가(HiP-AD Table 4 'map mAP').
#  출처: swc-17/SparseDrive projects/mmdet3d_plugin/datasets/evaluation/map/vector_eval.py (무수정 복사).
#  기존 mean_ap.py/tpfp*.py 는 Bench2Drive(MapTR 방식)용이라 별개로 남겨둔다 —
#  Table 4 수치를 만든 구현이 이 VectorEvaluate 계열이므로 비교 타당성을 위해 원본을 그대로 쓴다.
import prettytable
from typing import Dict, List, Optional
from time import time
from copy import deepcopy
from multiprocessing import get_context
from logging import Logger
from functools import partial, cached_property

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import LineString

import mmcv
from mmcv import Config
from mmdet.datasets import build_dataset, build_dataloader

from .AP import instance_match, average_precision

INTERP_NUM = 200 # number of points to interpolate during evaluation
THRESHOLDS = [0.5, 1.0, 1.5] # AP thresholds
N_WORKERS = 16 # num workers to parallel

#수정(2026-08-25): 워커 함수를 모듈 레벨로 끌어올린다 — self 를 프로세스 경계 밖으로 보내지 않기 위해서다.
#  Pool.starmap 은 청크마다 함수 객체를 픽클해 자식에게 보낸다. 함수가 bound method 이면
#  self(=VectorEvaluate) 가 통째로 따라가고, 그 안에는 dataset(6019 info)·DataLoader·
#  gts(6019 샘플 map vector) 가 들어 있다. 계산에 실제로 필요한 것은 좌표 배열뿐이다.
#  아래 두 함수는 self 를 전혀 쓰지 않으므로(원본 메서드도 self 미사용) 결과는 완전히 동일하다.
def _interp_fixed_num(vector: NDArray, num_pts: int) -> NDArray:
    """폴리라인을 num_pts 개로 등간격 보간한다. (원본 interp_fixed_num 과 동일한 계산)"""
    line = LineString(vector)
    distances = np.linspace(0, line.length, num_pts)
    sampled_points = np.array([list(line.interpolate(distance).coords)
        for distance in distances]).squeeze()

    return sampled_points


def _evaluate_single_worker(pred_vectors: List,
                            scores: List,
                            groundtruth: List,
                            thresholds: List,
                            metric: str='chamfer') -> Dict[int, NDArray]:
    """한 샘플·한 클래스의 TP/FP 매칭. (원본 _evaluate_single 과 동일한 계산)"""
    pred_lines = []
    for vector in pred_vectors:
        vector = np.array(vector)
        pred_lines.append(_interp_fixed_num(vector, INTERP_NUM))
    if pred_lines:
        pred_lines = np.stack(pred_lines)
    else:
        pred_lines = np.zeros((0, INTERP_NUM, 2))

    gt_lines = []
    for vector in groundtruth:
        gt_lines.append(_interp_fixed_num(vector, INTERP_NUM))
    if gt_lines:
        gt_lines = np.stack(gt_lines)
    else:
        gt_lines = np.zeros((0, INTERP_NUM, 2))

    scores = np.array(scores)
    tp_fp_list = instance_match(pred_lines, scores, gt_lines, thresholds, metric)
    tp_fp_score_by_thr = {}
    for i, thr in enumerate(thresholds):
        tp, fp = tp_fp_list[i]
        tp_fp_score = np.hstack([tp[:, None], fp[:, None], scores[:, None]])
        tp_fp_score_by_thr[thr] = tp_fp_score

    return tp_fp_score_by_thr


class VectorEvaluate(object):
    """Evaluator for vectorized map.

    Args:
        dataset_cfg (Config): dataset cfg for gt
        n_workers (int): num workers to parallel
    """

    def __init__(self, dataset_cfg: Config, n_workers: int=N_WORKERS) -> None:
        self.dataset = build_dataset(dataset_cfg)
        self.dataloader = build_dataloader(
            self.dataset, samples_per_gpu=1, workers_per_gpu=n_workers, shuffle=False, dist=False)
        classes = self.dataset.MAP_CLASSES
        self.cat2id = {cls: i for i, cls in enumerate(classes)}
        self.id2cat = {v: k for k, v in self.cat2id.items()}
        self.n_workers = n_workers
        self.thresholds = [0.5, 1.0, 1.5]
        
    @cached_property
    def gts(self) -> Dict[str, Dict[int, List[NDArray]]]:
        print('collecting gts...')
        gts = {}
        pbar = mmcv.ProgressBar(len(self.dataloader))
        for data in self.dataloader:
            token = deepcopy(data['img_metas'].data[0][0]['token'])
            gt = deepcopy(data['vectors'].data[0][0])
            gts[token] = gt
            pbar.update()
            del data # avoid dataloader memory crash
        
        return gts
    
    def interp_fixed_num(self, 
                         vector: NDArray, 
                         num_pts: int) -> NDArray:
        ''' Interpolate a polyline.
        
        Args:
            vector (array): line coordinates, shape (M, 2)
            num_pts (int): 
        
        Returns:
            sampled_points (array): interpolated coordinates
        '''
        line = LineString(vector)
        distances = np.linspace(0, line.length, num_pts)
        sampled_points = np.array([list(line.interpolate(distance).coords) 
            for distance in distances]).squeeze()
        
        return sampled_points
    
    def interp_fixed_dist(self, 
                          vector: NDArray,
                          sample_dist: float) -> NDArray:
        ''' Interpolate a line at fixed interval.
        
        Args:
            vector (LineString): vector
            sample_dist (float): sample interval
        
        Returns:
            points (array): interpolated points, shape (N, 2)
        '''
        line = LineString(vector)
        distances = list(np.arange(sample_dist, line.length, sample_dist))
        # make sure to sample at least two points when sample_dist > line.length
        distances = [0,] + distances + [line.length,] 
        
        sampled_points = np.array([list(line.interpolate(distance).coords)
                                for distance in distances]).squeeze()
        
        return sampled_points

    def _evaluate_single(self, 
                         pred_vectors: List, 
                         scores: List, 
                         groundtruth: List, 
                         thresholds: List, 
                         metric: str='metric') -> Dict[int, NDArray]:
        ''' Do single-frame matching for one class.
        
        Args:
            pred_vectors (List): List[vector(ndarray) (different length)], 
            scores (List): List[score(float)]
            groundtruth (List): List of vectors
            thresholds (List): List of thresholds
        
        Returns:
            tp_fp_score_by_thr (Dict): matching results at different thresholds
                e.g. {0.5: (M, 2), 1.0: (M, 2), 1.5: (M, 2)}
        '''
        pred_lines = []

        # interpolate predictions
        for vector in pred_vectors:
            vector = np.array(vector)
            vector_interp = self.interp_fixed_num(vector, INTERP_NUM)
            pred_lines.append(vector_interp)
        if pred_lines:
            pred_lines = np.stack(pred_lines)
        else:
            pred_lines = np.zeros((0, INTERP_NUM, 2))

        # interpolate groundtruth
        gt_lines = []
        for vector in groundtruth:
            vector_interp = self.interp_fixed_num(vector, INTERP_NUM)
            gt_lines.append(vector_interp)
        if gt_lines:
            gt_lines = np.stack(gt_lines)
        else:
            gt_lines = np.zeros((0, INTERP_NUM, 2))
        
        scores = np.array(scores)
        tp_fp_list = instance_match(pred_lines, scores, gt_lines, thresholds, metric) # (M, 2)
        tp_fp_score_by_thr = {}
        for i, thr in enumerate(thresholds):
            tp, fp = tp_fp_list[i]
            tp_fp_score = np.hstack([tp[:, None], fp[:, None], scores[:, None]])
            tp_fp_score_by_thr[thr] = tp_fp_score
        
        return tp_fp_score_by_thr # {0.5: (M, 2), 1.0: (M, 2), 1.5: (M, 2)}
        
    def evaluate(self, 
                 result_path: str, 
                 metric: str='chamfer', 
                 logger: Optional[Logger]=None) -> Dict[str, float]:
        ''' Do evaluation for a submission file and print evalution results to `logger` if specified.
        The submission will be aligned by tokens before evaluation. We use multi-worker to speed up.
        
        Args:
            result_path (str): path to submission file
            metric (str): distance metric. Default: 'chamfer'
            logger (Logger): logger to print evaluation result, Default: None
        
        Returns:
            new_result_dict (Dict): evaluation results. AP by categories.
        '''
        results = mmcv.load(result_path)
        results = results['results']
        
        # re-group samples and gt by label
        samples_by_cls = {label: [] for label in self.id2cat.keys()}
        num_gts = {label: 0 for label in self.id2cat.keys()}
        num_preds = {label: 0 for label in self.id2cat.keys()}

        # align by token
        for token, gt in self.gts.items():
            if token in results.keys():
                pred = results[token]
            else:
                pred = {'vectors': [], 'scores': [], 'labels': []}
            
            # for every sample
            vectors_by_cls = {label: [] for label in self.id2cat.keys()}
            scores_by_cls = {label: [] for label in self.id2cat.keys()}

            for i in range(len(pred['labels'])):
                # i-th pred line in sample
                label = pred['labels'][i]
                vector = pred['vectors'][i]
                score = pred['scores'][i]

                vectors_by_cls[label].append(vector)
                scores_by_cls[label].append(score)

            for label in self.id2cat.keys():
                new_sample = (vectors_by_cls[label], scores_by_cls[label], gt[label])
                num_gts[label] += len(gt[label])
                num_preds[label] += len(scores_by_cls[label])
                samples_by_cls[label].append(new_sample)

        result_dict = {}

        print(f'\nevaluating {len(self.id2cat)} categories...')
        start = time()
        #수정(2026-08-25): fork -> spawn. 근본 원인 제거.
        #  [증상] full val(6019)에서 이 지점의 자식 3개가 각 10초쯤 일하다 futex_wait 로
        #  영구 교착 — 7시간 무진행. 2026-08-08 에도 같은 지점에서 교착했고 그때는 원인을
        #  swap 고갈로 보아 n_workers 를 16->3 으로 줄였으나, 이번엔 swap 5/63GB·여유 184GB
        #  로 자원이 남는데도 재발했다. 즉 자원 문제가 아니었고 워커 축소는 확률만 낮췄다.
        #  [원인] fork() 는 호출 스레드만 복제한다. 이 시점의 부모는 추론을 마쳐 CUDA 컨텍스트와
        #  스레드 23개(torch intra-op/OpenMP/NFS)를 갖고 있어, 다른 스레드가 쥔 락(malloc arena 등)이
        #  잠긴 상태 그대로 자식에게 복사된다. 그 락의 소유 스레드는 자식에 존재하지 않으므로
        #  자식은 첫 할당에서 영원히 futex 를 기다린다. 멀티스레드 프로세스에서의 fork 는 안전하지 않다.
        #  [수정] spawn 컨텍스트로 깨끗한 인터프리터에서 자식을 시작한다 — 상속되는 락도, 16GB COW
        #  주소공간도, CUDA 컨텍스트도 없다. 계산 자체는 바뀌지 않는다(순서 보장도 starmap 그대로).
        if self.n_workers > 0:
            pool = get_context('spawn').Pool(self.n_workers)
        
        sum_mAP = 0
        pbar = mmcv.ProgressBar(len(self.id2cat))
        for label in self.id2cat.keys():
            samples = samples_by_cls[label] # List[(pred_lines, scores, gts)]
            result_dict[self.id2cat[label]] = {
                'num_gts': num_gts[label],
                'num_preds': num_preds[label]
            }
            sum_AP = 0

            fn = partial(_evaluate_single_worker, thresholds=self.thresholds, metric=metric)
            if self.n_workers > 0 and len(samples) > 81:
                tpfp_score_list = pool.starmap(fn, samples)
            else:
                tpfp_score_list = []
                for sample in samples:
                    tpfp_score_list.append(fn(*sample))
            
            for thr in self.thresholds:
                tp_fp_score = [i[thr] for i in tpfp_score_list]
                tp_fp_score = np.vstack(tp_fp_score) # (num_dets, 3)
                sort_inds = np.argsort(-tp_fp_score[:, -1])

                tp = tp_fp_score[sort_inds, 0] # (num_dets,)
                fp = tp_fp_score[sort_inds, 1] # (num_dets,)
                tp = np.cumsum(tp, axis=0)
                fp = np.cumsum(fp, axis=0)
                eps = np.finfo(np.float32).eps
                recalls = tp / np.maximum(num_gts[label], eps)
                precisions = tp / np.maximum((tp + fp), eps)

                AP = average_precision(recalls, precisions, 'area')
                sum_AP += AP
                result_dict[self.id2cat[label]].update({f'AP@{thr}': AP})

            pbar.update()
            
            AP = sum_AP / len(self.thresholds)
            sum_mAP += AP

            result_dict[self.id2cat[label]].update({f'AP': AP})
        
        if self.n_workers > 0:
            pool.close()
        
        mAP = sum_mAP / len(self.id2cat.keys())
        result_dict.update({'mAP': mAP})
        
        print(f"finished in {time() - start:.2f}s")

        # print results
        table = prettytable.PrettyTable(['category', 'num_preds', 'num_gts'] + 
                [f'AP@{thr}' for thr in self.thresholds] + ['AP'])
        for label in self.id2cat.keys():
            table.add_row([
                self.id2cat[label], 
                result_dict[self.id2cat[label]]['num_preds'],
                result_dict[self.id2cat[label]]['num_gts'],
                *[round(result_dict[self.id2cat[label]][f'AP@{thr}'], 4) for thr in self.thresholds],
                round(result_dict[self.id2cat[label]]['AP'], 4),
            ])
        
        from mmcv.utils import print_log
        print_log('\n'+str(table), logger=logger)
        mAP_normal = 0
        for label in self.id2cat.keys():
            for thr in self.thresholds:
                mAP_normal += result_dict[self.id2cat[label]][f'AP@{thr}']
        mAP_normal = mAP_normal / 9

        print_log(f'mAP_normal = {mAP_normal:.4f}\n', logger=logger)
        # print_log(f'mAP_hard = {mAP_easy:.4f}\n', logger=logger)

        new_result_dict = {}
        for name in self.cat2id:
            new_result_dict[name] = result_dict[name]['AP']
        new_result_dict['mAP_normal'] = mAP_normal
        return new_result_dict