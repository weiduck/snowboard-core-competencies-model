"""把整支片擬合好的 GNM Body 動作，轉成網頁（three.js）能播的資料。

用法：python 程式/匯出網頁資料.py [fit.npz] [summary.json] [輸出資料夾] [這支片的設定.json]
這個專案裡什麼都不給＝讀 模型/fit_00000.npz、模型/summary.json、模型/clip.json，寫到 docs/（公開的網頁）。
需要 Google GNM 的原始碼（放 第三方/GNM，或用環境變數 GNM_SRC 指過去）和模型檔 ~/.cache/gnm/models/v4_0/gnm_body.npz。
（這支程式原本是給「影片 → 3D 人體」用的，所以還留著處理影片片段的選項；標準模型只用到 fl_dir、v_fixed、edge。）
第四個參數（別的片才要）：{"title","note","segWord","srcT0"（這段在原片的第幾秒開始）,"srcLabel","warnBefore","n_total"}，
會寫進 data_meta.js 的 clip，網頁照它改標題、說明和時間；n_total 沒寫就用 summary 的 raw_end。
另可給 "skip_before"（起點早於這一格的段不放）、"v_range":[下限,上限]（推算速度可信的範圍，m/s）和 "v_assume"（一段都推不出來時用的假設速度）。不給就和原本一樣（CASI Level 1 那支，4,333 格）。
"fl_groups":[[起格,終格],…]（同一個機位連續拍的範圍）有給才推算 Fall Line（滾落線），做法寫在下面「Fall Line」那一段。
合成的標準動作（程式/合成標準動作.py 做的）另外給 "fl_dir":[x,y,z]（Fall Line 方向直接給、雪面當平的）和 "v_fixed"（速度直接給），這兩個都不推算。
"edge":true 有給才標換刃的時機、算腿伸直程度、分 Up／Down-unweighting，做法寫在下面「換刃」那一段。

網頁座標＝「定距跟拍」座標：原點＝板子中心、X＝行進方向的右手邊、Y＝上、Z＝行進方向的反向（鏡頭在 +Z 往 −Z 看）。
和出片用同一套算法（followcam.board_frames、follow_cameras；dist 5、cam_h 1.5、look_h 0.85、sigma 0.5 秒、level board）。

每格存：
  根關節在跟拍座標的旋轉（四元數 4 個數）和位置、板子的旋轉（4 個數）、
  其餘有動的關節的「世界對齊的本地旋轉」（四元數只存 x,y,z；w≥0 由網頁算回來）。
網頁自己做前向運動學、扭轉輔助關節（照官方 deformation rig）、線性混合蒙皮（每點取最大的 4 個權重）。
體型：32 段各自的體型用「平均＋K 個主成分」表示。
輸出最後會印出各種近似的誤差（對官方前向）。
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [os.environ.get('GNM_SRC', str(ROOT / '第三方/GNM')), str(ROOT / '程式')]
import followcam  # noqa: E402
import gnmfit  # noqa: E402

FIT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / '模型/fit_00000.npz'
SUMMARY = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / '模型/summary.json'
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / 'docs'
MODEL = Path.home() / '.cache/gnm/models/v4_0/gnm_body.npz'
CFG = dict(dist=5.0, cam_h=1.5, look_h=0.85, sigma_sec=0.5, view='back', lead=None, level='board')
K_SHAPE = 6            # 體型主成分個數
QS = 8191              # 四元數的量化倍率
N_TOTAL = 4333         # 整支片的格數（有第四個參數就照它或 summary 的 raw_end）
CLIP = json.load(open(sys.argv[4] if len(sys.argv) > 4 else ROOT / '模型/clip.json', encoding='utf-8'))

OUT.mkdir(parents=True, exist_ok=True)
fitter = gnmfit.GnmFitter('cpu', str(MODEL))
g = fitter.g_np
names = list(fitter.names)
M = np.load(MODEL, allow_pickle=False)
z = np.load(FIT, allow_pickle=False)
summ = json.load(open(SUMMARY))
fps_s = str(z['fps'])
num, den = (fps_s.split('/') + ['1'])[:2]
FPS = float(num) / float(den)
nseg = len(summ['segments'])
V_RANGE, V_ASSUME = (2.5, 12.0), 5.93   # 推算速度可信的範圍（m/s）；一段都推不出來時的假設值
if CLIP is not None:
    N_TOTAL = int(CLIP.pop('n_total', None) or summ['raw_end'])
    V_RANGE = tuple(CLIP.pop('v_range', V_RANGE))
    V_ASSUME = float(CLIP.pop('v_assume', V_ASSUME))
FL_GROUPS = CLIP.pop('fl_groups', None) if CLIP is not None else None
FL_DIR = CLIP.pop('fl_dir', None) if CLIP is not None else None      # 合成的標準動作用：Fall Line 的方向直接給（世界座標 [x,y,z]），不推算
V_FIXED = CLIP.pop('v_fixed', None) if CLIP is not None else None    # 合成的標準動作用：速度直接給（m/s），不推算
EDGE_ON = bool(CLIP.pop('edge', False)) if CLIP is not None else False
SEG_IDS = list(range(nseg))             # 要放進網頁的段（fit 檔裡的編號）
if CLIP is not None and 'skip_before' in CLIP:   # 起點在這一格之前的段不放（例如開頭追到路人的那幾段）
    _sb = int(CLIP.pop('skip_before'))
    SEG_IDS = [i for i in SEG_IDS if summ['segments'][i]['first'] >= _sb]
    print('不放的段（起點早於第', _sb, '格）：', [i for i in range(nseg) if i not in SEG_IDS])
    nseg = len(SEG_IDS)

# ---------------------------------------------------------------- 軟組織體型
# 影片擬合只定骨架長度（skel_*），軟組織（body_000…，單位＝1 個標準差）原本全是 0＝官方平均體型，
# 用美國海軍圍度公式（男性）量起來約 22.7%，看起來太胖。
# 下面這組讓站姿量到的圍度變成：腰（肚臍）83.0、頸 35.6、胸 100.0、臀 97.0 公分、身高 170.5 公分
# → 公式估體脂 18.0%。解法：程式/bodyshape.py 量圍度，前 12 個參數取「離平均最近」的一組
# （目標：體脂 18%、臀圍 97、胸圍−腰圍 17）。模型沒有性別和體脂標籤，「男性」是照圍度和看圖定的。
BODY_COEF = [-0.58, -0.31, 0.23, -0.31, -0.75, -0.45, -0.40, -0.88, 0.06, -0.09, -0.50, -0.02]
BODY_LABEL = '男性、體脂約 18%（用腰圍、頸圍、身高的公式估計）'
_body_idx = [k for k, n in enumerate(str(x) for x in M['identity_names']) if n.startswith('body_')]


def shape_ident(i):
    """第 i 段的體型參數＝影片擬合的骨架長度＋全片固定的軟組織參數。"""
    ident = z[f'seg{i}_identity'].astype(np.float32).copy()
    ident[_body_idx[:len(BODY_COEF)]] += np.asarray(BODY_COEF, np.float32)
    return ident
parents = np.asarray(M['joint_parent_indices']).astype(int)
B = np.asarray(M['bone_aligned_template_joint_orientations'], np.float64)
ctrl_idx = np.asarray(M['deformation_rig/control_joint_indices']).astype(int)
drv_idx = np.asarray(M['deformation_rig/twist_driver_indices']).astype(int)
frac = np.asarray(M['deformation_rig/twist_fractions'], np.float64)
W = np.asarray(M['deformation_rig/skinning_weights'], np.float64)          # (88,V)
TV = np.asarray(M['template_vertex_positions'], np.float64)
VB = np.asarray(M['vertex_identity_basis'], np.float64)
tris = np.asarray(M['triangles']).astype(np.int64)
nV = TV.shape[0]
nD = len(ctrl_idx)
tw_scale = np.where(drv_idx >= 0, frac - (drv_idx == ctrl_idx), 0.0)


def aa_to_quat(r):
    """軸角 (...,3) → 四元數 (...,4)（x,y,z,w；w≥0 只要角度 < 180°）。和官方 twist_angles 用的是同一組。"""
    ang = np.linalg.norm(r, axis=-1, keepdims=True)
    half = 0.5 * ang
    k = np.where(ang > 1e-8, np.sin(half) / np.maximum(ang, 1e-8), 0.5)
    return np.concatenate([r * k, np.cos(half)], -1)


def mat_to_quat(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(R.shape[:-2] + (4,))


def quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], -1)


def continuous(q):
    """沿時間讓四元數不跳號（q 和 −q 是同一個旋轉）。"""
    q = q.copy()
    for t in range(1, len(q)):
        if (q[t] * q[t - 1]).sum() < 0:
            q[t] = -q[t]
    return q


# ---------------------------------------------------------------- 雪面軌跡用的推算
G = 9.81
COM_PARTS = [  # (佔體重比例, 取哪些關節的平均)；比例是常見的人體分段質量近似值
    (0.08, ['head']), (0.50, ['hips', 'spine_1', 'spine_2', 'spine_3', 'neck']),
    (0.027, ['left_arm', 'left_elbow']), (0.027, ['right_arm', 'right_elbow']),
    (0.023, ['left_elbow', 'left_hand']), (0.023, ['right_elbow', 'right_hand']),
    (0.10, ['left_leg', 'left_knee']), (0.10, ['right_leg', 'right_knee']),
    (0.06, ['left_knee', 'left_foot']), (0.06, ['right_knee', 'right_foot'])]
assert abs(sum(w for w, _ in COM_PARTS) - 1) < 1e-9


def body_com(P):
    """關節 (T,J,3) → 粗估的身體重心 (T,3)。"""
    return sum(w * P[:, [names.index(n) for n in js]].mean(1) for w, js in COM_PARTS)


def heading_and_speed(Rf, com_f):
    """跟拍座標每格的轉向角 psi（繞「上」累積；網頁的 Y 軸轉角，正＝往左轉），以及推算速度。

    速度的推法：穩定轉彎時 tan(內傾角) = 速度 × 轉向角速度 / g。整段對「內傾 tan」和「角速度」做直線回歸，
    斜率 × g 就是速度；回傳 (psi, 速度, 相關係數)。段太短回傳 (psi, None, None)。
    這只是物理上的粗估：內傾角吃「原鏡頭的上＝真的上」的假設，坡度也沒算進去。"""
    Mrel = np.einsum('tij,tkj->tik', Rf[:-1], Rf[1:])
    psi = np.concatenate([[0.0], np.cumsum(np.arctan2(Mrel[:, 0, 2], Mrel[:, 2, 2]))])
    T = len(psi)
    if T < 60:
        return psi, None, None
    sig = 0.25 * FPS
    om = np.gradient(followcam.gauss_t(psi[:, None], sig, trend=True)[:, 0].astype(np.float64)) * FPS
    tp = followcam.gauss_t((com_f[:, 0] / np.maximum(com_f[:, 1], 0.2))[:, None], sig)[:, 0].astype(np.float64)
    (b, _a), *_ = np.linalg.lstsq(np.stack([om, np.ones(T)], 1), tp, rcond=None)
    return psi, float(-G * b), float(np.corrcoef(om, tp)[0, 1])


# ---------------------------------------------------------------- 逐段
segs, shapes = [], []
_dump = {}                              # 檢查用：環境變數 GNM_DUMP=檔名 時，把每段的跟拍座標和轉向存下來
rootq, rootp, boardq, locq = [], [], [], []
max_angle = 0.0
for i in SEG_IDS:
    ident = shape_ident(i)
    rot = z[f'seg{i}_rotations'].astype(np.float32)
    tr = z[f'seg{i}_translation'].astype(np.float32)
    fr = z[f'seg{i}_frame'].astype(int)
    assert (np.diff(fr) == 1).all()
    T = len(fr)
    Rw, P, L = fitter.pose_world(ident, rot, tr)
    center, long_ax, across, normal = followcam.board_frames(P, L, names, fitter.lm_names)
    head_fwd = Rw[:, names.index('head')] @ np.array([0, 0, 1.0], np.float32)
    C, Rcam, up, info = followcam.follow_cameras(center, long_ax, head_fwd, FPS, **CFG)
    h = followcam._unit((center + CFG['cam_h'] * up - C) / CFG['dist'])
    side = followcam._unit(np.cross(h, up))
    Rf = np.stack([side, up, -h], 1).astype(np.float64)                    # (T,3,3)，列＝跟拍座標的三個軸
    assert np.allclose(np.linalg.det(Rf), 1, atol=1e-4)
    rot_w = np.asarray(g.bone_aligned_to_world_aligned_rotations(rot), np.float64)
    ang = np.linalg.norm(rot_w[:, 1:], axis=-1)
    max_angle = max(max_angle, float(np.degrees(ang.max())))
    ql = aa_to_quat(rot_w)                                                 # (T,64,4)
    qf = mat_to_quat(Rf)
    rq = continuous(quat_mul(qf, ql[:, 0]))                                # 根關節：跟拍座標裡的旋轉
    Jb = np.asarray(M['template_joint_positions'], np.float64) + np.tensordot(ident.astype(np.float64), np.asarray(M['joint_identity_basis'], np.float64), 1)
    rp = np.einsum('tij,tj->ti', Rf, Jb[0] + tr.astype(np.float64) - center)
    assert np.allclose(rp, np.einsum('tij,tj->ti', Rf, P[:, 0] - center), atol=1e-4)
    Bm = np.stack([long_ax, across, normal], -1).astype(np.float64)        # 欄＝板子的 長軸、橫軸、法線
    det = np.linalg.det(Bm)
    Bm[:, :, 1] *= np.sign(det)[:, None]                                   # 左手系就把橫軸反過來（板子左右對稱，形狀不變）
    bq = continuous(mat_to_quat(Rf @ Bm))
    rootq.append(rq); rootp.append(rp); boardq.append(bq); locq.append(ql)
    shapes.append(TV + np.tensordot(ident.astype(np.float64), VB, 1))
    sd = summ['segments'][i]
    assert sd['first'] == fr[0] and sd['frames'] == T, (i, sd['first'], fr[0])
    assert sd['lead_foot'] == info['lead_foot'], (i, sd['lead_foot'], info['lead_foot'])
    psi, v_est, v_r = heading_and_speed(Rf, np.einsum('tij,tj->ti', Rf, (body_com(P) - center).astype(np.float64)))
    v_ok = v_est is not None and v_r <= -0.4 and V_RANGE[0] <= v_est <= V_RANGE[1]
    _dump.update({f'seg{i}_Rf': Rf, f'seg{i}_psi': psi, f'seg{i}_center': center, f'seg{i}_long': long_ax, f'seg{i}_normal': normal,
                  f'seg{i}_fr': fr, f'seg{i}_com': body_com(P), f'seg{i}_s': np.float32(1.0 if info['lead_foot'] == '左腳' else -1.0),
                  f'seg{i}_across': across, f'seg{i}_P': P.astype(np.float32)})
    segs.append(dict(f0=int(fr[0]), n=T, lead=info['lead_foot'], how=info['lead_how'],
                     yaw=[int(round(float(a) * 1e4)) for a in psi], v=round(v_est, 2) if v_ok else None,
                     vRaw=None if v_est is None else round(v_est, 2), vR=None if v_r is None else round(v_r, 2),
                     e2d=round(float(sd['err_2d_pct_of_height']), 2), e3d=round(float(sd['err_body_mm']), 1),
                     depth=[round(float(v), 1) for v in sd['depth_m']],
                     jb=[round(float(v), 5) for v in Jb.reshape(-1)]))
    print(f'段 {i:2d} 格 {fr[0]:4d}–{fr[-1]:4d} 前腳 {info["lead_foot"]} 2D誤差 {sd["err_2d_pct_of_height"]:.2f}% 3D {sd["err_body_mm"]:.0f}mm'
          f' 轉向 {np.degrees(psi.min()):7.1f}~{np.degrees(psi.max()):6.1f}° 推算速度 {"—" if v_est is None else f"{v_est:5.2f} m/s (r={v_r:+.2f})"}{" ✓" if v_ok else ""}')

import os  # noqa: E402
if os.environ.get('GNM_DUMP'):
    np.savez_compressed(os.environ['GNM_DUMP'], ids=np.array(SEG_IDS), **_dump)

# ---------------------------------------------------------------- Fall Line（滾落線）：設定檔有給 fl_groups 才算
# 想法：板子的長軸一定躺在雪面上，所以同一個機位裡每一格的板子長軸都應該垂直於雪面法線。
#   雪面法線 n(t) = cosα·上 + sinα·(sin az, 0, −cos az)，az(t) = a + b·(格 − 中點)
#   α＝坡度；az＝Fall Line 在原片鏡頭座標裡的方位（0＝朝鏡頭、90＝畫面右邊）；b＝原片攝影機跟著滑手左右轉的速度（度/格）。
#   格點搜尋讓 Σ(長軸·n)² 最小的 (a, b)，α 用 2×2 最小特徵向量直接解；再用「一秒一塊」的拔靴法估 az 的標準差。
#   只用板子的長軸，不管哪隻腳在前、有沒有倒滑，都不影響。
# 假設（都驗證不了）：原片鏡頭的「上」＝真正的上（鏡頭沒有俯仰；俯 δ 度會多出一個朝鏡頭、δ 度的假坡度）、
#   同一機位裡雪面是一個平面、鏡頭等速左右轉。
# 每格存 fl＝Fall Line 相對行進方向的角度（0.1 度；正＝偏向行進方向的右手邊），網頁照它在人的腳下畫箭頭。
def _fl_fit(Lg, fg, f_mid, a_grid, b_grid):
    p = Lg @ followcam.UP.astype(np.float64)
    A, B = np.meshgrid(np.radians(a_grid), np.radians(b_grid), indexing='ij')
    az = A[..., None] + B[..., None] * (fg - f_mid)[None, None, :]
    q = Lg[:, 0] * np.sin(az) - Lg[:, 2] * np.cos(az)
    spp, spq, sqq = float((p * p).sum()), (q * p).sum(-1), (q * q).sum(-1)
    lam = 0.5 * (spp + sqq) - np.sqrt(0.25 * (spp - sqq) ** 2 + spq ** 2)   # 最小特徵值＝殘差平方和
    al = np.arctan2(lam - spp, spq)                                          # 特徵向量 (cosα, sinα) ∝ (spq, lam − spp)
    al = np.where(np.abs(al) > np.pi / 2, al - np.sign(al) * np.pi, al)      # 取 cosα > 0 的那一個
    lam_ok = np.where(al >= 0, lam, np.inf)                                  # sinα < 0 等於 az 轉半圈，另一格會算到
    ia, ib = np.unravel_index(np.argmin(lam_ok), lam_ok.shape)
    return float(a_grid[ia]), float(b_grid[ib]), float(al[ia, ib]), float(lam[ia, ib] / len(fg))


fl_meta = None
if FL_GROUPS:
    fl_meta = dict(groups=[])
    for g0, g1 in FL_GROUPS:
        ids = [i for i in SEG_IDS if g0 <= int(_dump[f'seg{i}_fr'][0]) <= g1]
        if not ids:
            continue
        Lg = np.concatenate([_dump[f'seg{i}_long'].astype(np.float64) for i in ids])
        fg = np.concatenate([_dump[f'seg{i}_fr'].astype(np.float64) for i in ids])
        f_mid = float(fg.mean())
        a, b, al, ms = _fl_fit(Lg, fg, f_mid, np.arange(-180, 180, 2.0), np.arange(-0.4, 0.401, 0.02))
        a, b, al, ms = _fl_fit(Lg, fg, f_mid, a + np.arange(-3, 3.01, 0.5), b + np.arange(-0.03, 0.0301, 0.005))
        rng = np.random.default_rng(20261225)
        blocks = [np.arange(k, min(len(fg), k + int(round(FPS)))) for k in range(0, len(fg), int(round(FPS)))]
        boot = []
        for _ in range(120):
            idx = np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))])
            boot.append(_fl_fit(Lg[idx], fg[idx], f_mid, np.arange(-180, 180, 4.0), np.arange(-0.4, 0.401, 0.04))[:3])
        boot = np.array(boot)

        def _sd(ff):
            x = np.radians(boot[:, 0] + boot[:, 1] * (ff - f_mid))
            return float(np.degrees(np.sqrt(-2 * np.log(max(1e-9, np.hypot(np.sin(x).mean(), np.cos(x).mean()))))))
        f_lo, f_hi = float(fg.min()), float(fg.max())
        grp = dict(f0=int(f_lo), f1=int(f_hi), az=[round(a + b * (f_lo - f_mid), 1), round(a + b * (f_hi - f_mid), 1)], pan=round(b, 3),
                   slope=round(float(np.degrees(al)), 1), rms=round(float(np.degrees(np.sqrt(ms))), 1),
                   sd=[round(_sd(f_lo), 1), round(_sd(f_mid), 1), round(_sd(f_hi), 1)], fMid=round(f_mid, 1))
        fl_meta['groups'].append(grp)
        print(f'Fall Line 機位 {g0}–{g1}（段 {ids}）：鏡頭座標方位 {grp["az"][0]}°→{grp["az"][1]}°（0＝朝鏡頭、90＝畫面右），鏡頭轉速 {b:+.3f}°/格'
              f'（拔靴 ±{boot[:, 1].std():.3f}），坡度 {grp["slope"]}°（拔靴 ±{boot[:, 2].std() * 57.2958:.1f}），殘差 {grp["rms"]}°，方位標準差 起/中/終 {grp["sd"]}°')
        for i in ids:
            fr_i = _dump[f'seg{i}_fr'].astype(np.float64)
            Rf_i = _dump[f'seg{i}_Rf']
            az_t = np.radians(a + b * (fr_i - f_mid))
            d = np.cos(al) * np.stack([np.sin(az_t), np.zeros_like(az_t), -np.cos(az_t)], 1) - np.sin(al) * followcam.UP.astype(np.float64)
            phi = np.arctan2(np.einsum('ti,ti->t', Rf_i[:, 0], d), np.einsum('ti,ti->t', -Rf_i[:, 2], d))
            _dump[f'seg{i}_snow_n'] = np.cos(al) * followcam.UP.astype(np.float64)[None] + np.sin(al) * np.stack([np.sin(az_t), np.zeros_like(az_t), -np.cos(az_t)], 1)
            seg = segs[SEG_IDS.index(i)]
            seg['fl'] = [int(round(float(v) * 10)) for v in np.degrees(phi)]
            th = _dump[f'seg{i}_psi'] - phi
            fold = np.degrees(np.abs(np.arctan2(np.sin(phi), np.cos(phi))))
            fold = np.minimum(fold, 180 - fold)
            print(f'   段 {i:2d}：Fall Line 在雪地座標 {np.degrees(th[0]):7.1f}°→{np.degrees(th[-1]):7.1f}°，板子與 Fall Line 夾角 {fold.min():4.1f}–{fold.max():4.1f}°')

if FL_DIR is not None:                  # Fall Line 是設定的（合成的標準動作）：雪面當平的，方向每一格都一樣
    assert not FL_GROUPS
    _d = np.asarray(FL_DIR, np.float64)
    _d = _d / np.linalg.norm(_d)
    fl_meta = dict(groups=[], given=True)
    for i in SEG_IDS:
        Rf_i = _dump[f'seg{i}_Rf']
        phi = np.arctan2(Rf_i[:, 0] @ _d, -Rf_i[:, 2] @ _d)
        seg = segs[SEG_IDS.index(i)]
        seg['fl'] = [int(round(float(v) * 10)) for v in np.degrees(phi)]
        fr_i = _dump[f'seg{i}_fr']
        fl_meta['groups'].append(dict(f0=int(fr_i[0]), f1=int(fr_i[-1]), az=[0.0, 0.0], pan=0.0, slope=0.0, rms=0.0, sd=[0.0, 0.0, 0.0], fMid=round(float(fr_i.mean()), 1)))
        print(f'Fall Line 段 {i}：設定方向 {FL_DIR}；行進方向相對 Fall Line {np.degrees(-phi).min():.1f}~{np.degrees(-phi).max():.1f}°')

# ---------------------------------------------------------------- 換刃的時機＋腿伸直程度（設定檔有 "edge": true 才算）
# 立刃角＝板子繞長軸對雪面的傾斜（正＝前刃：腳尖那一邊比較低）。雪面法線用上面 Fall Line 推出來的；沒算 Fall Line 就當雪面是平的。
# 換刃＝立刃角過零；要越過 ±EDGE_TH 度才算真的換到另一刃（遲滯），時間取越過之前最後一次過零。
# 交叉比對兩個別的過零：身體內傾（重心相對板子中心往腳尖側倒＝正）、把雪面當成平的再算一次的立刃角；和它們最大的差距存成 pm（格）。
# 腿伸直程度＝兩腿「髖關節到腳踝的距離 ÷（大腿長＋小腿長）」的平均，1＝完全打直；只看人體自己，不吃雪面和鏡頭的假設。
# Up／Down：換刃那一格的腿伸直程度，比前後各 EDGE_WIN 秒的平均高 EDGE_D 以上＝Up 型（站高換刃）、低 EDGE_D 以上＝Down 型（收腿換刃）、
#   其餘＝分不出來。這只看「腿的伸縮樣式」；板子上的壓力量不到。換過去之後沒維持 EDGE_HOLD 秒的不算（片段尾巴的亂跳）。
EDGE_TH, EDGE_SM, EDGE_WIN, EDGE_D, EDGE_HOLD = 8.0, 0.12, 1.0, 0.03, 0.32


def _zeros(x):
    k = np.where(x[:-1] * x[1:] < 0)[0]
    return k + x[k] / (x[k] - x[k + 1])


def _edge_events(R, th):
    ev, state, last = [], 0, None
    for k in range(len(R)):
        if k and R[k - 1] * R[k] < 0:
            last = k - 1 + R[k - 1] / (R[k - 1] - R[k])
        sgn = 1 if R[k] > th else -1 if R[k] < -th else 0
        if sgn and sgn != state:
            if state and last is not None:
                ev.append((float(last), sgn))
            state = sgn
    hold = int(round(EDGE_HOLD * FPS))      # 換過去之後要維持這麼久才算（片段尾巴追蹤快斷掉時的亂跳不算）
    keep, cur = [], None
    for kz, to in ev:
        k1 = int(np.ceil(kz))
        if k1 + hold <= len(R) and (np.sign(R[k1:k1 + hold]) == to).all() and to != cur:
            keep.append((kz, to))
            cur = to
    return keep


edge_meta = None
if EDGE_ON:
    from scipy.ndimage import gaussian_filter1d
    cnt = dict(up=0, down=0, flat=0)
    pm_all = []
    sig = EDGE_SM * FPS
    for i in SEG_IDS:
        Lg, Ac, Nb = (_dump[f'seg{i}_{n}'].astype(np.float64) for n in ('long', 'across', 'normal'))
        Pj, cen, com = (_dump[f'seg{i}_{n}'].astype(np.float64) for n in ('P', 'center', 'com'))
        T = len(Lg)
        upv = np.tile(followcam.UP.astype(np.float64), (T, 1))
        sn = _dump.get(f'seg{i}_snow_n', upv)

        def _roll(nn):
            return gaussian_filter1d(-np.degrees(np.arctan2((Ac * nn).sum(1), (Nb * nn).sum(1))), sig, mode='nearest')
        R, R_flat = _roll(sn), _roll(upv)
        u = followcam._unit(np.cross(sn, Lg))
        u = u * np.sign((u * Ac).sum(1, keepdims=True))
        r = com - cen
        lean = gaussian_filter1d(np.degrees(np.arctan2((r * u).sum(1), (r * sn).sum(1))), sig, mode='nearest')
        ext = 0
        for sd_ in ('left', 'right'):
            hj, kj, aj = (Pj[:, names.index(f'{sd_}_{n}')] for n in ('leg', 'knee', 'foot'))
            ext = ext + 0.5 * np.linalg.norm(hj - aj, axis=1) / (np.linalg.norm(hj - kj, axis=1) + np.linalg.norm(kj - aj, axis=1))
        E = gaussian_filter1d(ext, sig, mode='nearest')
        ev = _edge_events(R, EDGE_TH)
        zl, zf = _zeros(lean), _zeros(R_flat)
        Wn = int(round(EDGE_WIN * FPS))
        out_ev = []
        fr0 = int(_dump[f'seg{i}_fr'][0])
        for kz, to in ev:
            k = int(round(kz))
            lo, hi = max(0, k - Wn), min(T, k + Wn + 1)
            d = float(E[k] - E[lo:hi].mean())
            kind = 1 if d >= EDGE_D else -1 if d <= -EDGE_D else 0
            cnt['up' if kind > 0 else 'down' if kind < 0 else 'flat'] += 1
            dl = float(np.abs(zl - kz).min()) if len(zl) else None
            df = float(np.abs(zf - kz).min()) if len(zf) else None
            pm = None if dl is None or df is None else int(np.ceil(max(dl, df, 1.0)))
            pm_all.append((dl, df))
            out_ev.append([round(kz, 1), int(to), pm, kind, int(round(E[k] * 100)), int(round(E[lo:hi].min() * 100)), int(round(E[lo:hi].max() * 100))])
            print(f'   換刃 段 {i:2d} 第 {fr0 + kz:7.1f} 格 → {"前刃" if to > 0 else "後刃"}；內傾過零差 {"—" if dl is None else f"{dl:4.1f}"} 格、雪面當平的差 {"—" if df is None else f"{df:4.1f}"} 格；'
                  f'腿伸直 {E[k] * 100:4.1f}%（前後 {EDGE_WIN} 秒平均 {E[lo:hi].mean() * 100:4.1f}、最低 {E[lo:hi].min() * 100:4.1f}、最高 {E[lo:hi].max() * 100:4.1f}）→ {["分不出來", "Up", "Down"][kind]}')
        seg = segs[SEG_IDS.index(i)]
        seg['ec'] = out_ev
        seg['e0'] = int(-ev[0][1]) if ev else (int(np.sign(np.median(R))) if abs(np.median(R)) > EDGE_TH / 2 else 0)
        seg['ext'] = [int(round(float(v) * 1000)) for v in E]
        print(f'換刃 段 {i:2d}：{len(ev)} 次；立刃角 {R.min():.0f}~{R.max():.0f}°、內傾 {lean.min():.0f}~{lean.max():.0f}°（相關 {np.corrcoef(R, lean)[0, 1]:.2f}）、腿伸直 {E.min() * 100:.0f}~{E.max() * 100:.0f}%')
    edge_meta = dict(th=EDGE_TH, sm=EDGE_SM, win=EDGE_WIN, d=EDGE_D, n=sum(cnt.values()), **cnt)
    _d = np.array([[a, b] for a, b in pm_all if a is not None and b is not None])
    if len(_d):
        print(f'換刃共 {edge_meta["n"]} 次：Up {cnt["up"]}、Down {cnt["down"]}、分不出來 {cnt["flat"]}；和內傾過零的差 中位數 {np.median(_d[:, 0]):.1f} 格、最大 {_d[:, 0].max():.1f} 格；'
              f'和「雪面當平的」的差 中位數 {np.median(_d[:, 1]):.1f} 格、最大 {_d[:, 1].max():.1f} 格')
v_good = sorted(s['v'] for s in segs if s['v'] is not None)
if v_good:
    V_FALLBACK = round(float(np.median(v_good)), 2)
    print(f'速度推得出來的鏡頭 {len(v_good)} / {nseg}：{v_good[0]}–{v_good[-1]} m/s，中位數 {V_FALLBACK} m/s（推不出來的鏡頭用中位數）')
else:                                  # 一段都推不出來：用設定給的假設值（沒給就借 CASI Level 1 那支的中位數 5.93 m/s）
    V_FALLBACK = V_ASSUME
    print(f'速度一段都推不出來（{nseg} 段），全部用假設值 {V_FALLBACK} m/s 畫')
for s in segs:
    s['vHow'] = '推算' if s['v'] is not None else '假設'
    if s['v'] is None:
        s['v'] = V_FALLBACK
    if V_FIXED is not None:
        s['v'], s['vHow'] = float(V_FIXED), '設定'
rootq, rootp, boardq, locq = (np.concatenate(a) for a in (rootq, rootp, boardq, locq))
N = len(rootq)
print('有人體的格數', N, '本地旋轉最大角度', round(max_angle, 1), '度')
assert max_angle < 150, '本地旋轉太大，w 不能省'
anim = [j for j in range(1, 64) if np.abs(locq[:, j, :3]).max() > 1e-7]
print('有動的關節', len(anim), '；不動的：', [names[j] for j in range(1, 64) if j not in anim])
assert (locq[:, anim, 3] > 0).all()

# ---------------------------------------------------------------- 量化＋壓縮
seg_off = np.cumsum([0] + [s['n'] for s in segs])
for s, o in zip(segs, seg_off):
    s['off'] = int(o)


def quant(x, scale):
    q = np.round(np.asarray(x, np.float64) * scale)
    assert np.abs(q).max() <= 32767
    return q.astype(np.int16)


def delta_t(q):
    """每段各自沿時間做差分（第一格存原值）。q (N,C) int16 → int16（差分不會溢位才成立）。"""
    d = q.astype(np.int32).copy()
    d[1:] -= q[:-1].astype(np.int32)
    for o in seg_off[:-1]:
        d[o] = q[o]
    assert np.abs(d).max() <= 32767
    return d.astype(np.int16)


def planes(a):
    """int16/int32 陣列 (N,C) → 先依通道排（每個通道沿時間連續），再把高低位元組分開放。"""
    a = np.ascontiguousarray(a.T)
    b = a.view(np.uint8).reshape(-1, a.dtype.itemsize)
    return b.T.tobytes()


def pack(parts):
    """[(名稱, bytes)] → gzip；回傳 (base64 字串, 目錄)。"""
    toc, off, blob = {}, 0, b''
    for n, b in parts:
        toc[n] = [off, len(b)]
        off += len(b)
        blob += b
    gz = gzip.compress(blob, 9, mtime=0)
    return base64.b64encode(gz).decode(), toc, len(blob), len(gz)


POS_S = 32767 / max(4.0, float(np.abs(rootp).max()) * 1.05)
a_rootq = delta_t(quant(rootq, QS))
a_rootp = delta_t(quant(rootp, POS_S))
a_boardq = delta_t(quant(boardq, QS))
a_loc = delta_t(quant(locq[:, anim, :3].reshape(N, -1), QS))
b64, toc, raw, gz = pack([('rootq', planes(a_rootq)), ('rootp', planes(a_rootp)), ('boardq', planes(a_boardq)), ('loc', planes(a_loc))])
(OUT / 'data_anim.js').write_text(f'window.D_ANIM="{b64}";\n')
anim_toc = toc
print(f'動作資料：原始 {raw / 1e6:.2f} MB → gzip {gz / 1e6:.2f} MB → base64 {len(b64) / 1e6:.2f} MB')

# 體型：平均＋主成分
S = np.stack(shapes).reshape(nseg, -1)
mean = S.mean(0)
U, sv, Vt = np.linalg.svd(S - mean, full_matrices=False)
K_SHAPE = min(K_SHAPE, int((sv > 1e-7).sum()))             # 段數少的片：有幾個有效的主成分就存幾個（只有一段就是 0 個）
coef = U[:, :K_SHAPE] * sv[:K_SHAPE]
cmax = np.abs(coef).max(0)
coef_n = coef / cmax                                         # 係數落在 −1..1
comp = Vt[:K_SHAPE] * cmax[:, None]                          # (K, 3V) 公尺
MEAN_S = 32767 / (np.abs(mean).max() * 1.01)
mean_q = quant(mean, MEAN_S)
parts = [('mean', planes(mean_q.reshape(nV, 3)))]
comp_scale, comp_bytes, comp_rec = [], [], []
for k in range(K_SHAPE):
    bits = 16 if k < 2 else 8
    lim = 32767 if bits == 16 else 127
    sc = lim / (np.abs(comp[k]).max() * 1.001)
    q = np.round(comp[k] * sc)
    comp_scale.append(sc); comp_bytes.append(bits // 8); comp_rec.append(q / sc)
    parts.append((f'comp{k}', planes(q.astype(np.int16).reshape(nV, 3)) if bits == 16 else np.ascontiguousarray(q.astype(np.int8).reshape(nV, 3).T).tobytes()))
rec = mean_q / MEAN_S + (coef_n @ np.stack(comp_rec) if comp_rec else 0.0)
e = np.linalg.norm((rec - S).reshape(nseg, nV, 3), axis=-1) * 1000
print(f'體型（平均＋{K_SHAPE} 個主成分，含量化）誤差：最大 {e.max():.2f} mm、平均 {e.mean():.3f} mm')
shape_err = [float(e.max()), float(e.mean())]
for s, c in zip(segs, coef_n):
    s['coef'] = [round(float(v), 5) for v in c]

# 權重：每點取最大的 4 個，重新歸一成 0..255
order = np.argsort(-W, axis=0)[:4]                           # (4,V)
w4 = np.take_along_axis(W, order, 0)
w4 = w4 / w4.sum(0)
wq = np.floor(w4 * 255 + 0.5).astype(np.int32)
wq[0] += 255 - wq.sum(0)                                     # 讓每點總和剛好 255（差額補給最大的那個）
assert wq.min() >= 0 and wq.max() <= 255 and (wq.sum(0) == 255).all()
used = sorted(set(order[wq > 0].tolist()))
print('用到的變形關節', len(used), '/', nD)
d = tris.reshape(-1).astype(np.int32)
dd = d.copy(); dd[1:] -= d[:-1]
parts += [('tri', planes(dd.reshape(-1, 1))), ('widx', np.ascontiguousarray(order.astype(np.uint8)).tobytes()),
          ('wval', np.ascontiguousarray(wq.astype(np.uint8)).tobytes())]
b64, toc, raw, gz = pack(parts)
(OUT / 'data_mesh.js').write_text(f'window.D_MESH="{b64}";\n')
print(f'網格資料：原始 {raw / 1e6:.2f} MB → gzip {gz / 1e6:.2f} MB → base64 {len(b64) / 1e6:.2f} MB')

meta = dict(fps=[int(num), int(den)], nFrames=N_TOTAL, nBody=N, nV=nV, nTri=len(tris), nD=nD, qs=QS, posS=POS_S, meanS=MEAN_S,
            K=K_SHAPE, compScale=comp_scale, compBytes=comp_bytes, anim=anim, parents=parents.tolist(),
            ctrl=ctrl_idx.tolist(), drv=drv_idx.tolist(), twScale=[round(float(v), 6) for v in tw_scale],
            boneAxis=[round(float(v), 6) for v in B[:, :, 2].reshape(-1)], names=names,
            animToc=anim_toc, meshToc=toc, segs=segs, cfg=dict(dist=CFG['dist'], camH=CFG['cam_h'], lookH=CFG['look_h'], pxPerM=420.0),
            board=dict(length=1.56, width=0.26, thick=0.016), shapeErrMm=shape_err, vFallback=V_FALLBACK)
if CLIP is not None:
    meta['clip'] = dict(CLIP, startFrame=int(CLIP.get('startFrame', segs[0]['f0'])))
if fl_meta is not None:
    meta['fl'] = fl_meta
if edge_meta is not None:
    meta['edge'] = edge_meta
(OUT / 'data_meta.js').write_text('window.D_META=' + json.dumps(meta, ensure_ascii=False, separators=(',', ':')) + ';\n')

# ---------------------------------------------------------------- 給核對用：幾格的官方頂點（跟拍座標）
rng = np.random.default_rng(0)
picks = sorted(set(rng.integers(0, N, 24).tolist()) | {0, N - 1} | {int(o) for o in seg_off[:-1]})
ref = {}
for gi in picks:
    _p = int(np.searchsorted(seg_off, gi, side='right') - 1)   # 第幾個放進網頁的段
    k = gi - seg_off[_p]
    i = SEG_IDS[_p]                                             # fit 檔裡的段編號
    ident = shape_ident(i)
    rot = z[f'seg{i}_rotations'][k:k + 1].astype(np.float32)
    tr = z[f'seg{i}_translation'][k:k + 1].astype(np.float32)
    V = fitter.vertices(ident, rot, tr)[0].astype(np.float64)
    # 重新算這一格的跟拍座標（整段算過才有平滑後的方向，所以用存下來的四元數反推不行：直接整段重算）
    ref[gi] = (i, k, V)
# 整段重算跟拍座標太慢？其實很快：只算有被抽到的段
out = {}
for i in sorted({v[0] for v in ref.values()}):
    ident = shape_ident(i)
    rot = z[f'seg{i}_rotations'].astype(np.float32)
    tr = z[f'seg{i}_translation'].astype(np.float32)
    Rw, P, L = fitter.pose_world(ident, rot, tr)
    center, long_ax, across, normal = followcam.board_frames(P, L, names, fitter.lm_names)
    head_fwd = Rw[:, names.index('head')] @ np.array([0, 0, 1.0], np.float32)
    C, Rcam, up, info = followcam.follow_cameras(center, long_ax, head_fwd, FPS, **CFG)
    h = followcam._unit((center + CFG['cam_h'] * up - C) / CFG['dist'])
    side = followcam._unit(np.cross(h, up))
    Rf = np.stack([side, up, -h], 1).astype(np.float64)
    for gi, (si, k, V) in ref.items():
        if si == i:
            out[gi] = ((V - center[k]) @ Rf[k].T).astype(np.float32)
# 核對用的參考頂點：預設那支片放 測試/網頁核對/；別的片另放 測試/網頁核對_<輸出資料夾名>/，不蓋掉原本的
test = ROOT / '測試/網頁核對' if OUT.resolve() == (ROOT / '網頁').resolve() else ROOT / '測試' / ('網頁核對_' + OUT.resolve().name)
test.mkdir(parents=True, exist_ok=True)
keys = sorted(out)
np.stack([out[k] for k in keys]).astype('<f4').tofile(test / 'ref_vertices.f32')
(test / 'ref_index.json').write_text(json.dumps(dict(frames=keys, nV=nV)))
print('核對用：', len(keys), '格的官方頂點 →', test)
for f in sorted(OUT.glob('data_*.js')):
    print(f.name, f.stat().st_size)
