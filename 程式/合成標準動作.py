"""把 Interski 那段量到的動作，整理成一圈「標準動作」的週期模型，再合成一段不中斷、可循環的連續彎。

用法：python 程式/合成標準動作.py [輸出資料夾，預設 模型/]
讀：來源擬合/fit_00000.npz、來源擬合/summary.json、來源擬合/data_meta.js（原片逐格擬合的結果與換刃時間、Fall Line 角度；
    這三個檔是從別人的影片量出來的逐格資料，沒有放進公開的版本，可用環境變數 SRC_FIT_DIR 指到別的資料夾）。
需要 Google GNM 的原始碼（放 第三方/GNM，或用環境變數 GNM_SRC 指過去）和模型檔 ~/.cache/gnm/models/v4_0/gnm_body.npz。
寫：<輸出>/fit_00000.npz、<輸出>/summary.json（格式和影片擬合的一樣，直接餵給 匯出網頁資料.py）、<輸出>/model.json（模型的參數和診斷）。

做法（根據從 Interski 2023 加拿大隊示範影片量出來的參數，做一個標準三項核心能力的運動模型）：
1. 只用「左腳在前」而且有換刃的片段（右腳在前的要左右鏡射才能疊，沒做）。
2. 每一格給一個「彎的相位」：換到前刃那一刻＝0、換到後刃那一刻＝π，兩次換刃之間等速內插；
   片段頭尾沒有夾在兩次換刃中間的格子，只往外推 EXT 格（用半圈長度的中位數當速度），其餘不用。
3. 每個關節的旋轉（四元數）、根關節相對板子的旋轉和位置、行進方向相對 Fall Line 的角度，
   各自對相位做 K 階傅立葉級數的最小平方擬合 → 一圈平滑、頭尾相接的週期動作。
4. 一圈的長度＝2 × 完整半圈的中位數；行進方向的平均值（Fall Line 推算的偏差）拿掉，讓 Fall Line 剛好是 S 形的中線。
5. 放到一個平的雪面上（上＝原鏡頭的上），照模型的行進方向和設定速度往前走，寫成和影片擬合同一種格式。
板子不另外建模：匯出時照樣從兩腳的位置算出來，所以腳一定在板子上。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [os.environ.get('GNM_SRC', str(ROOT / '第三方/GNM')), str(ROOT / '程式')]
import followcam  # noqa: E402
import gnmfit  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / '模型'
SRC = Path(os.environ.get('SRC_FIT_DIR', str(ROOT / '來源擬合')))
FIT = SRC / 'fit_00000.npz'
SUMMARY = SRC / 'summary.json'
META = SRC / 'data_meta.js'
MODEL = Path.home() / '.cache/gnm/models/v4_0/gnm_body.npz'
CFG = dict(dist=5.0, cam_h=1.5, look_h=0.85, sigma_sec=0.5, view='back', lead=None, level='board')   # 和 匯出網頁資料.py 一樣
BODY_COEF = [-0.58, -0.31, 0.23, -0.31, -0.75, -0.45, -0.40, -0.88, 0.06, -0.09, -0.50, -0.02]      # 同上（男性、體脂約 18%）
LEAD = '左腳'          # 只用這種站法的片段
K = 4                  # 傅立葉階數
EXT = 25               # 片段頭尾往外推幾格（1 秒）
N_CYC = 6              # 合成幾圈
PH0 = np.pi / 2        # 第 0 格的相位（前刃彎的中間；換刃都落在片子中間，不會剛好在頭尾）
SHAPE_FROM_F0 = 917    # 骨架長度借哪一段（最後一段：最前面那位，最乾淨）

OUT.mkdir(parents=True, exist_ok=True)
fitter = gnmfit.GnmFitter('cpu', str(MODEL))
g = fitter.g_np
names = list(fitter.names)
M = np.load(MODEL, allow_pickle=False)
z = np.load(FIT, allow_pickle=False)
summ = json.load(open(SUMMARY))
meta = json.loads(META.read_text(encoding='utf-8')[len('window.D_META='):].rstrip().rstrip(';'))
num, den = (str(z['fps']).split('/') + ['1'])[:2]
FPS = float(num) / float(den)
_body_idx = [k for k, n in enumerate(str(x) for x in M['identity_names']) if n.startswith('body_')]
fit_id = {s['first']: i for i, s in enumerate(summ['segments'])}


def shape_ident(i):
    ident = z[f'seg{i}_identity'].astype(np.float32).copy()
    ident[_body_idx[:len(BODY_COEF)]] += np.asarray(BODY_COEF, np.float32)
    return ident


def aa_to_quat(r):
    ang = np.linalg.norm(r, axis=-1, keepdims=True)
    k = np.where(ang > 1e-8, np.sin(0.5 * ang) / np.maximum(ang, 1e-8), 0.5)
    return np.concatenate([r * k, np.cos(0.5 * ang)], -1)


def quat_to_aa(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., 3:] < 0, -q, q)
    s = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    ang = 2 * np.arctan2(s, q[..., 3:])
    return q[..., :3] * np.where(s > 1e-9, ang / np.maximum(s, 1e-9), 2.0)


def mat_to_quat(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(R.shape[:-2] + (4,))


def quat_to_mat(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(q.shape[:-1] + (3, 3))


def quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def basis(ph):
    cols = [np.ones_like(ph)]
    for k in range(1, K + 1):
        cols += [np.cos(k * ph), np.sin(k * ph)]
    return np.stack(cols, -1)


# ---------------------------------------------------------------- 1. 收集量到的格子（跟拍座標）＋相位
use = [s for s in meta['segs'] if s['lead'] == LEAD and s.get('ec')]
halves = []
for s in use:
    ks = [e[0] for e in s['ec']]
    halves += [b - a for a, b in zip(ks[:-1], ks[1:])]
H = float(np.median(halves))                 # 半圈（一個彎）的格數
print(f'用的片段（{LEAD}在前、有換刃）：', [(s['f0'], s['n'], len(s['ec'])) for s in use])
print('完整半圈（格）：', [round(h, 1) for h in halves], '→ 中位數', H, f'格＝{H / FPS:.2f} 秒')

PH, RQ, RP, QL, AL, EX, SEGNO, ST = [], [], [], [], [], [], [], []
for s in use:
    i = fit_id[s['f0']]
    ident = shape_ident(i)
    rot = z[f'seg{i}_rotations'].astype(np.float32)
    tr = z[f'seg{i}_translation'].astype(np.float32)
    T = len(rot)
    Rw, P, L = fitter.pose_world(ident, rot, tr)
    center, long_ax, across, normal = followcam.board_frames(P, L, names, fitter.lm_names)
    head_fwd = Rw[:, names.index('head')] @ np.array([0, 0, 1.0], np.float32)
    C, Rcam, up, info = followcam.follow_cameras(center, long_ax, head_fwd, FPS, **CFG)
    assert info['lead_foot'] == LEAD
    h = followcam._unit((center + CFG['cam_h'] * up - C) / CFG['dist'])
    side = followcam._unit(np.cross(h, up))
    Rf = np.stack([side, up, -h], 1).astype(np.float64)
    ql = aa_to_quat(np.asarray(g.bone_aligned_to_world_aligned_rotations(rot), np.float64))
    rq = quat_mul(mat_to_quat(Rf), ql[:, 0])
    rp = np.einsum('tij,tj->ti', Rf, (P[:, 0] - center).astype(np.float64))
    ks = np.array([e[0] for e in s['ec']])
    ps = (0.0 if s['ec'][0][1] > 0 else np.pi) + np.pi * np.arange(len(ks))
    t = np.arange(T, dtype=np.float64)
    ph = np.full(T, np.nan)
    m = (t >= ks[0]) & (t <= ks[-1])
    ph[m] = np.interp(t[m], ks, ps)
    m = (t < ks[0]) & (t >= ks[0] - EXT)
    ph[m] = ps[0] - (ks[0] - t[m]) * np.pi / H
    m = (t > ks[-1]) & (t <= ks[-1] + EXT)
    ph[m] = ps[-1] + (t[m] - ks[-1]) * np.pi / H
    ok = np.isfinite(ph)
    # 行進方向相對 Fall Line 的角度（正＝朝 Fall Line 的左邊）＝ −fl；先接成連續的再用
    al = -np.unwrap(np.radians(np.asarray(s['fl'], np.float64) / 10))
    PH.append(ph[ok]); RQ.append(rq[ok]); RP.append(rp[ok]); QL.append(ql[ok]); AL.append(al[ok])
    EX.append(np.asarray(s['ext'], np.float64)[ok] / 1000); SEGNO.append(np.full(int(ok.sum()), s['f0']))
    ST.append(np.linalg.norm(P[:, names.index('left_foot')] - P[:, names.index('right_foot')], axis=1)[ok])
    print(f'  段 f0={s["f0"]}：{T} 格用 {int(ok.sum())} 格；行進方向相對 Fall Line {np.degrees(al[ok]).min():.0f}~{np.degrees(al[ok]).max():.0f}°')
PH, RQ, RP, QL, AL, EX, SEGNO, ST = (np.concatenate(a) for a in (PH, RQ, RP, QL, AL, EX, SEGNO, ST))
STANCE = float(np.median(ST))            # 兩腳踝的距離：量到的中位數；合成時固定成這個值
print(f'量到的兩腳踝距離 {ST.min() * 100:.0f}~{ST.max() * 100:.0f} 公分，中位數 {STANCE * 100:.1f} 公分')
N = len(PH)
print('拿來擬合的格數', N)


def align(q):
    """讓一串四元數落在同一個半球（q 和 −q 是同一個旋轉）。"""
    q = q * np.sign((q * q[:1]).sum(-1, keepdims=True) + 1e-12)
    ref = q.mean(0)
    return q * np.sign((q * ref).sum(-1, keepdims=True) + 1e-12)


# ---------------------------------------------------------------- 2. 對相位做傅立葉擬合
X = basis(PH)
XtX = X.T @ X + 1e-6 * np.eye(X.shape[1])


def fit(Y):
    return np.linalg.solve(XtX, X.T @ Y)


RQ = align(RQ)
for j in range(QL.shape[1]):
    QL[:, j] = align(QL[:, j])
c_rq, c_rp, c_al, c_ex = fit(RQ), fit(RP), fit(AL[:, None]), fit(EX[:, None])
c_ql = fit(QL.reshape(N, -1))


def rms_deg(Y, C):
    """擬合後和每一格的夾角（度）的均方根。"""
    Yh = X @ C
    Yh = Yh / np.linalg.norm(Yh.reshape(N, -1, 4), axis=-1, keepdims=True).reshape(N, -1, 1).repeat(4, -1).reshape(Yh.shape) if Yh.shape[1] % 4 == 0 else Yh
    d = np.clip(np.abs((Yh.reshape(N, -1, 4) * Y.reshape(N, -1, 4)).sum(-1)), 0, 1)
    return np.degrees(2 * np.arccos(d))


e_root = rms_deg(RQ, c_rq)[:, 0]
e_j = rms_deg(QL.reshape(N, -1), c_ql)
print(f'根關節：和量到的每一格差 中位數 {np.median(e_root):.1f}°、九成以內 {np.percentile(e_root, 90):.1f}°')
big = np.argsort(-np.median(e_j, 0))[:6]
print('關節：差最多的', [(names[j], round(float(np.median(e_j[:, j])), 1)) for j in big], f'；全部關節中位數 {np.median(e_j):.1f}°')
al_res = AL - (X @ c_al)[:, 0]
print(f'行進方向：平均（拿掉的偏差）{np.degrees(c_al[0, 0]):.1f}°、擬合殘差均方根 {np.degrees(np.sqrt((al_res ** 2).mean())):.1f}°')

# ---------------------------------------------------------------- 3. 合成
TC = int(round(2 * H))                       # 一圈的格數
T = N_CYC * TC
ph = PH0 + 2 * np.pi * np.arange(T) / TC
Xs = basis(ph)
rq = Xs @ c_rq
rq /= np.linalg.norm(rq, axis=-1, keepdims=True)
rp = Xs @ c_rp
ql = (Xs @ c_ql).reshape(T, -1, 4)
ql /= np.linalg.norm(ql, axis=-1, keepdims=True)
c_al0 = c_al.copy()
c_al0[0] = 0                                  # 拿掉平均：Fall Line 當成 S 形的中線
al = (Xs @ c_al0)[:, 0]
ex = (Xs @ c_ex)[:, 0]

v_used = [s['v'] for s in use if s['vHow'] == '推算']
V = float(np.median(v_used))                  # 設定速度＝用到的片段裡推算速度的中位數
UPv = followcam.UP.astype(np.float64)
d_fl = np.array([0.0, 0.0, -1.0])             # Fall Line：朝原鏡頭的方向（隨便定的，平面上哪個方向都一樣）
s_d = np.cross(d_fl, UPv)                     # 沿 Fall Line 走時的右手邊
phi = -al                                     # Fall Line 相對行進方向的角度（正＝在右手邊）
hdir = np.cos(phi)[:, None] * d_fl - np.sin(phi)[:, None] * s_d
side = np.cross(hdir, UPv)
Rf = np.stack([side, np.tile(UPv, (T, 1)), -hdir], 1)
assert np.allclose(np.linalg.det(Rf), 1, atol=1e-6)
center = np.cumsum(hdir * V / FPS, 0)
i_shape = fit_id[SHAPE_FROM_F0]
ident_raw = z[f'seg{i_shape}_identity'].astype(np.float32)
ident = shape_ident(i_shape)
Jb = np.asarray(M['template_joint_positions'], np.float64) + np.tensordot(ident.astype(np.float64), np.asarray(M['joint_identity_basis'], np.float64), 1)
parents = np.asarray(M['joint_parent_indices']).astype(int)
assert (parents[1:] < np.arange(1, len(parents))).all()
from scipy.spatial.transform import Rotation  # noqa: E402


def fk(Rl, p0):
    """Rl (T,J,3,3)＝世界對齊的本地旋轉（第 0 個是根關節在世界裡的旋轉）、p0＝根關節位置 → 各關節的世界旋轉和位置。"""
    Rw, P = np.empty_like(Rl), np.empty(Rl.shape[:2] + (3,))
    Rw[:, 0], P[:, 0] = Rl[:, 0], p0
    for j in range(1, Rl.shape[1]):
        p = parents[j]
        Rw[:, j] = Rw[:, p] @ Rl[:, j]
        P[:, j] = P[:, p] + Rw[:, p] @ (Jb[j] - Jb[p])
    return Rw, P


def rot_between(a, b):
    """把單位向量 a 轉到 b 的最小旋轉 (T,3,3)。"""
    ax = np.cross(a, b)
    sn = np.linalg.norm(ax, axis=-1, keepdims=True)
    ang = np.arctan2(sn, (a * b).sum(-1, keepdims=True))
    return Rotation.from_rotvec(ax / np.maximum(sn, 1e-12) * ang).as_matrix()


def official(Rl, p0):
    rw = quat_to_aa(mat_to_quat(Rl)).astype(np.float32)
    r = np.asarray(g.world_aligned_to_bone_aligned_rotations(rw), np.float32)
    assert np.abs(np.asarray(g.bone_aligned_to_world_aligned_rotations(r), np.float64) - rw).max() < 1e-3
    t = (p0 - Jb[0]).astype(np.float32)
    return r, t, fitter.pose_world(ident, r, t)


Rl = quat_to_mat(ql)
Rl[:, 0] = np.einsum('tji,tjk->tik', Rf, quat_to_mat(rq))     # 世界裡的根關節旋轉 = Rfᵀ · 跟拍座標裡的旋轉
p0 = center + np.einsum('tji,tj->ti', Rf, rp)
Rw, P = fk(Rl, p0)
_, _, (_, P_off, _) = official(Rl, p0)
assert np.abs(P - P_off).max() < 2e-3, np.abs(P - P_off).max()   # 我自己的前向運動學和官方的一樣

# 兩腳間距固定：兩腳踝的中點和連線方向不動，只把距離拉成 STANCE；每條腿先改膝蓋彎多少、再整條腿繞髖關節轉過去，腳掌的方向不變
jL, jR = names.index('left_foot'), names.index('right_foot')
mid = 0.5 * (P[:, jL] + P[:, jR])
u = followcam._unit(P[:, jL] - P[:, jR])
st0 = np.linalg.norm(P[:, jL] - P[:, jR], axis=1)
for sd_, sg in (('left', 1.0), ('right', -1.0)):
    jh, jk, ja = (names.index(f'{sd_}_{n}') for n in ('leg', 'knee', 'foot'))
    assert parents[jk] == jh and parents[ja] == jk
    ph_, pk_, pa_ = P[:, jh], P[:, jk], P[:, ja]
    pt = mid + sg * 0.5 * STANCE * u
    u1, u2 = pk_ - ph_, pa_ - pk_
    l1, l2 = np.linalg.norm(u1, axis=1), np.linalg.norm(u2, axis=1)
    d0 = np.linalg.norm(pa_ - ph_, axis=1)
    d1 = np.clip(np.linalg.norm(pt - ph_, axis=1), np.abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4)
    th0 = np.arccos(np.clip((l1 ** 2 + l2 ** 2 - d0 ** 2) / (2 * l1 * l2), -1, 1))
    th1 = np.arccos(np.clip((l1 ** 2 + l2 ** 2 - d1 ** 2) / (2 * l1 * l2), -1, 1))
    nrm = followcam._unit(np.cross(u1, u2))
    Qk = Rotation.from_rotvec(nrm * (th0 - th1)[:, None]).as_matrix()
    pa2 = pk_ + np.einsum('tij,tj->ti', Qk, u2)
    Q = rot_between(followcam._unit(pa2 - ph_), followcam._unit(pt - ph_))
    Rh, Rk, Ra = Q @ Rw[:, jh], Q @ Qk @ Rw[:, jk], Rw[:, ja]
    Rl[:, jh] = np.swapaxes(Rw[:, parents[jh]], 1, 2) @ Rh
    Rl[:, jk] = np.swapaxes(Rh, 1, 2) @ Rk
    Rl[:, ja] = np.swapaxes(Rk, 1, 2) @ Ra
    print(f'  {sd_} 腿：膝蓋角度改 {np.degrees(th1 - th0).min():+.1f}~{np.degrees(th1 - th0).max():+.1f}°、整條腿轉 {np.degrees(np.arccos(np.clip((np.trace(Q, axis1=1, axis2=2) - 1) / 2, -1, 1))).max():.1f}° 以內')

# 板子放平：整個人繞板子中心轉一下，讓板子的長軸躺在雪面上（原片的坡度、鏡頭俯仰留下來的前後翹拿掉）
rot, tr, (Rw_o, P_o, L_o) = official(Rl, p0)
c1, long1, _, _ = followcam.board_frames(P_o, L_o, names, fitter.lm_names)
pitch0 = np.degrees(np.arcsin(np.clip(long1.astype(np.float64) @ UPv, -1, 1)))
flat = followcam._unit(long1 - (long1 @ UPv)[:, None] * UPv)
Q = rot_between(long1.astype(np.float64), flat.astype(np.float64))
Rl[:, 0] = Q @ Rl[:, 0]
p0 = c1 + np.einsum('tij,tj->ti', Q, p0 - c1)
rot, tr, (Rw, P, L) = official(Rl, p0)

# 自我檢查：合成出來的動作再走一次和匯出一樣的量法
c2, long_ax, across, normal = followcam.board_frames(P, L, names, fitter.lm_names)
head_fwd = Rw[:, names.index('head')] @ np.array([0, 0, 1.0], np.float32)
C, Rcam, up, info = followcam.follow_cameras(c2, long_ax, head_fwd, FPS, **CFG)
roll = -np.degrees(np.arctan2((across * UPv).sum(1), (normal * UPv).sum(1)))
off = np.linalg.norm(c2 - center, axis=1)
pitch = np.degrees(np.arcsin(np.clip(long_ax.astype(np.float64) @ UPv, -1, 1)))
stance = np.linalg.norm(P[:, jL] - P[:, jR], axis=1)
print(f'合成：{N_CYC} 圈 × {TC} 格＝{T} 格（{T / FPS:.1f} 秒）、速度 {V} m/s、前腳 {info["lead_foot"]}（{info["lead_how"]}）')
print(f'  立刃角 {roll.min():.1f}~{roll.max():.1f}°、行進方向相對 Fall Line ±{np.degrees(np.abs(al).max()):.1f}°、腿伸直（模型）{ex.min() * 100:.0f}~{ex.max() * 100:.0f}%')
print(f'  板子中心和設定路徑的差 {off.min() * 100:.1f}~{off.max() * 100:.1f} 公分；板子前後翹 修前 {pitch0.min():.1f}~{pitch0.max():.1f}° → 修後 {pitch.min():.2f}~{pitch.max():.2f}°')
print(f'  兩腳踝距離 修前 {st0.min() * 100:.1f}~{st0.max() * 100:.1f} → 修後 {stance.min() * 100:.1f}~{stance.max() * 100:.1f} 公分')
d_loop = np.abs(rot[:TC] - rot[TC:2 * TC]).max()
print(f'  第 1 圈和第 2 圈的關節旋轉差最大 {d_loop:.2e}（應該是 0：每一圈都一樣）')

np.savez_compressed(OUT / 'fit_00000.npz', clip_start=np.float64(0), clip_dur=np.float64(T / FPS), fps=z['fps'], joint_names=z['joint_names'],
                    seg0_frame=np.arange(T), seg0_identity=ident_raw, seg0_rotations=rot, seg0_translation=tr)
json.dump(dict(raw_end=T, segments=[dict(first=0, frames=T, lead_foot=info['lead_foot'], err_2d_pct_of_height=0.0, err_body_mm=0.0, depth_m=[0.0, 0.0, 0.0])]),
          open(OUT / 'summary.json', 'w'), ensure_ascii=False)
json.dump(dict(lead=LEAD, K=K, ext=EXT, nCyc=N_CYC, frames=T, cycleFrames=TC, halfFrames=H, halves=[round(h, 1) for h in halves], fps=FPS,
               used=[dict(f0=s['f0'], n=s['n'], events=len(s['ec']), v=s['v'], vHow=s['vHow']) for s in use], nFit=N, v=V,
               flDir=d_fl.tolist(), headingAmpDeg=round(float(np.degrees(np.abs(al).max())), 1), headingBiasDeg=round(float(np.degrees(c_al[0, 0])), 1),
               rootErrDeg=[round(float(np.median(e_root)), 1), round(float(np.percentile(e_root, 90)), 1)], jointErrDegMedian=round(float(np.median(e_j)), 1),
               rollDeg=[round(float(roll.min()), 1), round(float(roll.max()), 1)], stanceCm=round(STANCE * 100, 1), stanceBeforeCm=[round(float(st0.min() * 100), 1), round(float(st0.max() * 100), 1)], pitchBeforeDeg=[round(float(pitch0.min()), 1), round(float(pitch0.max()), 1)], extPct=[round(float(ex.min() * 100)), round(float(ex.max() * 100))],
               shapeFromF0=SHAPE_FROM_F0), open(OUT / 'model.json', 'w'), ensure_ascii=False, indent=1)
print('寫好', OUT)
