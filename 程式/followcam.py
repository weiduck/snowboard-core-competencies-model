"""定距跟拍：用擬合好的 GNM Body，從「固定跟在後面」的虛擬鏡頭重看動作；左邊放原片的同比例放大。

座標一律是原鏡頭的相機座標（x 右、y 下、z 往前，公尺）。做了三個假設（成品說明要講）：
1. 左右有沒有歪，照原鏡頭（假設原鏡頭拿得正）；前後則讓板子長軸保持水平，像把鏡頭綁在板尾正後方。
   所以坡度、板頭翹起或下壓在這個視角看不出來。（level='camera' 可退回「原鏡頭的上就是真的上」。）
2. 「後面」＝板尾那一側：板子方向用兩腳踝連線，哪一頭是板頭看頭轉向哪邊（看不出來就當左腳在前）。
3. 板子是照兩腳的位置和腳底方向畫的示意，不是從影片量到的。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

UP = np.array([0.0, -1.0, 0.0], np.float32)
COL_LEFT = (1.00, 0.55, 0.15)      # 左半身：橘
COL_RIGHT = (0.16, 0.62, 0.70)     # 右半身：青
COL_BOARD = (0.16, 0.19, 0.27)
COL_FLOOR = (0.56, 0.61, 0.70)     # 跳舞模式腳下的圓形地板


def _unit(v, eps=1e-8):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def gauss_t(x, sigma, trend=False):
    """沿時間（第 0 維）做高斯平滑。sigma 單位是格。
    trend=True：邊界用「反對稱鏡射」，頭尾有固定趨勢（越滑越遠）時不會被壓平。"""
    x = np.asarray(x, np.float32)
    T = x.shape[0]
    if sigma <= 0 or T < 3:
        return x.copy()
    r = int(min(max(1, round(3 * sigma)), T - 1))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()
    flat = x.reshape(T, -1)
    pad = np.pad(flat, ((r, r), (0, 0)), mode='reflect', reflect_type='odd' if trend else 'even')
    out = np.stack([np.convolve(pad[:, c], k, mode='valid') for c in range(flat.shape[1])], 1)
    return out.reshape(x.shape).astype(np.float32)


# ------------------------------------------------------------------ 板子
def board_mesh(length=1.56, width=0.26, thick=0.016, nx=130, ny=18):
    """板子本地座標：x 長軸、y 橫軸、z 法線；上表面 z=0。切成小格（光柵器每個三角形的取樣點有上限）。"""
    a = length / 2 - width / 2
    xs = np.linspace(-length / 2, length / 2, nx + 1)
    over = np.clip(np.abs(xs) - a, 0, None)
    hw = np.sqrt(np.clip((width / 2) ** 2 - over ** 2, 0, None))
    ys = np.linspace(-1, 1, ny + 1)
    X = np.repeat(xs[:, None], ny + 1, 1)
    Y = hw[:, None] * ys[None]
    top = np.stack([X, Y, np.zeros_like(X)], -1).reshape(-1, 3)
    bot = top + np.array([0, 0, -thick])
    idx = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    n = len(top)
    faces = [tri, tri[:, ::-1] + n]
    for e in (idx[:, 0], idx[:, -1]):                    # 兩條側邊
        s = np.stack([e[:-1], e[1:], e[1:] + n, e[:-1] + n], -1)
        faces += [s[:, [0, 1, 2]], s[:, [0, 2, 3]]]
    return np.concatenate([top, bot]).astype(np.float32), np.concatenate(faces).astype(np.int64)


def board_frames(P, L, names, lm_names, sole_gap=0.02):
    """關節 P (T,J,3)、對應點 L (T,nl,3) → 板子的 中心、長軸（指向左腳）、橫軸（指向腳尖）、法線（指向身體）。"""
    j, l = names.index, lm_names.index
    aL, aR = P[:, j('left_foot')], P[:, j('right_foot')]
    long_ax = _unit(aL - aR)
    feet, toe_dir = [], 0
    for s in ('left', 'right'):
        heel = L[:, l(f'{s}_heel')]
        toe = 0.5 * (L[:, l(f'{s}_big_toe')] + L[:, l(f'{s}_small_toe')])
        toe_dir = toe_dir + _unit(toe - heel)
        feet += [heel, toe]
    across = _unit(toe_dir - (toe_dir * long_ax).sum(-1, keepdims=True) * long_ax)
    normal = _unit(np.cross(long_ax, across))
    mid = 0.5 * (aL + aR)
    sgn = np.sign(((P[:, j('hips')] - mid) * normal).sum(-1, keepdims=True))
    sgn[sgn == 0] = 1
    normal = normal * sgn
    pts = np.stack(feet, 1)                              # (T,4,3) 兩腳的腳跟、腳尖
    center = pts.mean(1)
    low = ((pts - center[:, None]) * normal[:, None]).sum(-1).min(1)     # 腳底最低點（沿法線）
    center = center + (low - sole_gap)[:, None] * normal
    return center.astype(np.float32), long_ax.astype(np.float32), across.astype(np.float32), normal.astype(np.float32)


# ------------------------------------------------------------------ 鏡頭
def follow_cameras(center, long_ax, head_fwd, fps, dist=5.0, cam_h=1.5, look_h=0.85, sigma_sec=0.5,
                   view='back', lead=None, level='board'):
    """每格一台虛擬鏡頭：離板子中心固定距離、固定高度，方位跟著（平滑過的）板子方向。

    回傳 C (T,3)、Rcam (T,3,3；列＝鏡頭的 右、下、前)、up (T,3)、info。
    view：back＝在後面（看往行進方向）、front＝在前面、toe＝腳尖側、heel＝腳跟側。
    lead：'left'／'right' 指定前腳；None＝看頭的朝向自己判斷。
    level：board＝鏡頭的「上」取成和板子長軸垂直、又最接近原鏡頭的上（鏡頭像綁在板尾正後方，
           原鏡頭俯視或坡度造成的前後傾會被拿掉）；camera＝直接用原鏡頭的上。
    """
    q = (head_fwd * long_ax).sum(-1)
    med = float(np.median(q))
    if lead in ('left', 'right'):
        s, how = (1.0 if lead == 'left' else -1.0), '指定'
    elif abs(med) < 0.10:
        s, how = 1.0, '看不出來，當成左腳在前'
    else:
        s, how = (1.0 if med > 0 else -1.0), '看頭的朝向'
    travel = s * long_ax
    if level == 'camera':
        travel = _unit(travel - (travel @ UP)[:, None] * UP)
    h = gauss_t(travel, sigma_sec * fps)
    if level == 'camera':
        h = h - (h @ UP)[:, None] * UP
    bad = np.linalg.norm(h, axis=-1) < 0.2               # 平滑後幾乎抵銷（方向大翻轉）：退回當格方向
    h[bad] = travel[bad]
    h = _unit(h)
    up = _unit(UP[None] - (h @ UP)[:, None] * h)         # 和行進方向垂直、最接近原鏡頭的上
    side = _unit(np.cross(h, up))                        # 行進方向的右手邊
    # 腳尖側在行進方向的哪一邊：左腳在前（s=+1）時腳尖朝右手邊
    off = dict(back=-h, front=h, toe=s * side, heel=-s * side)[view]
    target = center + look_h * up
    C = center + cam_h * up + dist * off
    f = _unit(target - C)
    r = _unit(np.cross(f, up))
    d = np.cross(f, r)
    Rcam = np.stack([r, d, f], 1).astype(np.float32)
    ang = np.degrees(np.arctan2((travel * side).sum(-1), (travel * h).sum(-1)))     # 板子相對鏡頭方位的偏角
    tilt = np.degrees(np.arcsin(np.clip(h @ UP, -1, 1)))                           # 行進方向相對原鏡頭水平面的仰角
    info = dict(lead_foot='左腳' if s > 0 else '右腳', lead_how=how, head_toward_left_median=med,
                head_toward_left_frac=float((q > 0).mean()), board_yaw_vs_cam_deg=[float(ang.min()), float(ang.max())],
                travel_pitch_vs_camera_deg=[float(tilt.min()), float(np.median(tilt)), float(tilt.max())],
                level=level, eff_dist=float(np.linalg.norm((target - C)[0])))
    return C.astype(np.float32), Rcam, up.astype(np.float32), info


def dance_cameras(Rw, P, L, names, lm_names, fps, dist=5.0, cam_h=1.1, look_h=0.9, sigma_sec=0.5, view='front',
                  sole_gap=0.0):
    """跳舞模式：整段用同一個鏡頭方位（不跟著人轉，轉身才看得出來），只有位置跟著人走。

    假設（成品說明要講）：
    1. 「上」＝這一段裡「兩腳中點 → 脖子」的中位方向（把舞者的平均站立方向當成鉛直）。
       原鏡頭從正上方或斜上方拍也沒關係；代價是整段都往同一邊傾的話會被扶正。
    2. 「正面」＝這一段骨盆朝向（去掉上下分量）的平均；整段一直轉身看不出來時，用第一格的朝向。
    3. 地板＝腳底在這一段裡常到的最低高度；圓形地板只是示意。
    鏡頭跟著（平滑過的）兩腳中點走，所以走位會被抵銷，抬腿、蹲、跳還看得到。

    回傳 floor (T,3)、up、front、side（各 (3,)）、C (T,3)、Rcam (T,3,3)、info。
    """
    j, l = names.index, lm_names.index
    T = len(P)
    mid = 0.5 * (P[:, j('left_foot')] + P[:, j('right_foot')])
    up = _unit(np.median(_unit(P[:, j('neck')] - mid), 0))
    fw = Rw[:, j('hips')] @ np.array([0, 0, 1.0], np.float32)
    fh = _unit(fw - (fw @ up)[:, None] * up)                 # 每格的骨盆朝向（水平分量）
    mean = fh.mean(0)
    steady = float(np.linalg.norm(mean))                     # 1＝整段朝同一邊；接近 0＝一直轉
    how = '骨盆朝向的平均'
    if steady < 0.3:
        mean, how = fh[0], '整段一直轉身，用第一格的朝向'
    front = mean - (mean @ up) * up
    if np.linalg.norm(front) < 1e-3:                         # 極端情況：隨便取一個和「上」垂直的方向
        front, how = np.cross(up, np.array([1.0, 0, 0], np.float32)), '看不出朝向，任取'
    front = _unit(front)
    side = _unit(np.cross(up, front))                        # 舞者的左手邊
    c = gauss_t(mid, sigma_sec * fps, trend=True)
    pts = np.stack([L[:, l(f'{s}_{k}')] for s in ('left', 'right') for k in ('heel', 'big_toe', 'small_toe')], 1)
    low = ((pts - c[:, None]) @ up).min(1)                   # 每格最低的腳底點（相對平滑過的兩腳中點）
    off = float(np.percentile(low, 10))
    floor = c + (off - sole_gap) * up
    d = dict(front=front, back=-front, left=side, right=-side)[view]
    target = floor + look_h * up
    C = floor + cam_h * up + dist * d
    f = _unit(target[0] - C[0])
    r = _unit(np.cross(f, up))
    dn = np.cross(f, r)
    Rcam = np.tile(np.stack([r, dn, f], 0).astype(np.float32), (T, 1, 1))
    yaw = np.degrees(np.arctan2(fh @ side, fh @ front))      # 每格骨盆朝向相對「正面」的偏角（正＝轉向自己的左邊）
    to_cam = -_unit(c.mean(0))
    tc = to_cam - (to_cam @ up) * up
    face_cam = float(np.degrees(np.arccos(np.clip(_unit(tc) @ front, -1, 1)))) if np.linalg.norm(tc) > 0.05 else None
    hop = (low - off)                                        # 腳底離地板多高
    info = dict(up_vs_camera_up_deg=float(np.degrees(np.arccos(np.clip(up @ UP, -1, 1)))),
                up_spread_deg=float(np.degrees(np.arccos(np.clip(_unit(P[:, j('neck')] - mid) @ up, -1, 1))).mean()),
                facing_steady=steady, front_how=how, front_vs_to_camera_deg=face_cam,
                pelvis_yaw_deg=[float(yaw.min()), float(yaw.max())], floor_offset_m=off,
                lowest_sole_above_floor_m=[float(hop.min()), float(np.median(hop)), float(hop.max())],
                center_travel_m=float(np.linalg.norm(c[-1] - c[0])), eff_dist=float(np.linalg.norm(target[0] - C[0])))
    return (floor.astype(np.float32), up.astype(np.float32), front.astype(np.float32), side.astype(np.float32),
            C.astype(np.float32), Rcam, info)


# ------------------------------------------------------------------ 畫面
def make_background(Wp, Hp, px_per_m, dev):
    """淡色漸層＋每 0.5 公尺一條細線；中間那條直線＝通過板子中心的鉛直線。"""
    y = torch.linspace(0, 1, Hp, device=dev)[:, None, None]
    top = torch.tensor([0.90, 0.93, 0.96], device=dev)
    bot = torch.tensor([0.76, 0.81, 0.88], device=dev)
    bg = (top * (1 - y) + bot * y).expand(Hp, Wp, 3).clone()
    step = 0.5 * px_per_m
    cx, cy = Wp / 2.0, Hp / 2.0
    xs = torch.arange(Wp, device=dev).float()
    ys = torch.arange(Hp, device=dev).float()
    dx = ((xs - cx) / step - torch.round((xs - cx) / step)).abs() * step
    dy = ((ys - cy) / step - torch.round((ys - cy) / step)).abs() * step
    line = torch.maximum((1 - dx).clamp(0, 1)[None, :].expand(Hp, Wp), (1 - dy).clamp(0, 1)[:, None].expand(Hp, Wp))
    bg = bg * (1 - 0.10 * line[..., None])
    mid = (1.5 - (xs - cx).abs()).clamp(0, 1)[None, :, None]
    bg = bg * (1 - 0.28 * mid)
    return bg


def paste_label(img, label, x, y):
    """img (H,W,3) float 0..1；label (h,w,4) float 0..1（RGBA）。"""
    if label is None:
        return img
    h, w = label.shape[:2]
    h, w = min(h, img.shape[0] - y), min(w, img.shape[1] - x)
    a = label[:h, :w, 3:4]
    img[y:y + h, x:x + w] = img[y:y + h, x:x + w] * (1 - a) + label[:h, :w, :3] * a
    return img


def crop_locked(ft, u, v, scale, Wp, Hp):
    """原片 ft (H,W,3) uint8 → (Hp,Wp,3) float：把 (u,v) 放到畫面中央，放大 scale 倍；出界是黑的。"""
    Hs, Ws = ft.shape[:2]
    dev = ft.device
    xs = (torch.arange(Wp, device=dev).float() + 0.5 - Wp / 2.0) / scale + u
    ys = (torch.arange(Hp, device=dev).float() + 0.5 - Hp / 2.0) / scale + v
    gx = xs / Ws * 2 - 1
    gy = ys / Hs * 2 - 1
    grid = torch.stack([gx[None, :].expand(Hp, Wp), gy[:, None].expand(Hp, Wp)], -1)[None]
    src = ft.permute(2, 0, 1)[None].float() / 255.0
    if scale < 1:                                        # 縮小時先模糊一下，避免鋸齒
        k = int(min(8, max(1, round(1 / scale))))
        if k > 1:
            src = F.avg_pool2d(src, k, 1, k // 2, count_include_pad=False)[..., :Hs, :Ws]
    out = F.grid_sample(src, grid, mode='bilinear', padding_mode='zeros', align_corners=False)[0].permute(1, 2, 0)
    inside = ((gx.abs() <= 1)[None, :] & (gy.abs() <= 1)[:, None])[..., None]
    return torch.where(inside, out, torch.full_like(out, 0.16))


class FollowRenderer:
    """一個片段裡每一段（同一個人、同一個鏡頭）先 prepare，之後逐格 frame()。"""

    def __init__(self, fitter, raster, dev, Wd=1920, Hd=1080, fps=29.97, cfg=None, labels=None):
        c = dict(dist=5.0, cam_h=1.5, look_h=0.85, sigma_sec=0.5, px_per_m=375.0, view='back', lead=None,
                 level='board', sigma_center=3.0, sigma_depth=8.0, board=True, mode='board', floor_r=0.8)
        c.update(cfg or {})
        if c['mode'] == 'dance':                             # 跳舞：不畫板子，改畫圓形地板
            c['board'] = False
        self.c, self.fitter, self.raster, self.dev = c, fitter, raster, dev
        self.Wd, self.Hd, self.fps = Wd, Hd, float(fps)
        self.Wp, self.Hp = Wd // 2, Hd
        self.bg = make_background(self.Wp, self.Hp, c['px_per_m'], dev)
        self.labels = labels or {}
        g = fitter.g_np
        Vrest = np.asarray(g())
        t = np.clip(Vrest[:, 0] / 0.012, -1, 1)[:, None] * 0.5 + 0.5          # 站姿 x>0 是角色的左邊
        vc = t * np.array(COL_LEFT) + (1 - t) * np.array(COL_RIGHT)
        nV = len(Vrest)
        self.nV = nV
        faces = [fitter.triangles]
        cols = [vc]
        self.board_v = None                                  # 人體以外的道具（板子或地板），本地座標
        if c['mode'] == 'dance':
            bv, bf = board_mesh(length=2 * c['floor_r'], width=2 * c['floor_r'], thick=0.012, nx=130, ny=80)
            pcol = COL_FLOOR
        elif c['board']:
            bv, bf = board_mesh()
            pcol = COL_BOARD
        else:
            bv = None
        if bv is not None:
            self.board_v = bv
            faces.append(bf + nV)
            cols.append(np.tile(np.array(pcol), (len(bv), 1)))
        self.body_faces = torch.as_tensor(fitter.triangles, device=dev)
        self.faces = torch.as_tensor(np.concatenate(faces), device=dev)
        self.vcol = torch.as_tensor(np.concatenate(cols), dtype=torch.float32, device=dev)
        self.seg = None

    def prepare(self, identity, rotations, translation, focal, cen):
        """算這一段的關節、板子、鏡頭、原片放大倍率。回傳診斷數字。"""
        c, f = self.c, self.fitter
        Rw, P, L = f.pose_world(identity, rotations, translation)
        if c['mode'] == 'dance':
            center, up1, front, side, C, Rcam, info = dance_cameras(Rw, P, L, f.names, f.lm_names, self.fps, c['dist'], c['cam_h'],
                                                                    c['look_h'], c['sigma_sec'], c['view'])
            T = len(P)
            up = np.tile(up1, (T, 1))
            long_ax, across, normal = np.tile(side, (T, 1)), np.tile(front, (T, 1)), up
        else:
            center, long_ax, across, normal = board_frames(P, L, f.names, f.lm_names)
            head_fwd = Rw[:, f.names.index('head')] @ np.array([0, 0, 1.0], np.float32)
            C, Rcam, up, info = follow_cameras(center, long_ax, head_fwd, self.fps, c['dist'], c['cam_h'], c['look_h'],
                                               c['sigma_sec'], c['view'], c['lead'], c['level'])
        self.focal_v = c['px_per_m'] * info['eff_dist']
        tgt = center + c['look_h'] * up
        z = gauss_t(tgt[:, 2], c['sigma_depth'], trend=True)
        uv = np.stack([tgt[:, 0] / tgt[:, 2] * focal + cen[0], tgt[:, 1] / tgt[:, 2] * focal + cen[1]], -1)
        uv = gauss_t(uv, c['sigma_center'], trend=True)
        scale = c['px_per_m'] * z / focal
        V = f.vertices(identity, rotations, translation)
        self.seg = dict(V=V, C=C, Rcam=Rcam, uv=uv, scale=scale, bc=center, bl=long_ax, ba=across, bn=normal,
                        focal=float(focal), cen=(float(cen[0]), float(cen[1])))
        info.update(depth_m=[float(tgt[:, 2].min()), float(tgt[:, 2].max())], zoom=[float(scale.min()), float(scale.max())],
                    focal_virtual=float(self.focal_v))
        return info

    @torch.no_grad()
    def frame(self, ft, k=None):
        """ft：原片這一格 (H,W,3) uint8 torch。k：這格在目前這一段裡的序號；None＝這格沒有人體資料。"""
        dev, Wp, Hp = self.dev, self.Wp, self.Hp
        if k is None:
            s = min(Wp / self.Wd, Hp / self.Hd)
            left = crop_locked(ft, self.Wd / 2.0, self.Hd / 2.0, s, Wp, Hp)
            right = self.bg.clone()
        else:
            sg = self.seg
            left = crop_locked(ft, float(sg['uv'][k, 0]), float(sg['uv'][k, 1]), float(sg['scale'][k]), Wp, Hp)
            V = sg['V'][k]
            if self.board_v is not None:
                b = self.board_v
                Bw = sg['bc'][k] + b[:, :1] * sg['bl'][k] + b[:, 1:2] * sg['ba'][k] + b[:, 2:3] * sg['bn'][k]
                V = np.concatenate([V, Bw])
            Vc = (torch.as_tensor(V, dtype=torch.float32, device=dev) - torch.as_tensor(sg['C'][k], device=dev)) @ torch.as_tensor(sg['Rcam'][k], device=dev).T
            rgb, al = self.raster.render(Vc, self.faces, self.focal_v, Wp / 2.0, Hp / 2.0, Wp, Hp, vcolors=self.vcol)
            a = al[..., None]
            right = self.bg * (1 - a) + rgb * a
        left = paste_label(left, self.labels.get('left'), 24, 24)
        right = paste_label(right, self.labels.get('right'), 24, 24)
        right = paste_label(right, self.labels.get('note'), 24, Hp - 24 - (self.labels['note'].shape[0] if 'note' in self.labels else 0))
        out = torch.cat([left, right], 1)
        out[:, Wp - 1:Wp + 1] = 0.12
        return (out.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8)


    @torch.no_grad()
    def overlay(self, ft, k, opacity=0.6):
        """檢查用：把這一格的人體用原鏡頭畫回原片上。回傳 (H,W,3) uint8。要先把 prepare 時的 focal、cen 存起來。"""
        sg = self.seg
        V = torch.as_tensor(sg['V'][k], dtype=torch.float32, device=self.dev)
        rgb, al = self.raster.render(V, self.body_faces, sg['focal'], sg['cen'][0], sg['cen'][1], self.Wd, self.Hd,
                                     vcolors=self.vcol[:self.nV])
        return self.raster.composite(ft, rgb, al, opacity)

