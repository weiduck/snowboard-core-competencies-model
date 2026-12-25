"""把 MHR70 的 3D 關鍵點（相機座標、公尺）擬合成 GNM Body 的參數。

輸入：每格 70 個關鍵點（SAM 3D Body 的 pred_keypoints_3d + pred_cam_t）。
輸出：GNM Body 的 identity（只動 61 個骨頭長度）、每格 64 個關節旋轉（bone-aligned 軸角）、根位移。
座標：直接在相機座標裡擬合（x 右、y 下、z 往前），根關節的旋轉吸收 GNM（Y 向上）到相機的轉換。

本檔在本機（CPU）和 Colab（GPU）都能跑；GNM 原始碼路徑由呼叫端加進 sys.path。
"""
from __future__ import annotations

import numpy as np
import torch

from gnm.shape import gnm_common, gnm_numpy, gnm_pytorch, gnm_utils

# ---- MHR70 關鍵點編號（讀自 sam_3d_body/metadata/mhr70.py）----
MHR = dict(
    nose=0, left_eye=1, right_eye=2, left_ear=3, right_ear=4,
    left_shoulder=5, right_shoulder=6, left_elbow=7, right_elbow=8,
    left_hip=9, right_hip=10, left_knee=11, right_knee=12,
    left_ankle=13, right_ankle=14,
    left_big_toe=15, left_small_toe=16, left_heel=17,
    right_big_toe=18, right_small_toe=19, right_heel=20,
    right_wrist=41, left_wrist=62,
    left_olecranon=63, right_olecranon=64,
    left_cubital_fossa=65, right_cubital_fossa=66,
    left_acromion=67, right_acromion=68, neck=69,
)
MHR_HAND_BASE = dict(right=21, left=42)          # 每隻手 20 點：拇指、食指、中指、無名指、小指
FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky']   # 每指順序：指尖、第一節、第二節、第三節


def load_gnm_numpy(npz_path: str | None = None):
    if npz_path:
        return gnm_numpy.GNM.from_custom_file(npz_path)
    return gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.BODY)


def pick_landmarks(g):
    """在 GNM 站姿上定出和 MHR70 對應的點。回傳 list[(mhr 編號, GNM 關節編號, 相對該關節的位移, 權重, 名稱)]。"""
    names = list(g.joint_names)
    par = list(g.joint_parent_indices)
    J = np.asarray(g.joint_positions_bind_pose(np.zeros(g.identity_dim, np.float32)))
    V = np.asarray(g())
    ji = names.index
    out = []

    def add(mhr_name, joint, point=None, w=1.0):
        j = ji(joint)
        off = np.zeros(3, np.float32) if point is None else (np.asarray(point, np.float32) - J[j])
        out.append((MHR[mhr_name], j, off, float(w), mhr_name))

    # 主要關節：直接對關節中心
    for s in ('left', 'right'):
        add(f'{s}_shoulder', f'{s}_arm', w=1.0)
        add(f'{s}_elbow', f'{s}_elbow', w=1.0)
        add(f'{s}_wrist', f'{s}_hand', w=1.0)
        add(f'{s}_hip', f'{s}_leg', w=1.0)
        add(f'{s}_knee', f'{s}_knee', w=1.0)
        add(f'{s}_ankle', f'{s}_foot', w=1.0)
        add(f'{s}_eye', f'{s}_eye', w=0.5)
    add('neck', 'neck', w=0.5)

    # 臉：鼻尖、耳朵
    nose = np.asarray(g.vertex_group_indices('nose_region'))
    add('nose', 'head', V[nose[np.argmax(V[nose, 2])]], w=0.5)
    ears = np.asarray(g.vertex_group_indices('ears'))
    for s, sign in (('left', 1.0), ('right', -1.0)):
        sel = ears[V[ears, 0] * sign > 0]
        add(f'{s}_ear', 'head', V[sel].mean(0), w=0.5)

    up = np.array([0, 1, 0], np.float32)
    for s, sign in (('left', 1.0), ('right', -1.0)):
        # 腳：大拇趾尖、小趾尖、腳跟
        a, t = J[ji(f'{s}_foot')], J[ji(f'{s}_toe_base')]
        f = (t - a) * np.array([1, 0, 1], np.float32)
        f /= np.linalg.norm(f)
        lat = np.cross(up, f)                      # 水平、垂直於腳的方向
        if lat[0] * sign < 0:
            lat = -lat                             # 指向身體外側
        foot = np.where((V[:, 0] * sign > 0) & (V[:, 1] < a[1] + 0.02)
                        & (np.linalg.norm((V - a)[:, [0, 2]], axis=1) < 0.30))[0]
        fp = (V[foot] - t) @ f
        lp = (V[foot] - t) @ lat
        heel_c = foot[V[foot, 1] < 0.05]
        heel = heel_c[np.argmin((V[heel_c] - t) @ f)]
        fore = fp > 0.02
        med = np.median(lp[fore])
        big_c = foot[fore & (lp <= med)]
        big = big_c[np.argmax((V[big_c] - t) @ f)]
        q = np.quantile(lp[fore], 0.85)
        small_c = foot[fore & (lp >= q)]
        small = small_c[np.argmax((V[small_c] - t) @ f)]
        add(f'{s}_big_toe', f'{s}_toe_base', V[big], w=0.7)
        add(f'{s}_small_toe', f'{s}_toe_base', V[small], w=0.7)
        add(f'{s}_heel', f'{s}_foot', V[heel], w=0.7)

        # 手肘：鷹嘴（肘尖）和肘窩。彎曲方向用數值法求：手肘繞本地 y 轉一點點，看手往哪動
        e, h, sh = ji(f'{s}_elbow'), ji(f'{s}_hand'), ji(f'{s}_arm')
        r = np.zeros((len(names), 3), np.float32)
        r[e, 1] = 0.2
        T = np.asarray(g.joint_transforms_world(joints=J, rotations=r, translation=np.zeros(3, np.float32)))
        fore_ax = (J[h] - J[e]) / np.linalg.norm(J[h] - J[e])
        d = T[h, :3, 3] - J[h]
        d = d - (d @ fore_ax) * fore_ax
        d /= np.linalg.norm(d)                     # 手肘前側（肘窩那面）的方向
        rel = V - J[e]
        near = np.where((V[:, 0] * sign > 0) & (np.linalg.norm(rel, axis=1) < 0.09)
                        & (np.abs(rel @ fore_ax) < 0.02))[0]
        add(f'{s}_cubital_fossa', f'{s}_arm', V[near[np.argmax(rel[near] @ d)]], w=0.3)
        add(f'{s}_olecranon', f'{s}_elbow', V[near[np.argmin(rel[near] @ d)]], w=0.3)

        # 肩峰：肩關節正上方的皮膚
        relh = (V - J[sh])[:, [0, 2]]
        top = np.where((np.linalg.norm(relh, axis=1) < 0.025) & (V[:, 1] > J[sh][1]))[0]
        add(f'{s}_acromion', f'{s}_shoulder', V[top[np.argmax(V[top, 1])]], w=0.3)

        # 手指：MHR 每指 [指尖, 第一節, 第二節, 第三節] 對 GNM 的 _4, _3, _2, _1
        base = MHR_HAND_BASE[s]
        for fi, fn in enumerate(FINGERS):
            for k in range(4):
                j = ji(f'{s}_hand_{fn}_{4 - k}')
                out.append((base + 4 * fi + k, j, np.zeros(3, np.float32), 0.3, f'{s}_{fn}_{4 - k}'))
    return out


def kabsch(A: torch.Tensor, Bt: torch.Tensor):
    """A (N,3) 站姿點、Bt (T,N,3) 目標點 → R (T,3,3)，使 R(A-a0) ≈ Bt-b0。"""
    a0 = A.mean(0)
    b0 = Bt.mean(1)
    H = torch.einsum('ni,tnj->tij', A - a0, Bt - b0[:, None])
    U, _, Vh = torch.linalg.svd(H)
    V = Vh.transpose(1, 2)
    d = torch.sign(torch.det(V @ U.transpose(1, 2)))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    return V @ D @ U.transpose(1, 2), a0, b0


def _gauss_t(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """沿第 0 維（時間）做高斯濾波，邊界用鏡射。"""
    if sigma <= 0 or x.shape[0] < 3:
        return x
    r = max(1, int(np.ceil(3 * sigma)))
    r = min(r, x.shape[0] - 1)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) / sigma) ** 2)
    k = k / k.sum()
    T = x.shape[0]
    flat = x.reshape(T, -1).t()[:, None, :]                      # (C,1,T)
    flat = torch.nn.functional.pad(flat, (r, r), mode='reflect')
    out = torch.nn.functional.conv1d(flat, k.view(1, 1, -1))
    return out[:, 0, :].t().reshape(x.shape)


def _project_so3(M: torch.Tensor) -> torch.Tensor:
    U, _, Vh = torch.linalg.svd(M)
    d = torch.sign(torch.det(U @ Vh))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    return U @ D @ Vh


class GnmFitter:
    def __init__(self, device='cpu', npz_path: str | None = None):
        g_np = load_gnm_numpy(npz_path)
        self.g_np = g_np
        self.device = torch.device(device)
        self.g = gnm_pytorch.GNM.from_gnm(g_np).to(self.device)
        self.names = list(g_np.joint_names)
        self.parents = [int(p) for p in g_np.joint_parent_indices]
        self.nj = len(self.names)
        f32 = dict(dtype=torch.float32, device=self.device)
        self.B = torch.as_tensor(np.asarray(g_np.bone_aligned_template_joint_orientations), **f32)
        idx = gnm_utils.region_to_component_indices_map(gnm_utils.BasisType.IDENTITY, g_np)
        self.skel_idx = torch.as_tensor(np.asarray(idx['skel']), dtype=torch.long, device=self.device)
        self.M = torch.as_tensor(np.asarray(g_np.skeletal_pca_mapping), **f32)
        self.identity_dim = int(g_np.identity_dim)
        self.triangles = np.asarray(g_np.triangles).astype(np.int64)

        lms = pick_landmarks(g_np)
        self.lm_names = [l[4] for l in lms]
        self.lm_mhr = torch.as_tensor([l[0] for l in lms], dtype=torch.long, device=self.device)
        self.lm_joint = torch.as_tensor([l[1] for l in lms], dtype=torch.long, device=self.device)
        self.lm_off = torch.as_tensor(np.stack([l[2] for l in lms]), **f32)
        self.lm_w = torch.as_tensor([l[3] for l in lms], **f32)
        self.lm_is_finger = torch.as_tensor(['_hand_' in self.names[l[1]] for l in lms],
                                            dtype=torch.bool, device=self.device)

        n = self.names.index
        self.torso_gnm = [n('left_leg'), n('right_leg'), n('left_arm'), n('right_arm'), n('neck')]
        self.torso_mhr = [MHR['left_hip'], MHR['right_hip'], MHR['left_shoulder'], MHR['right_shoulder'], MHR['neck']]

        # 各關節的正則化權重（bone-aligned 本地軸：z 是沿骨頭的扭轉，膝、肘的彎曲是 +y）
        reg = torch.full((self.nj, 3), 0.002, **f32)
        free = torch.ones((self.nj, 3), **f32)        # 0 = 這個自由度鎖住
        hinge_pos = torch.zeros(self.nj, **f32)       # 1 = 這個關節的 y 不該是負的
        for j, nm in enumerate(self.names):
            if nm.endswith('_eye'):
                free[j] = 0
            elif '_hand_' in nm:                      # 手指
                reg[j] = torch.tensor([0.02, 0.02, 0.2])
                if nm.endswith('_4'):
                    free[j] = 0                       # 指尖是末端，沒有東西可以對
            elif nm.endswith('_knee') or nm.endswith('_elbow'):
                reg[j] = torch.tensor([0.5, 0.0005, 0.05])
                hinge_pos[j] = 1
            elif nm.endswith('_shoulder'):            # 鎖骨
                reg[j] = torch.tensor([0.05, 0.05, 0.3])
            elif nm.endswith('_toe_base'):
                reg[j] = torch.tensor([0.05, 0.02, 0.3])
            elif nm.startswith('spine') or nm in ('neck', 'head'):
                reg[j] = torch.tensor([0.01, 0.01, 0.01])
            elif nm.endswith('_leg') or nm.endswith('_arm') or nm.endswith('_foot') or nm.endswith('_hand'):
                reg[j] = torch.tensor([0.002, 0.002, 0.01])
        reg[0] = 0.0                                  # 根關節不壓
        self.reg, self.free, self.hinge_pos = reg, free, hinge_pos
        self.is_finger_joint = torch.as_tensor(['_hand_' in nm for nm in self.names],
                                               dtype=torch.bool, device=self.device)

    # ---- 正向運動學 ----
    def identity_from_z(self, z):
        ident = torch.zeros(self.identity_dim, dtype=z.dtype, device=z.device)
        return ident.index_put((self.skel_idx,), z @ self.M)

    def fk(self, z, rot, root_R0, trans):
        """rot (T,J,3) bone-aligned 軸角；root_R0 (T,3,3) 先乘在根關節上；回傳 (世界旋轉 T,J,3,3、關節位置 T,J,3)。"""
        T = rot.shape[0]
        J = self.g.joint_positions_bind_pose(self.identity_from_z(z))
        Rl = gnm_common.axis_angle_to_rotation_matrix(rot * self.free)
        Rw = self.B @ Rl @ self.B.transpose(-1, -2)
        Rw = torch.cat([(root_R0 @ Rw[:, 0])[:, None], Rw[:, 1:]], 1)
        Tm = gnm_common.joint_transforms_world_from_rotation_matrices(
            joints=J[None].expand(T, -1, -1), rotation_matrices=Rw, translation=trans,
            joint_parent_indices=self.parents)
        return Tm[..., :3, :3], Tm[..., :3, 3]

    def landmarks(self, Rw, P):
        return torch.einsum('tlij,lj->tli', Rw[:, self.lm_joint], self.lm_off) + P[:, self.lm_joint]

    # ---- 擬合 ----
    def fit(self, K, K2d=None, focal=None, center=None,
            stages=((200, 0.05, False, False), (300, 0.02, True, False), (120, 0.004, True, True)),
            w2d=2.0, lam_pose=30.0, lam_root=1.0, lam_depth=30.0, lam_rot=0.3, w_shape=0.002,
            sigma_pose=1.5, sigma_root=1.0, sigma_xy=0.7, sigma_depth=4.0,
            z_init=None, fit_shape=True, log=print):
        """K (T,70,3) 相機座標的 3D 關鍵點；K2d (T,70,2) 像素；focal 像素；center (cx,cy)。

        stages：每階段 (步數, 學習率, 是否含手指, 是否加時間平滑項)。
        先逐格各自擬合（不加時間項，否則 Adam 會卡住），再對參數做時間濾波，最後用小學習率帶平滑項收尾。
        """
        dev = self.device
        K = torch.as_tensor(K, dtype=torch.float32, device=dev)
        T = K.shape[0]
        tgt = K[:, self.lm_mhr]
        use2d = K2d is not None and focal is not None
        if use2d:
            tgt2d = torch.as_tensor(K2d, dtype=torch.float32, device=dev)[:, self.lm_mhr]
            focal_t = torch.as_tensor(focal, dtype=torch.float32, device=dev).reshape(-1, 1, 1).expand(T, 1, 1)
            cen = torch.as_tensor(center, dtype=torch.float32, device=dev).reshape(1, 1, 2)

        with torch.no_grad():
            J0 = self.g.joint_positions_bind_pose(torch.zeros(self.identity_dim, device=dev))
            A = J0[self.torso_gnm]
            R0, a0, b0 = kabsch(A, K[:, self.torso_mhr])
            scale = ((K[:, self.torso_mhr] - b0[:, None]).norm(dim=-1).mean(1)
                     / (A - a0).norm(dim=-1).mean()).median()
            t0 = b0 - J0[0] - torch.einsum('tij,j->ti', R0, a0 - J0[0])

        rot = torch.zeros(T, self.nj, 3, device=dev, requires_grad=True)
        trans = t0.clone().requires_grad_(True)
        z = (torch.zeros(self.M.shape[0], device=dev) if z_init is None
             else torch.as_tensor(z_init, dtype=torch.float32, device=dev).clone())
        z.requires_grad_(fit_shape)
        wl = self.lm_w
        hist = {}

        def losses(fingers, smooth):
            Rw, P = self.fk(z, rot, R0, trans)
            L = self.landmarks(Rw, P)
            w = wl if fingers else wl * (~self.lm_is_finger)
            e3 = ((L - tgt) ** 2).sum(-1)
            out = {'3d': (w * e3).sum(1).mean()}
            if use2d:
                zc = L[..., 2:3].clamp(min=0.3)
                proj = L[..., :2] / zc * focal_t + cen
                e2 = (((proj - tgt2d) / focal_t * tgt[..., 2:3]) ** 2).sum(-1)   # 換算成被攝者距離上的公尺
                out['2d'] = w2d * (w * e2).sum(1).mean()
            r = rot[:, 1:] * self.free[1:]
            out['reg'] = (self.reg[1:] * r ** 2).sum((1, 2)).mean()
            out['hinge'] = 2.0 * (self.hinge_pos[1:] * torch.relu(-r[..., 1]) ** 2).sum(1).mean()
            if not fingers:
                out['fingers0'] = 1.0 * (rot[:, self.is_finger_joint] ** 2).sum((1, 2)).mean()
            out['shape'] = w_shape * (z ** 2).sum()
            if smooth and T >= 3:
                root = P[:, :1]
                rel = L - root
                acc = rel[2:] - 2 * rel[1:-1] + rel[:-2]
                out['sm_pose'] = lam_pose * (w * (acc ** 2).sum(-1)).sum(1).mean()
                ra = root[2:, 0] - 2 * root[1:-1, 0] + root[:-2, 0]
                out['sm_root'] = (lam_root * (ra[:, :2] ** 2).sum(-1) + lam_depth * ra[:, 2] ** 2).mean() * 10
                dR = Rw[1:] - Rw[:-1]
                ddR = dR[1:] - dR[:-1]
                out['sm_rot'] = lam_rot * (ddR ** 2).sum((1, 2, 3)).mean()
            return out, L

        filtered = False
        for si, (n_it, lr_s, fingers, smooth) in enumerate(stages):
            if smooth and not filtered and T >= 3:
                # 進入帶平滑項的階段前，先把逐格結果做時間濾波
                with torch.no_grad():
                    Rw, P = self.fk(z, rot, R0, trans)
                    Rl = gnm_common.axis_angle_to_rotation_matrix(rot * self.free)
                    Rl_f = _project_so3(_gauss_t(Rl, sigma_pose))
                    R_root = _project_so3(_gauss_t(Rw[:, 0], sigma_root))
                    new_rot = gnm_common.rotation_matrix_to_axis_angles(Rl_f)
                    new_rot[:, 0] = 0
                    root_pos = P[:, 0]
                    zs = _gauss_t(root_pos[:, 2:3], sigma_depth)
                    xy = _gauss_t(root_pos[:, :2] / root_pos[:, 2:3], sigma_xy) * zs    # 影像位置輕濾、深度重濾
                    Jz = self.g.joint_positions_bind_pose(self.identity_from_z(z))
                    new_trans = torch.cat([xy, zs], -1) - Jz[0]
                    R0 = R_root
                    rot.copy_(torch.nan_to_num(new_rot))
                    trans.copy_(new_trans)
                filtered = True
            if n_it <= 0:
                continue
            params = [rot, trans] + ([z] if (fit_shape and not smooth) else [])
            opt = torch.optim.Adam(params, lr=lr_s)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_it, eta_min=lr_s * 0.1)
            for it in range(n_it):
                opt.zero_grad()
                out, L = losses(fingers, smooth)
                loss = sum(out.values())
                loss.backward()
                opt.step()
                sched.step()
                if log and (it % 100 == 0 or it == n_it - 1):
                    log(f'  擬合 階段{si} 第{it:4d}步 總損失 {loss.item():.5f} '
                        + ' '.join(f'{k}={v.item():.5f}' for k, v in out.items()))
            hist[f'stage{si}'] = {k: float(v.detach()) for k, v in out.items()}

        with torch.no_grad():
            Rw, P = self.fk(z, rot, R0, trans)
            L = self.landmarks(Rw, P)
            err = (L - tgt).norm(dim=-1)                       # (T, L) 公尺
            body = ~self.lm_is_finger
            # 匯出成官方參數：根關節把 R0 併進去
            rot_out = (rot * self.free).detach().clone()
            aa_world = gnm_common.rotation_matrix_to_axis_angles(Rw[:, 0])
            rot_out[:, 0] = torch.einsum('nm,tn->tm', self.B[0], aa_world)   # r_bone = Bᵀ r_world
            ident = self.identity_from_z(z)
            # 用官方函式重算一次關節位置，確認和我的正向運動學一致
            Jb = self.g.joint_positions_bind_pose(ident)
            T_off = self.g.joint_transforms_world(joints=Jb[None].expand(T, -1, -1), rotations=rot_out,
                                                  translation=trans)
            check = (T_off[..., :3, 3] - P).abs().max().item()
            acc_mm = float('nan')
            if T >= 3:
                rel = L - P[:, :1]
                acc_mm = float((rel[2:] - 2 * rel[1:-1] + rel[:-2]).norm(dim=-1).mean() * 1000)
        res = dict(
            identity=ident.cpu().numpy(), z=z.detach().cpu().numpy(),
            rotations=rot_out.cpu().numpy(), translation=trans.detach().cpu().numpy(),
            landmarks=L.cpu().numpy(), joints=P.cpu().numpy(),
            err_body_mm=float(err[:, body].mean() * 1000), err_body_p95_mm=float(err[:, body].quantile(0.95) * 1000),
            err_finger_mm=float(err[:, ~body].mean() * 1000),
            err_per_landmark_mm={n: float(e * 1000) for n, e in zip(self.lm_names, err.mean(0).tolist())},
            err_per_frame_mm=(err[:, body].mean(1) * 1000).cpu().numpy(),
            jitter_mm=acc_mm, official_fk_max_diff=check, init_scale=float(scale), hist=hist,
        )
        return res

    @torch.no_grad()
    def vertices(self, identity, rotations, translation, chunk=32):
        """官方前向：回傳 (T,V,3) numpy。"""
        dev = self.device
        ident = torch.as_tensor(identity, dtype=torch.float32, device=dev)
        outs = []
        for i in range(0, len(rotations), chunk):
            r = torch.as_tensor(rotations[i:i + chunk], dtype=torch.float32, device=dev)
            t = torch.as_tensor(translation[i:i + chunk], dtype=torch.float32, device=dev)
            v = self.g(identity=ident[None].expand(len(r), -1), rotations=r, translation=t)
            outs.append(v.cpu().numpy())
        return np.concatenate(outs, 0)

    @torch.no_grad()
    def pose_world(self, identity, rotations, translation, chunk=256):
        """官方前向運動學：回傳 (關節世界旋轉 T,J,3,3、關節位置 T,J,3、對應點 T,L,3)，都是 numpy。"""
        dev = self.device
        ident = torch.as_tensor(identity, dtype=torch.float32, device=dev)
        Jb = self.g.joint_positions_bind_pose(ident)
        Rs, Ps, Ls = [], [], []
        for i in range(0, len(rotations), chunk):
            r = torch.as_tensor(rotations[i:i + chunk], dtype=torch.float32, device=dev)
            t = torch.as_tensor(translation[i:i + chunk], dtype=torch.float32, device=dev)
            Tm = self.g.joint_transforms_world(joints=Jb[None].expand(len(r), -1, -1), rotations=r, translation=t)
            Rw, P = Tm[..., :3, :3], Tm[..., :3, 3]
            Rs.append(Rw.cpu().numpy()); Ps.append(P.cpu().numpy()); Ls.append(self.landmarks(Rw, P).cpu().numpy())
        return np.concatenate(Rs, 0), np.concatenate(Ps, 0), np.concatenate(Ls, 0)
