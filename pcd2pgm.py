#!/usr/bin/env python3
"""PCD から高低差格子地図を作り、Nav2 の map_server / costmap (static_layer) で読める PGM と YAML を書き出す。

参考: 井上, 上田, 林原「高低差格子地図を用いた移動ロボットの自己位置推定」(2016)
  格子ごとに、中に入った点の高さの最大値と最小値の差 (高低差) を記録する。地面抽出はしない。
  この実装では、頭上の物 (木の枝・屋根) で通れない扱いにならないよう、格子の最小値から
  --height-cap [m] までの点だけで最大値を取る。また、点の間隔が格子より粗い (間引いた) 地図でも
  穴があかないよう、周り --window [m] までの格子の点もまとめて最大・最小を取る (0 で論文どおり格子ごと)。
  点の少ない地図では地面の点の高さのばらつきで黒い点が散らばるので、--min-high-points N (N >= 2) で
  「窓の最小値 + --threshold」以上の点が窓の中に N 点以上ある格子だけを黒にできる (1 点だけ浮いた点を無視する)。

出力 (<output> は --output の値。例: out/tsukuba2026):
  <output>.pgm / <output>.yaml   3 値の地図 (mode: trinary)
                                 高低差 >= --threshold: 黒 (0, 通れない) / 未満: 白 (254) / 点がない: 灰 (205)
  <output>_diff.png              確認用の高低差の色分け画像 (0 - --diff-max [m]。点がない格子は濃い灰)
  <output>_diff.npy              高低差 [m] (float32、点がない格子は NaN)。PGM と同じ向き (行 0 が y の最大側)

使い方: python3 pcd2pgm.py input.pcd -o out/map [--resolution 0.1] [--threshold 0.10] ...
必要なもの: numpy (確認用 PNG のみ Pillow)
"""
import argparse
import os
import struct
import sys
import time

import numpy as np


# ---------------------------------------------------------------- PCD の読み込み
def lzf_decompress(src, out_len):
    """PCL の binary_compressed で使われる LZF の展開 (liblzf の lzf_decompress と同じ形式)。"""
    out = bytearray(out_len)
    ip = op = 0
    n = len(src)
    while ip < n:
        ctrl = src[ip]
        ip += 1
        if ctrl < 32:  # literal run: ctrl + 1 bytes
            ln = ctrl + 1
            out[op:op + ln] = src[ip:ip + ln]
            ip += ln
            op += ln
        else:  # back reference
            ln = ctrl >> 5
            ref = op - ((ctrl & 0x1f) << 8) - 1
            if ln == 7:
                ln += src[ip]
                ip += 1
            ref -= src[ip]
            ip += 1
            ln += 2
            if ref < 0:
                raise ValueError('invalid LZF data')
            if op - ref >= ln:  # 重なりがなければまとめてコピー
                out[op:op + ln] = out[ref:ref + ln]
                op += ln
            else:  # 重なりがある (繰り返しパターン) ときは 1 バイトずつ
                for _ in range(ln):
                    out[op] = out[ref]
                    op += 1
                    ref += 1
    if op != out_len:
        raise ValueError('LZF size mismatch: %d != %d' % (op, out_len))
    return bytes(out)


def read_pcd_xyz(path):
    """PCD (ascii / binary / binary_compressed) から x, y, z を float64 の (N, 3) で返す。"""
    with open(path, 'rb') as f:
        header = {}
        while True:
            line = f.readline()
            if not line:
                raise ValueError('PCD header has no DATA line')
            line = line.decode('ascii', 'replace').strip()
            if not line or line.startswith('#'):
                continue
            key, *vals = line.split()
            header[key.upper()] = vals
            if key.upper() == 'DATA':
                break
        body = f.read()
    fields = header['FIELDS']
    sizes = [int(v) for v in header['SIZE']]
    types = header['TYPE']
    counts = [int(v) for v in header.get('COUNT', ['1'] * len(fields))]
    npts = int(header['POINTS'][0])
    data = header['DATA'][0].lower()
    for k in ('x', 'y', 'z'):
        if k not in fields:
            raise ValueError('PCD has no field "%s"' % k)
    kind = {'F': 'f', 'I': 'i', 'U': 'u'}
    dtypes = [np.dtype('<%s%d' % (kind[t], s)) for t, s in zip(types, sizes)]

    if data == 'ascii':
        cols = []
        c = 0
        for name, cnt in zip(fields, counts):
            if name in ('x', 'y', 'z'):
                cols.append(c)
            c += cnt
        arr = np.loadtxt(body.decode('ascii').splitlines(), usecols=cols, ndmin=2, dtype=np.float64)
        return arr[:npts]
    if data == 'binary':
        # 同じ名前の列 (PCL の "_" の詰め物など) があっても読めるよう、x, y, z 以外は番号付きの名前にする
        names = [n if n in ('x', 'y', 'z') else 'f%d_%s' % (i, n) for i, n in enumerate(fields)]
        dt = np.dtype([(n, d, (cnt,) if cnt > 1 else ()) for n, d, cnt in zip(names, dtypes, counts)])
        rec = np.frombuffer(body, dtype=dt, count=npts)
        return np.stack([rec['x'], rec['y'], rec['z']], axis=1).astype(np.float64)
    if data == 'binary_compressed':
        comp, raw = struct.unpack('<II', body[:8])
        buf = lzf_decompress(body[8:8 + comp], raw)
        out = {}
        off = 0
        for name, d, cnt in zip(fields, dtypes, counts):  # 列ごと (SoA) に並んでいる
            nbytes = d.itemsize * cnt * npts
            if name in ('x', 'y', 'z'):
                out[name] = np.frombuffer(buf, dtype=d, count=npts * cnt, offset=off)[::cnt]
            off += nbytes
        return np.stack([out['x'], out['y'], out['z']], axis=1).astype(np.float64)
    raise ValueError('unsupported PCD DATA type: %s' % data)


# ---------------------------------------------------------------- 高低差格子地図
def window_filter(zmin, zmax, count, k, height_cap):
    """周り (2k+1) x (2k+1) 格子の点もまとめて 1 つの格子とみなす (点の間隔が格子より粗い地図用)。
    最小値は窓の中の最小値、最大値は窓の中で「窓の最小値 + height_cap」以下の値の最大値 (格子単位の近似)。"""
    h, w = zmin.shape
    pad = lambda a, v: np.pad(a, k, constant_values=v)
    pmin, pmax, pcnt = pad(zmin, np.inf), pad(zmax, -np.inf), pad(count, 0)
    shifts = [(dy, dx) for dy in range(2 * k + 1) for dx in range(2 * k + 1)]
    wmin = np.full((h, w), np.inf)
    wcnt = np.zeros((h, w), dtype=count.dtype)
    for dy, dx in shifts:
        np.minimum(wmin, pmin[dy:dy + h, dx:dx + w], out=wmin)
        wcnt += pcnt[dy:dy + h, dx:dx + w]
    cap = wmin + height_cap
    wmax = np.full((h, w), -np.inf)
    for dy, dx in shifts:
        smin, smax = pmin[dy:dy + h, dx:dx + w], pmax[dy:dy + h, dx:dx + w]
        # 格子の最大値が上限を超えていれば (頭上の物)、その格子は最小値だけを使う
        v = np.where(smax <= cap, smax, np.where(smin <= cap, smin, -np.inf))
        np.maximum(wmax, v, out=wmax)
    return wmin, wmax, wcnt


def elevation_grid(xyz, resolution, height_cap, margin, window_cells=0):
    """格子ごとの (高低差, 点の数) と、地図の原点・大きさを返す。高低差は点がない格子で NaN。"""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    min_x, min_y = x.min() - margin, y.min() - margin
    width = int(np.floor((x.max() + margin - min_x) / resolution)) + 1
    height = int(np.floor((y.max() + margin - min_y) / resolution)) + 1
    ix = np.floor((x - min_x) / resolution).astype(np.int64)
    iy = np.floor((y - min_y) / resolution).astype(np.int64)
    idx = iy * width + ix
    ncell = width * height
    count = np.bincount(idx, minlength=ncell)
    zmin = np.full(ncell, np.inf, dtype=np.float64)
    np.minimum.at(zmin, idx, z)
    # 格子の最小値から height_cap までの点だけで最大値を取る (頭上の枝・屋根を除く)
    keep = z <= zmin[idx] + height_cap
    zmax = np.full(ncell, -np.inf, dtype=np.float64)
    np.maximum.at(zmax, idx[keep], z[keep])
    zmin, zmax, count = zmin.reshape(height, width), zmax.reshape(height, width), count.reshape(height, width)
    if window_cells > 0:
        zmin, zmax, count = window_filter(zmin, zmax, count, window_cells, height_cap)
    diff = np.where(count > 0, zmax - zmin, np.nan).astype(np.float32)
    # 行 0 が y の最大側 (画像の上) になるよう上下を反転する
    return diff[::-1], count[::-1], (min_x, min_y), (width, height)


def high_point_count(xyz, resolution, origin, size, window_cells, threshold, height_cap, cand):
    """候補の格子 cand (bool、diff と同じ向き) ごとに、窓の中の点のうち高さが
    [窓の最小値 + threshold, 窓の最小値 + height_cap] に入る点の数を返す (候補以外は 0)。"""
    width, height = size
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    cell = (np.floor((y - origin[1]) / resolution).astype(np.int64) * width
            + np.floor((x - origin[0]) / resolution).astype(np.int64))
    order = np.lexsort((z, cell))          # 格子ごと、その中は高さの順
    cs, zs = cell[order], z[order]
    starts = np.r_[0, np.nonzero(np.diff(cs))[0] + 1]
    zmin = np.full(width * height, np.inf)
    zmin[cs[starts]] = zs[starts]
    zmin = zmin.reshape(height, width)
    k = window_cells
    pmin = np.pad(zmin, k, constant_values=np.inf)
    wmin = np.full((height, width), np.inf)
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            np.minimum(wmin, pmin[dy:dy + height, dx:dx + width], out=wmin)
    # (格子番号, 高さ) を 1 つの数にして searchsorted で数える
    z0 = zs.min()
    span = zs.max() - z0 + height_cap + 1.0
    keys = cs * span + (zs - z0)
    cy, cx = np.nonzero(cand[::-1])        # 行 0 が y の最小側の向きで計算する
    lo = wmin[cy, cx] + threshold - z0
    hi = wmin[cy, cx] + height_cap - z0
    n = np.zeros(len(cy), dtype=np.int64)
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            sy, sx = cy + dy, cx + dx
            ok = (sy >= 0) & (sy < height) & (sx >= 0) & (sx < width)
            base = (sy[ok] * width + sx[ok]) * span
            n[ok] += (np.searchsorted(keys, base + hi[ok], side='right')
                      - np.searchsorted(keys, base + lo[ok], side='left'))
    out = np.zeros((height, width), dtype=np.int64)
    out[cy, cx] = n
    return out[::-1]


def write_pgm(path, img):
    h, w = img.shape
    with open(path, 'wb') as f:
        f.write(b'P5\n%d %d\n255\n' % (w, h))
        f.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())


def write_yaml(path, image_name, resolution, origin, comment_lines):
    with open(path, 'w') as f:
        for c in comment_lines:
            f.write('# %s\n' % c)
        f.write('image: %s\n' % image_name)
        f.write('mode: trinary\n')
        f.write('resolution: %g\n' % resolution)
        f.write('origin: [%.6f, %.6f, 0.0]\n' % origin)
        f.write('negate: 0\n')
        f.write('occupied_thresh: 0.65\n')
        f.write('free_thresh: 0.196\n')


def diff_color_png(path, diff, diff_max):
    """高低差の色分け (論文の図 6 に近い: 小さい=赤 → 黄 → 緑 → 大きい=青)。点がない格子は濃い灰。"""
    from PIL import Image
    t = np.clip(np.nan_to_num(diff, nan=0.0) / diff_max, 0.0, 1.0)
    stops = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    colors = np.array([[220, 30, 30], [240, 220, 30], [40, 190, 60], [40, 120, 230]], dtype=np.float64)
    rgb = np.stack([np.interp(t, stops, colors[:, c]) for c in range(3)], axis=-1).astype(np.uint8)
    rgb[np.isnan(diff)] = (40, 40, 40)
    Image.fromarray(rgb).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pcd', help='入力の PCD')
    ap.add_argument('-o', '--output', required=True, help='出力のパス (拡張子なし。例: out/map -> out/map.pgm)')
    ap.add_argument('--resolution', type=float, default=0.10, help='格子の大きさ [m] (既定 0.10)')
    ap.add_argument('--threshold', type=float, default=0.10, help='通れない扱いにする高低差 [m] (既定 0.10)')
    ap.add_argument('--height-cap', type=float, default=1.8,
                    help='格子の最小値からこの高さ [m] までの点だけを使う。頭上の物を除く (既定 1.8)')
    ap.add_argument('--window', type=float, default=0.1,
                    help='周りこの距離 [m] までの格子の点もまとめて高低差を取る。点の間隔が格子より粗い地図で、'
                         '点のない格子や 1 点だけの格子を埋める (既定 0.1 = 周り 1 格子。0 で使わない)')
    ap.add_argument('--min-points', type=int, default=1, help='この数より点が少ない格子は「点がない」扱い (既定 1)')
    ap.add_argument('--min-high-points', type=int, default=1,
                    help='「窓の最小値 + --threshold」以上の点が窓の中にこの数以上ある格子だけを黒にする。'
                         '点の少ない地図のノイズ (1 点だけ浮いた点) を除く。推奨 3 (既定 1 = 使わない)')
    ap.add_argument('--z-min', type=float, default=None, help='これより低い点を捨てる [m] (既定 なし)')
    ap.add_argument('--z-max', type=float, default=None, help='これより高い点を捨てる [m] (既定 なし)')
    ap.add_argument('--margin', type=float, default=0.0, help='点の範囲の周りに足す余白 [m] (既定 0)')
    ap.add_argument('--unknown', choices=['unknown', 'free', 'occupied'], default='unknown',
                    help='点がない格子の扱い (既定 unknown = 灰)')
    ap.add_argument('--diff-max', type=float, default=1.5, help='確認用 PNG の色の上限 [m] (既定 1.5)')
    ap.add_argument('--no-png', action='store_true', help='確認用 PNG を書き出さない')
    a = ap.parse_args()

    t0 = time.time()
    xyz = read_pcd_xyz(a.pcd)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if a.z_min is not None:
        xyz = xyz[xyz[:, 2] >= a.z_min]
    if a.z_max is not None:
        xyz = xyz[xyz[:, 2] <= a.z_max]
    if len(xyz) == 0:
        sys.exit('no points')
    print('loaded %d points (%.1f s)' % (len(xyz), time.time() - t0), flush=True)

    diff, count, origin, (w, h) = elevation_grid(xyz, a.resolution, a.height_cap, a.margin,
                                                  int(round(a.window / a.resolution)))
    known = count >= a.min_points
    diff[~known] = np.nan
    occ = known & (diff >= a.threshold)
    if a.min_high_points > 1:
        n_before = occ.sum()
        hp = high_point_count(xyz, a.resolution, origin, (w, h), int(round(a.window / a.resolution)),
                              a.threshold, a.height_cap, occ)
        occ &= hp >= a.min_high_points
        print('min_high_points %d: occupied %d -> %d cells (%.1f s)'
              % (a.min_high_points, n_before, occ.sum(), time.time() - t0), flush=True)
    img =np.full(diff.shape, {'unknown': 205, 'free': 254, 'occupied': 0}[a.unknown], dtype=np.uint8)
    img[known] = 254
    img[occ] = 0
    print('grid %d x %d (%.1f x %.1f m), known %d cells, occupied %d cells (%.1f s)'
          % (w, h, w * a.resolution, h * a.resolution, known.sum(), occ.sum(), time.time() - t0), flush=True)

    out_dir = os.path.dirname(os.path.abspath(a.output))
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(a.output)
    write_pgm(a.output + '.pgm', img)
    write_yaml(a.output + '.yaml', name + '.pgm', a.resolution, origin, [
        'elevation difference grid map from %s (pcd2pgm.py)' % os.path.basename(a.pcd),
        'resolution %g m, threshold %g m, height_cap %g m, window %g m, min_points %d, min_high_points %d, '
        'unknown cells: %s'
        % (a.resolution, a.threshold, a.height_cap, a.window, a.min_points, a.min_high_points, a.unknown)])
    np.save(a.output + '_diff.npy', diff)
    if not a.no_png:
        diff_color_png(a.output + '_diff.png', diff, a.diff_max)
    print('saved %s.{pgm,yaml}, %s_diff.npy%s (%.1f s)'
          % (a.output, a.output, '' if a.no_png else ', _diff.png', time.time() - t0))


if __name__ == '__main__':
    main()
