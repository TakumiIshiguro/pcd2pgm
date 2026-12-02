#!/usr/bin/env python3
"""pcd2pgm.py のパラメータを、地図全体を見ながら調整するツール (matplotlib)。

地図: 今のパラメータで作った地図全体 (黒: 通れない / 白: 通れる / 灰: 点がない) を 1 枚で表示する。
     ホイールで拡大縮小 (カーソルの位置を中心に)、左ボタンかホイールクリック (中ボタン) のドラッグで移動、
     ダブルクリックで全体の表示に戻る。
     拡大すると格子 (--resolution) 1 つずつまで見える。縮小したときは、まとめた格子の平均の濃さで描く (細い段差は灰色)。
     --waypoints を渡すと経路 (赤) を重ねる。
スライダー: 動かして離すと地図全体を作り直す (数秒)。動かしている間はスライダーだけを描き直す。高低差の計算は height-cap と window だけで決まるので、
     threshold と min-high-points だけを変えたときはその分速い。
入力欄: resolution [m] (Enter で地図全体を作り直す)、保存先 (拡張子なしのパス)。Ctrl+A かダブルクリックで全部を選び、打つと置き換わる。
ボタン: 「全体を保存」で、今の値の地図全体を <保存先>.pgm / .yaml に書き出す (pcd2pgm.py を実行)。
       同じ名前のファイルがあるときは、もう一度押すと上書きする。

使い方: python3 pcd2pgm_tune.py input.pcd [--waypoints wp.yaml] [--output out/map] [--center x y] [--size 40]
       (--output の既定: ~/map/elevation/<PCD の名前>/<PCD の名前>)
       (--center / --size を渡すと、最初にその範囲を拡大して表示する)
必要なもの: numpy, matplotlib (--waypoints を使うときは PyYAML)
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np

from pcd2pgm import elevation_grid, high_point_count, read_pcd_xyz

HERE = os.path.dirname(os.path.abspath(__file__))


def load_waypoints(path):
    import yaml
    wps = yaml.safe_load(open(path))['waypoints']
    return np.array([[w['x'], w['y']] for w in wps])


def pool_mean(img, f, fill):
    """f x f の格子をまとめて平均の濃さにする (端は fill で埋める)"""
    if f == 1:
        return img
    h, w = img.shape
    p = np.full(((h + f - 1) // f * f, (w + f - 1) // f * f), fill, dtype=np.float32)
    p[:h, :w] = img
    return p.reshape(p.shape[0] // f, f, p.shape[1] // f, f).mean(axis=(1, 3))


def selectable_textbox():
    """Ctrl+A かダブルクリックで全部を選べる TextBox を返す (matplotlib の TextBox は文字を選べないため)。
    選んでいる間は背景を水色にし、文字を打つと全部をその文字に、BackSpace / Delete で全部を消す。"""
    from matplotlib.widgets import TextBox

    class SelectableTextBox(TextBox):
        selected = False

        def _select(self, on):
            self.selected = on
            self.text_disp.set_bbox(dict(facecolor='lightskyblue', edgecolor='none', pad=1) if on else None)

        def _keypress(self, event):
            if self.ignore(event) or not self.capturekeystrokes or event.key is None:
                return super()._keypress(event)
            if event.key == 'ctrl+a':
                self._select(True)
                self.cursor_index = len(self.text)
                self._rendercursor()
                return
            if self.selected:
                self._select(False)
                if len(event.key) == 1 or event.key in ('backspace', 'delete'):
                    new = event.key if len(event.key) == 1 else ''
                    self.text_disp.set_text(new)
                    self.cursor_index = len(new)
                    self._rendercursor()
                    if self.eventson:
                        self._observers.process('change', self.text)
                    return
            return super()._keypress(event)

        def _click(self, event):
            if self.selected:
                self._select(False)
            super()._click(event)
            if event.dblclick and event.inaxes is self.ax and self.capturekeystrokes:   # ダブルクリックで全部を選ぶ
                self._select(True)
                self.cursor_index = len(self.text)
                self._rendercursor()

    return SelectableTextBox


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pcd', help='入力の PCD')
    ap.add_argument('--waypoints', default=None, help='重ねて描く経路の yaml (waypoints: [{x, y}, ...])')
    ap.add_argument('--output', '-o', default=None,
                    help='保存先の初期値 (拡張子なし。既定: ~/map/elevation/<PCD の名前>/<PCD の名前>)')
    ap.add_argument('--center', type=float, nargs=2, default=None, metavar=('X', 'Y'),
                    help='最初に拡大して表示する場所 [m] (既定: 地図の全体を表示)')
    ap.add_argument('--size', type=float, default=None,
                    help='最初に拡大して表示する範囲の一辺 [m] (--center を渡したときの既定 40)')
    ap.add_argument('--resolution', type=float, default=0.10, help='格子の大きさ [m] の初期値 (既定 0.10)')
    ap.add_argument('--threshold', type=float, default=0.10, help='スライダーの初期値 (既定 0.10)')
    ap.add_argument('--min-high-points', type=int, default=1, help='スライダーの初期値 (既定 1)')
    ap.add_argument('--height-cap', type=float, default=1.8, help='スライダーの初期値 (既定 1.8)')
    ap.add_argument('--window', type=float, default=0.1, help='スライダーの初期値 (既定 0.1)')
    a = ap.parse_args()

    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.transforms import Bbox
    from matplotlib.widgets import Button, Slider
    TextBox = selectable_textbox()
    # 日本語の表示用 (見つからなければ既定のフォント)
    for f in ('Noto Sans CJK JP', 'IPAexGothic', 'TakaoGothic'):
        if any(e.name == f for e in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = f
            break

    xyz = read_pcd_xyz(a.pcd)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    print('loaded %d points' % len(xyz), flush=True)
    wp = load_waypoints(a.waypoints) if a.waypoints else None
    want = {'res': a.resolution}       # 入力欄の resolution (作り直すと st['res'] になる)
    stem = os.path.splitext(os.path.basename(a.pcd))[0]
    out = os.path.expanduser(a.output) if a.output else os.path.join('~/map/elevation', stem, stem)

    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0.04, 0.25, 0.94, 0.69])
    s_th = Slider(fig.add_axes([0.12, 0.17, 0.5, 0.03]), 'threshold [m]', 0.02, 0.50, valinit=a.threshold, valstep=0.01)
    s_n = Slider(fig.add_axes([0.12, 0.12, 0.5, 0.03]), 'min-high-points', 1, 10, valinit=a.min_high_points, valstep=1)
    s_cap = Slider(fig.add_axes([0.12, 0.07, 0.5, 0.03]), 'height-cap [m]', 0.3, 3.0, valinit=a.height_cap, valstep=0.1)
    s_win = Slider(fig.add_axes([0.12, 0.02, 0.5, 0.03]), 'window [m]', 0.0, 0.5, valinit=a.window,
                   valstep=a.resolution)
    t_res = TextBox(fig.add_axes([0.73, 0.15, 0.08, 0.035]), 'resolution [m] ', initial='%g' % a.resolution)
    t_out = TextBox(fig.add_axes([0.73, 0.09, 0.25, 0.035]), '保存先 ', initial=out)
    for box in (t_res, t_out):
        box.text_disp.set_clip_on(True)                   # 長いパスが欄の外にはみ出さないようにする
    fig.text(0.73, 0.065, '拡張子なし (<保存先>.pgm / .yaml)。Ctrl+A かダブルクリックで全部を選ぶ', fontsize=8, color='gray')
    b_save = Button(fig.add_axes([0.73, 0.01, 0.25, 0.045]), '全体を保存')
    status = fig.text(0.04, 0.215, '', fontsize=10, color='darkred')   # 保存の結果などのお知らせ
    title = fig.text(0.51, 0.995, '', ha='center', va='top', fontsize=10)   # 地図の枠の外 (地図と一緒に描き直さない)

    def params():
        return dict(threshold=round(float(s_th.val), 3), min_high_points=int(s_n.val),
                    height_cap=round(float(s_cap.val), 2), window=round(float(s_win.val), 2))

    def key():
        return tuple(params().values()) + (want['res'],)

    # ---------------------------------------------------------------- 地図全体の計算
    st = {'grid_key': None, 'map_key': None}

    def compute():
        """今の値で地図全体 (occ: 黒、known: 点がある) を作る。高低差は height-cap / window が同じなら使い回す"""
        p = params()
        res = want['res']
        k = int(round(p['window'] / res))
        t0 = time.time()
        if st['grid_key'] != (res, p['height_cap'], k):
            st['diff'], count, st['origin'], st['size'] = elevation_grid(xyz, res, p['height_cap'], 0.0, k)
            st['known'] = count >= 1
            st['grid_key'] = (res, p['height_cap'], k)
            st['res'] = res
        occ = st['known'] & (st['diff'] >= p['threshold'])
        if p['min_high_points'] > 1:
            hp = high_point_count(xyz, res, st['origin'], st['size'], k, p['threshold'], p['height_cap'], occ)
            occ &= hp >= p['min_high_points']
        st['occ'] = occ
        st['map_key'] = key()
        st['ratio'] = occ.sum() / max(st['known'].sum(), 1)
        # 表示用の画像と、縮小した画像 (1/2, 1/4, ...: 平均の濃さ)。拡大縮小のときは切り出すだけにする
        img = np.full(occ.shape, 205, dtype=np.uint8)
        img[st['known']] = 254
        img[occ] = 0
        pyr = [img]
        while max(pyr[-1].shape) > 256:
            pyr.append(np.rint(pool_mean(pyr[-1], 2, 205)).astype(np.uint8))
        st['pyr'] = pyr
        st['time'] = time.time() - t0

    # ---------------------------------------------------------------- 表示
    compute()

    def full_view():
        (ox, oy), (w, h), res = st['origin'], st['size'], st['res']
        return ox, ox + w * res, oy, oy + h * res

    full = full_view()
    image = ax.imshow(np.zeros((1, 1)), cmap='gray', vmin=0, vmax=255, interpolation='nearest',
                      extent=full, zorder=0)
    if wp is not None:
        ax.plot(wp[:, 0], wp[:, 1], 'r-', lw=0.8, zorder=2)
    ax.set_autoscale_on(False)
    ax.set_aspect('equal')
    ax.set_xlim(full[0], full[1])
    ax.set_ylim(full[2], full[3])
    if a.center is not None or a.size is not None:
        size = a.size or 40.0
        cx, cy = a.center if a.center is not None else ((full[0] + full[1]) / 2, (full[2] + full[3]) / 2)
        ax.set_xlim(cx - size / 2, cx + size / 2)
        ax.set_ylim(cy - size / 2, cy + size / 2)

    def render(expand=0.0, draw=True):
        """見えている範囲 (expand: 左右上下に画面の何倍を足すか) を、画面の点の細かさに近い縮小画像から切り出して描く"""
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        (ox, oy), (w, h), res = st['origin'], st['size'], st['res']
        bb = ax.get_window_extent()
        f = max((x1 - x0) / res / max(bb.width, 1), (y1 - y0) / res / max(bb.height, 1))   # 画面の 1 点あたりの格子
        x0, x1 = x0 - (x1 - x0) * expand, x1 + (x1 - x0) * expand
        y0, y1 = y0 - (y1 - y0) * expand, y1 + (y1 - y0) * expand
        c0 = int(np.clip(np.floor((x0 - ox) / res), 0, w))
        c1 = int(np.clip(np.ceil((x1 - ox) / res), 0, w))
        r0 = int(np.clip(np.floor((oy + h * res - y1) / res), 0, h))   # 行 0 が y の最大側
        r1 = int(np.clip(np.ceil((oy + h * res - y0) / res), 0, h))
        if c1 <= c0 or r1 <= r0:
            image.set_visible(False)
        else:
            lv = min(len(st['pyr']) - 1, int(np.ceil(np.log2(f))) if f > 1 else 0)   # 2**lv >= f: 画面より大きくしない
            F = 2 ** lv
            img = st['pyr'][lv]
            rr0, rr1 = r0 // F, min(-(-r1 // F), img.shape[0])
            cc0, cc1 = c0 // F, min(-(-c1 // F), img.shape[1])
            image.set_data(img[rr0:rr1, cc0:cc1])
            image.set_extent((ox + cc0 * F * res, ox + cc1 * F * res, oy + (h - rr1 * F) * res, oy + (h - rr0 * F) * res))
            image.set_visible(True)
        if draw:
            fig.canvas.draw_idle()

    def update_title(pending=False, note=''):
        p = params()
        s = ('resolution %g m, threshold %.2f m, min-high-points %d, height-cap %.1f m, window %.1f m   '
             '黒 %.1f%% (点がある所のうち)  計算 %.1f s'
             % (st['res'], p['threshold'], p['min_high_points'], p['height_cap'], p['window'], 100 * st['ratio'],
                st['time']))
        if pending:
            s += '   [スライダーを離すと作り直す]'
        status.set_text(note)
        title.set_text(s + '\nホイール: 拡大縮小 / 左ドラッグ・ホイールクリックのドラッグ: 移動 / ダブルクリック: 全体')

    update_title()

    # ---------------------------------------------------------------- 操作
    pan = {}

    def set_view(x0, x1, y0, y1):
        full = full_view()
        if x1 - x0 >= full[1] - full[0] and y1 - y0 >= full[3] - full[2]:
            x0, x1, y0, y1 = full          # 全体より小さくはしない
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        if fast_ok():
            render(draw=False)
            draw_map()
            resync.stop()
            resync.start()           # 回し終えたら画面全体を 1 回描き直してそろえる
        else:
            render()

    def toolbar_active():
        tb = getattr(fig.canvas, 'toolbar', None) or getattr(getattr(fig.canvas, 'manager', None), 'toolbar', None)
        return bool(tb is not None and getattr(tb, 'mode', ''))

    def on_scroll(ev):
        if ev.inaxes is not ax or ev.xdata is None:
            return
        f = 1 / 1.25 if ev.button == 'up' else 1.25      # 上: 拡大、下: 縮小 (カーソルの位置を中心に)
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        set_view(ev.xdata - (ev.xdata - x0) * f, ev.xdata + (x1 - ev.xdata) * f,
                 ev.ydata - (ev.ydata - y0) * f, ev.ydata + (y1 - ev.ydata) * f)

    def on_press(ev):
        if ev.inaxes is not ax or ev.xdata is None or toolbar_active():
            return
        if ev.button == 1 and ev.dblclick:
            set_view(*full_view())
        elif ev.button in (1, 2):                       # 左ボタン・ホイールクリック (中ボタン) で移動
            pan['start'] = (ev.x, ev.y, ax.get_xlim(), ax.get_ylim())
            if fast_ok():
                render(expand=1.0, draw=False)        # 動かしても端が欠けないよう、周りの分も用意する
                draw_map()

    def on_motion(ev):
        if 'start' not in pan:
            return
        px, py, (x0, x1), (y0, y1) = pan['start']
        bb = ax.get_window_extent()                    # 画面の動き [px] を地図の [m] に直す
        dx, dy = (ev.x - px) * (x1 - x0) / bb.width, (ev.y - py) * (y1 - y0) / bb.height
        ax.set_xlim(x0 - dx, x1 - dx)
        ax.set_ylim(y0 - dy, y1 - dy)
        if fast_ok():
            draw_map()
        else:
            fig.canvas.draw_idle()

    # 拡大縮小・移動のときは地図の枠だけを描き直す (地図を除いた画面を取っておき、その上に地図を描いて画面に出す)
    def fast_ok():
        return blit['on'] and isinstance(fig.canvas, FigureCanvasAgg)

    def draw_map():
        if blit['noax'] is None:
            ax.set_visible(False)
            blit['skip'] = True
            FigureCanvasAgg.draw(fig.canvas)          # 画面には出さずに、地図を除いた画面を描く
            blit['skip'] = False
            ax.set_visible(True)
            blit['noax'] = fig.canvas.copy_from_bbox(fig.bbox)
        fig.canvas.restore_region(blit['noax'])
        fig.draw_artist(ax)
        draw_movers()
        W, _ = fig.canvas.get_width_height()
        fig.canvas.blit(Bbox.from_extents(0, max(ax.bbox.y0 - 40, 0), W, ax.bbox.y1 + 2))   # 地図と目盛りの範囲

    def on_release(ev):
        if ev.button in (1, 2) and 'start' in pan:
            pan.pop('start', None)
            render()
            return
        if ev.inaxes is not ax and st['map_key'] != key():   # スライダーを離したら作り直す
            rebuild()
        elif toolbar_active():                          # ツールバーで拡大・移動したとき
            render()

    # スライダーはつまみ・帯・値だけを描き直す (blit)。動かすたびに地図ごと描き直すと重いため
    sliders = (s_th, s_n, s_cap, s_win)
    blit = {'bg': None, 'noax': None, 'skip': False, 'on': bool(getattr(fig.canvas, 'supports_blit', False))}
    resync = fig.canvas.new_timer(interval=300)
    resync.single_shot = True
    resync.add_callback(lambda: fig.canvas.draw_idle())
    movers = []
    if blit['on']:
        for sl in sliders:
            sl.drawon = False
            for art in (sl.poly, sl._handle, sl.valtext):
                art.set_animated(True)
                movers.append(art)

    def draw_movers():
        for art in movers:
            fig.draw_artist(art)

    def on_draw(_):
        if blit['on'] and not blit['skip']:
            blit['noax'] = None       # 地図の外も変わったかもしれないので、次に地図だけ描くときに取り直す
            blit['bg'] = fig.canvas.copy_from_bbox(fig.bbox)   # スライダーの動く部分を除いた画面
            draw_movers()             # 画面に出すのは描き直した側 (ウィンドウ) がまとめて行う

    def on_slider(_):
        if blit['on'] and blit['bg'] is not None:
            fig.canvas.restore_region(blit['bg'])
            draw_movers()
            right = max(sl.ax.bbox.x1 for sl in sliders) + 80   # 値の表示の分
            top = max(sl.ax.bbox.y1 for sl in sliders) + 5
            fig.canvas.blit(Bbox.from_extents(0, 0, right, top))   # スライダーの範囲だけ画面に出す
        else:
            update_title(pending=True)
            fig.canvas.draw_idle()

    def rebuild():
        title.set_text('計算中...')
        fig.canvas.draw()
        compute()
        update_title()
        render()

    def on_res(text):
        try:
            v = float(text)
        except ValueError:
            v = -1.0
        if not 0.02 <= v <= 1.0:
            t_res.set_val('%g' % want['res'])
            update_title(note='[resolution は 0.02〜1.0 m]')
            fig.canvas.draw_idle()
            return
        if v != want['res']:
            want['res'] = v
            s_win.valstep = v                           # window は格子の整数倍
            rebuild()

    save = {'confirm': None}

    def save_path():
        path = os.path.expanduser(t_out.text.strip())
        root, ext = os.path.splitext(path)
        return root if ext in ('.pgm', '.yaml') else path     # 拡張子を付けて入力したときは外す

    def on_save(_):
        path = save_path()
        if not os.path.basename(path):
            update_title(note='[保存先のファイル名が空]')
            fig.canvas.draw_idle()
            return
        if os.path.exists(path + '.pgm') and save['confirm'] != (path, key()):
            save['confirm'] = (path, key())            # 同じ名前があるときは、もう一度押したら上書き
            update_title(note='[%s.pgm があります。もう一度押すと上書き]' % path)
            fig.canvas.draw_idle()
            return
        save['confirm'] = None
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        p = params()
        cmd = [sys.executable, os.path.join(HERE, 'pcd2pgm.py'), a.pcd, '-o', path,
               '--resolution', '%g' % st['res'], '--threshold', '%g' % p['threshold'],
               '--min-high-points', str(p['min_high_points']), '--height-cap', '%g' % p['height_cap'],
               '--window', '%g' % p['window']]
        print('saving: python3 ' + ' '.join(cmd[1:]), flush=True)
        ok = subprocess.run(cmd, check=False).returncode == 0
        update_title(note=('[保存した: %s.pgm / .yaml]' if ok else '[保存に失敗: %s (端末を確認)]') % path)
        fig.canvas.draw_idle()

    for s in sliders:
        s.on_changed(on_slider)
    fig.canvas.mpl_connect('draw_event', on_draw)
    t_res.on_submit(on_res)
    b_save.on_clicked(on_save)
    fig.canvas.mpl_connect('button_press_event', on_press)
    fig.canvas.mpl_connect('scroll_event', on_scroll)
    fig.canvas.mpl_connect('motion_notify_event', on_motion)
    fig.canvas.mpl_connect('button_release_event', on_release)
    fig.canvas.mpl_connect('resize_event', lambda _: render())
    fig._tune_widgets = (s_th, s_n, s_cap, s_win, t_res, t_out, b_save)   # ウィジェットが消されないよう参照を持つ
    render()
    plt.show()


if __name__ == '__main__':
    main()
