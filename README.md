# pcd2pgm

PCD から、Nav2 の map_server / costmap (static_layer) で読める 3 値の PGM と YAML を作る。
通れない所は、格子ごとの高さの差 (高低差) で決める。
ROS には依存しない (Python 3 + numpy。確認用 PNG のみ Pillow)。`COLCON_IGNORE` で colcon の対象から外している。

参考: 井上, 上田, 林原「高低差格子地図を用いた移動ロボットの自己位置推定」(2016)。
格子ごとに、中の点の高さの最大値と最小値の差 (高低差) を求める。地面抽出はしない。
地面を抽出する方式の以前の pcd2pgm (ROS 2 パッケージ) は [TakumiIshiguro/pcd2pgm_old](https://github.com/TakumiIshiguro/pcd2pgm_old) にある。

## 使い方

```bash
python3 pcd2pgm.py input.pcd -o ~/map/elevation/map/map
```

点の少ない (間引いた) 地図では、`--threshold 0.15 --min-high-points 3` を推奨する。

```bash
python3 pcd2pgm.py input.pcd -o ~/map/elevation/map/map --threshold 0.15 --min-high-points 3
```

- 地図の地面の点は高さが数 cm〜10 cm ほどばらつく。点が少ないと 1〜2 点が浮くだけで高低差が 0.10 m を超え、
  さらに `--window` で周りの格子に広がるため、通れる場所に 0.3 m 角の黒い点が散らばる。
- `--min-high-points 3` で、浮いた点が窓に 3 点以上ある格子だけを黒にする。建物・柱・縁石は残る。
  ただし、点の少ない場所の低い段差 (浮いた点が 1〜2 点しかないもの) は消えることがある。
- tsukuba2026 の経路上の黒の割合: 既定 20.5% → 推奨値 5.0%。
- `_diff.png` / `_diff.npy` は高低差そのもの (`--min-high-points` を反映しない)。

| 出力 | 内容 |
|---|---|
| `<output>.pgm` / `.yaml` | 3 値の地図 (`mode: trinary`)。高低差 >= `--threshold`: 黒 (0) / 未満: 白 (254) / 点がない: 灰 (205) |
| `<output>_diff.png` | 確認用。高低差の色分け (赤 0 m → 黄 → 緑 → 青 `--diff-max`)。点がない格子は濃い灰 |
| `<output>_diff.npy` | 高低差 [m] (float32、点がない格子は NaN)。PGM と同じ向き (行 0 が y の最大側) |

## オプション

| オプション | 既定 | 内容 |
|---|---|---|
| `--resolution` | 0.10 | 格子の大きさ [m] |
| `--threshold` | 0.10 | 通れない扱いにする高低差 [m] |
| `--height-cap` | 1.8 | 格子 (窓) の最小値からこの高さ [m] までの点だけで最大値を取る。頭上の枝・屋根を除く |
| `--window` | 0.1 | 周りこの距離 [m] までの格子もまとめて最大・最小を取る。間引いた地図で穴をなくす。0 で論文どおり格子ごと |
| `--min-points` | 1 | 点がこの数より少ない格子 (窓) は「点がない」扱い |
| `--min-high-points` | 1 | 「窓の最小値 + `--threshold`」以上 (`--height-cap` まで) の点が窓の中にこの数以上ある格子だけを黒にする。1 で使わない |
| `--z-min` / `--z-max` | なし | この範囲外の高さの点を捨てる |
| `--margin` | 0 | 点の範囲の周りに足す余白 [m] |
| `--unknown` | unknown | 点がない格子: `unknown` (灰) / `free` (白) / `occupied` (黒) |
| `--diff-max` | 1.5 | 確認用 PNG の色の上限 [m] |
| `--no-png` | | 確認用 PNG を書き出さない |

対応する PCD: `DATA ascii` / `binary` / `binary_compressed` (x, y, z 以外の列は読み飛ばす)。

## パラメータの調整 (pcd2pgm_tune.py)

地図全体を 1 枚で見ながらスライダーでパラメータを変え、結果を確認する (matplotlib)。

```bash
python3 pcd2pgm_tune.py input.pcd [--waypoints wp.yaml] [--output out/map] [--center X Y] [--size 40]
```

- 今の値で作った地図全体 (黒 / 白 / 灰) を表示する。ホイールで拡大縮小 (カーソルの位置を中心に)、左ボタンかホイールクリック (中ボタン) の
  ドラッグで移動、ダブルクリックで全体の表示に戻る。拡大すると格子 1 つずつまで見え、縮小したときはまとめた格子の平均の濃さで描く
- `--center` / `--size` を渡すと、最初にその範囲 (既定 40 m 四方) を拡大して表示する
- スライダー: `threshold` / `min-high-points` / `height-cap` / `window`。離すと地図全体を作り直す
  (動かしている間はスライダーだけを描き直す)
  (tsukuba2026 で threshold だけ: 0.1 s、min-high-points 2 以上: 4 s、height-cap / window を変えたとき: 3〜6 s)
- `--waypoints` を渡すと経路 (赤) を重ねる (`waypoints: [{x, y}, ...]` の yaml)
- resolution: 格子の大きさ [m] (既定 0.1、`--resolution` で初期値を変えられる)。入力して Enter で地図全体を作り直す
- 保存先: 「全体を保存」の書き出し先 (拡張子なしのパス。既定 `~/map/elevation/<PCD の名前>/<PCD の名前>`、`--output` で初期値を変えられる)
- 入力欄では Ctrl+A かダブルクリックで全部を選べる (背景が水色になる)。そのまま打つと全部が置き換わり、BackSpace / Delete で全部消える
- 「全体を保存」: 今の値で `pcd2pgm.py` を実行し、`<保存先>.pgm` / `.yaml` (と `_diff.png` / `_diff.npy`) を書き出す。
  同じ名前のファイルがあるときは、もう一度押すと上書きする
