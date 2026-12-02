# auroray

**A tiny label-free boundary filter that extracts representative boundaries from local boundary formation conditions without object categories or human annotations**
<img width="2372" height="1906" alt="result_003" src="https://github.com/user-attachments/assets/e893e309-eca5-4549-972d-802f18f9ccb0" /># Nano AI — auroray

Going against the trend toward massive ("macro") models, `auroray` is the first release in a line of **nano AI (ultra-compact 16×16×3 local patch filters)**. It builds on the hypothesis that cues for object shells appear in local visual changes—such as occlusion, shading, continuity, camouflage, and background assimilation—even without high-level semantic understanding or object category knowledge.

Trained purely on synthetic scenes, the compact network extracts representative outer boundaries of foreground objects of interest. We are exploring its balance of compactness, speed, and boundary extraction performance against classical edge detectors such as Canny and Sobel.

- ✋ **Human-labeled data**: 0 images (trained solely on procedurally generated synthetic scenes)
- 📦 **Model size**: **17,009 parameters** (predicts a 16×16 boundary map from a 16×16×3 HSV patch via 14-channel local features and a tiny 2D CNN)
- ⚡ **Execution Speed**: At 500px width, **7.98 ms avg (125.36 FPS) on CUDA** / **494.55 ms avg (2.02 FPS) on CPU** ($N=20$ benchmark)

---

## 📊 BSDS500 Evaluation Results (Auroray / Canny / Sobel)

Quantitative results on BSDS500 (`N=500`, tolerance `2px`, width `500px` fixed, no thinning, top-10 salient candidates):

| Method | P (Precision) | R (Recall) | EdgeF1 | ConnCov | LongIoU | TopKIoU | LongArc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Auroray** | **0.2814** | 0.8970 | **0.4105** | **0.6310** | **0.1727** | **0.2205** | 5942.8 |
| **Canny** | 0.1663 | **0.9179** | 0.2680 | 0.4790 | 0.0812 | 0.1391 | 2893.5 |
| **Sobel** | 0.2699 | 0.8332 | 0.3818 | 0.5068 | 0.1214 | 0.1841 | **6613.3** |

- **Overall performance**: Auroray outperforms Canny and Sobel on `EdgeF1` (0.4105), `P` (0.2814), `ConnCov` (0.6310), `LongIoU` (0.1727), and `TopKIoU` (0.2205).
- **Recall and total contour length**: Because it also picks up some boundaries beyond the primary target, contours tend to connect over longer spans, pushing `LongArc` well above Canny (2893.5). Still, it trails Canny on `R` (0.9179), which captures fine edges more broadly, and Sobel on `LongArc` (6613.3), which produces stronger gradient responses.
- **Cross-dataset check**: Generalization was also observed on BIPED (`N=250`: `EdgeF1` 0.7130, `ConnCov` 0.5189) and NYU-DEPTH (`N=1449`: `EdgeF1` 0.4158, `ConnCov` 0.6094) without real-image labels.

---

## 💡 Why (Nano AI & Local Boundary Learning)

Classical detectors like Canny and Sobel are fast and straightforward, yet they readily respond to fine textures and noise in grass, grain, or walls, making it hard to isolate representative foreground contours. Large learning-based detectors, on the other hand, require heavier models and costly real-world annotations.

`auroray` focuses learning not on semantic classes, but on **local formation conditions of a visible outer shell passing through the central 10×10 region**. Synthesizing training conditions without manual labels makes it easy to vary lighting, occlusion, and background assimilation, while the 17,009-parameter design runs at 125.36 FPS with GPU patch parallelization.

---

## 🎯 What It Does (Goals & Current Limitations)

1. **Representative boundary extraction without real labels**
   Extracts foreground contours while suppressing internal textures using local shell conditions learned in a synthetic space—without teaching object categories.
2. **"Representative object" definition & cutout concept**
   Here, a **representative object** refers to a relatively large foreground object in front (too large to fit inside 16×16). By prioritizing front-most outer shells under occlusion, the intent is to suppress background or behind-object lines along adjacent boundaries and produce boundary maps that could help cut out foreground objects in the future.
3. **Limitations & room for improvement**
   High-frequency textures, complex patterns, or strong lighting changes can still cause blurred or broken contours. Also, while adjacent boundaries are intended to favor the front-most shell, cases where lines appear on both sides have been observed—warranting further refinement of synthetic overlap/adjacency conditions and supervision design.
4. **Future directions**
   Beyond closed-region post-processing and factor-wise ablations, we plan to explore using extracted boundary features and extending toward trainable classification setups.

---

## 🧠 Core Concept (How It Works & Model Overview)

At its core, the model predicts a **16×16 (256-element) boundary probability map from a 16×16×3 HSV patch** and aggregates predictions across the image via sliding-window inference.

- **Center 10×10 condition**: Because tiny fragments grazing only the outer border are hard to distinguish from noise, outer-shell pixels ($\mathcal{S}_{\mathrm{fg}}$) of the primary target are supervised when the shell passes through the central 10×10 region.
- **Inference & aggregation**: Scans 16×16 patches with `stride=5` across the input image and combines overlapping predictions using a weighted sum (`weight=0.60`) of average and max maps, centered around the 10×10 core.
- **Training losses**: Combines center-weighted spatially modulated focal cross-entropy, Dice loss, boundary-presence loss, and a connectivity loss encouraging 1–2 px continuous strokes.

### Model Specifications

- **Input**: HSV 16×16×3 (`[0, 1]` normalized; 14-channel local features constructed internally)
- **Output**: `16×16` (256-element) boundary probability map
- **Parameters**: **17,009**

---

## 🧪 Training Data Generation

Synthetic scenes are built by layering background, distractor/occluding objects, and the primary target, applying lighting and degradations, and converting to HSV `[0, 1]`.

1. **Background**: Generates patterns such as solid colors, gradients, light sources, fluids, grass, and gravel.
2. **Objects & textures**: Uses geometric and organic shapes with solid, patterned, fur, rock, or plant-like textures.
3. **Primary target (representative object)**: Placed as a larger object near the front, defining its visible outer shell ($\mathcal{S}_{\mathrm{fg}}$) not occluded by later layers, with probabilistic color shifting toward the background for assimilation/camouflage.
4. **Lighting & degradation**: Adds diffuse light, specular highlights, and cast shadows, followed by degradations such as noise and dust.

---

## ⚙️ Architecture (Architecture & Main Components)

Built around synthetic scene generation and the compact boundary filter, alongside evaluation on BSDS500 / BIPED / NYU-DEPTH, speed benchmarking, and qualitative/failure visualization.

```text
[ Input Image ]
       │
       ├──▶ [ Auroray Filter (HSV 16x16x3 -> 16x16, 17,009 params) ]
       │      └─ stride=5 sliding window & aggregation (Avg+Max, weight=0.60)
       │
       ├──▶ [ Quantitative Evaluator ]
       │      └─ Computes P / R / EdgeF1 / ConnCov / LongIoU / TopKIoU / LongArc
       │
       ├──▶ [ Benchmark Runner ]
       │      └─ Measures CUDA / CPU latency, FPS, and inference/post-process split
       │
       └──▶ [ Visualization & UI ]
              └─ Comparison grids, patch I/O previews, and live overlay tool

```

### Main Roles

* **Synthetic scene & target builder**: Generates backgrounds, objects, primary targets, lighting, and degradations, and builds 16×16 target maps under the center 10×10 condition.
* **Auroray filter**: Performs patch boundary prediction and sliding-window aggregation using 14-channel local features and a 17,009-parameter 2D CNN.
* **Evaluation, benchmarking & visualization**: Computes benchmark metrics, measures CUDA/CPU runtime, and renders comparison figures and failure cases.

---

## 🚀 Usage

Configured via `app.toml` (paths for `dataset`, `log`, `space`, etc.).

### 1. Launch Command

```bash
auroray

```

### 2. Interactive Menu

```text
═════════════════════════════════════════════════════════════════
    V1 Filter Boundary System
═════════════════════════════════════════════════════════════════
 [ Operations ]
    [1] Train V1Filter (Edge Confidence)
    [t] Run BoundaryVisualizer
    [u] Launch V1Extractor UI
-----------------------------------------------------------------
 [ Others ]
    [9] Initialize Workspace (Reset)
    [q] Quit
═════════════════════════════════════════════════════════════════
Enter choice:

```

### 3. Direct CLI Commands

* **Train**: `auroray train-v1` (or `auroray 1`)
* **Visualization pipeline**: `auroray visual` (or `auroray t`)
* **Launch UI**: `auroray ui` (or `auroray u`)
* **Initialize workspace**: `auroray init` (or `auroray 9`)

---

## 🎯 Future Work

* **Adjacent boundary selectivity & synthetic data design**: Refining synthetic overlap/adjacency conditions and target design to reduce unwanted lines along adjacent boundaries.
* **Region formation, factor studies & generalization**: Improving closed-region extraction, studying shading/camouflage/occlusion individually, conducting human evaluations, testing on additional methods and domains, and exploring classification via boundary feature clustering.

```

------------------------------------
# ナノAI — auroray（オーロレイ）
<img width="2372" height="1906" alt="result_003" src="https://github.com/user-attachments/assets/e893e309-eca5-4549-972d-802f18f9ccb0" /># Nano AI — auroray

**物体カテゴリや人手ラベルを使わず、局所的な境界成立条件から代表境界を抽出する超小型フィルター**
<img width="2372" height="1906" alt="result_003" src="https://github.com/user-attachments/assets/fccc39d3-32ec-41ee-899a-b9e8084a3ee9" />

巨大モデル（マクロ化）の逆を行く**超小型AI（16×16×3 局所パッチフィルター）**の第一弾です。大域的な意味理解や物体カテゴリを知らなくても、遮蔽・陰影・連続性・迷彩や背景同化といった局所的な見えの変化に外殻の手がかりが現れるはず――という仮説から生まれました。

合成シーンのみで学習した超小型ネットワークにより、前景注視物体の代表的な外殻境界を抽出します。古典的エッジ検出器（Canny・Sobel など）と同等以上の境界抽出性能を目指しつつ、軽量性と速度の両立を検証しています。

- ✋ **Human-labeled data**: 0枚（手続き的に生成した合成シーンのみで学習）
- 📦 **Model size**: **17,009 パラメータ**（16×16×3 HSV パッチから 14ch 特徴＋超小型 2D CNN で 16×16 境界マップを予測）
- ⚡ **Execution Speed**: 横幅 500px 入力時、**CUDA で平均 7.98ms（125.36 FPS）** / **CPU で平均 494.55ms（2.02 FPS）**（$N=20$ ベンチマーク）

---

## 📊 BSDS500 評価結果（Auroray / Canny / Sobel）

BSDS500（`N=500`、許容誤差 `2px`、画像横幅 `500px` 固定、細線化なし、上位10候補）での定量評価結果です。

| 手法 | P (適合率) | R (再現率) | EdgeF1 | ConnCov | LongIoU | TopKIoU | LongArc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Auroray** | **0.2814** | 0.8970 | **0.4105** | **0.6310** | **0.1727** | **0.2205** | 5942.8 |
| **Canny** | 0.1663 | **0.9179** | 0.2680 | 0.4790 | 0.0812 | 0.1391 | 2893.5 |
| **Sobel** | 0.2699 | 0.8332 | 0.3818 | 0.5068 | 0.1214 | 0.1841 | **6613.3** |

- **総合性能**: `EdgeF1`（0.4105）、`P`（0.2814）、`ConnCov`（0.6310）、`LongIoU`（0.1727）、`TopKIoU`（0.2205）で Canny・Sobel を上回っています。
- **再現率・総輪郭長**: 代表物体以外の輪郭も一定程度拾うため輪郭が長くつながりやすく、`LongArc` は Canny（2893.5）を大きく上回りますが、微細エッジまで広く拾う Canny（`R`: 0.9179）や勾配応答の多い Sobel（`LongArc`: 6613.3）には一部及ばない指標もあります。
- **異種データセットでの確認**: BIPED（`N=250`）で `EdgeF1` 0.7130・`ConnCov` 0.5189、NYU-DEPTH（`N=1449`）で `EdgeF1` 0.4158・`ConnCov` 0.6094 を示し、異なる画像特性でも一定の汎化性を確認しています。

---

## 💡 Why（なぜナノAI・局所境界学習なのか）

Canny や Sobel などの古典的手法は高速で分かりやすい一方、草木・砂目・壁などの微細テクスチャやノイズまで拾いやすく、前景の代表的な外殻だけを選別するのは苦手です。かといって大規模な学習ベース手法は、モデル規模や実写ラベルのコストが大きくなります。

`auroray` では、学習対象を「意味クラス」ではなく**「中心 10×10 を通過する可視外殻の局所条件」**に絞っています。人手ラベルなしで合成条件を制御できるため、照明・遮蔽・背景同化などのバリエーションを柔軟に作れ、17,009 パラメータの超小型構成で GPU 並列化時には 125.36 FPS の高速動作を実現できます。

---

## 🎯 What It Does（狙いと現状の課題）

1. **実写ラベルなしの代表境界抽出**
   物体カテゴリを教えなくても、合成空間で学んだ局所的な外殻条件をもとに、内部テクスチャを抑えつつ前景の輪郭を抽出します。
2. **「代表物体」の定義と切り出し構想**
   ここでいう**代表物体**は、最前面にある比較的大きな前景物体（16×16 に収まりきらないスケール）を指します。重なり順を考慮して手前の外殻を優先し、隣接する領域では背景や後続物体側の線が抑えられることで、将来的に最前面物体の切り出しを助ける境界表現になることを構想しています。
3. **現状の限界と今後の改善余地**
   高周波テクスチャや強い照明変化が重なると輪郭が不明瞭になったり途切れたりすることがあります。また、隣接する境界で片側だけが残る構想に対し、実際には両方に線が出るケースも見られるため、訓練データの合成条件や教師設計の工夫を今後も検討していきます。
4. **今後の応用方向**
   閉じた領域化処理の改善や要素別検証のほか、抽出した境界特徴の活用や分類モデルへの展開なども視野に入れています。

---

## 🧠 Core Concept（仕組みとモデル概要）

基本は、**16×16×3 HSV パッチから 16×16（256 要素）の境界確率マップを予測し、スライド走査で集約する**仕組みです。

- **中心 10×10 通過条件**: パッチ外縁だけをかすめる微小断片はノイズと区別しにくいため、主対象の可視外殻（$\mathcal{S}_{\mathrm{fg}}$）のうち中央 10×10 領域を通過する成分を有効とし、パッチ内の外殻を教師マップ化します。
- **推論時の適用と集約**: 入力画像に対して `stride=5` で 16×16 パッチをスライド走査し、重なり領域では中心 10×10 基準のもと、平均マップと最大マップの加重和（重み `0.60`）で統合します。
- **学習損失**: 中心 10×10 を重視した空間重み付き交差エントロピー（Focal 変調型）、Dice 損失、境界有無の損失、1〜2px 幅の連結性を促す損失を組み合わせています。

### モデル仕様

- **入力**: HSV 16×16×3（`[0, 1]` 正規化、内部で 14ch 局所特徴を構成）
- **出力**: `16×16`（256 要素）の境界確率マップ
- **パラメータ数**: **17,009**

---

## 🧪 訓練データの作り方

合成シーンは背景・介在物・主対象を重ね合わせ、照明や劣化を加えたうえで HSV `[0, 1]` に変換して作成します。

1. **背景**: 単色、勾配、光源、流体、草むら、砂利などのパターンを生成します。
2. **介在物・形状・テクスチャ**: 幾何形状や有機形状を用い、単色・模様・毛並み・岩肌・植物などのテクスチャを付与します。
3. **主対象（代表物体）**: 最前面に配置する大きめの物体とし、後続レイヤで隠れない可視外殻（$\mathcal{S}_{\mathrm{fg}}$）を定義します。背景色近傍への色寄せによる背景同化・迷彩条件も確率的に導入します。
4. **照明・劣化**: 拡散光・光沢・落影を加え、ノイズや塵などの劣化処理を適用します。

---

## ⚙️ Architecture（アーキテクチャと主要コンポーネント）

合成データ生成と超小型フィルターを軸に、BSDS500 / BIPED / NYU-DEPTH 評価、速度ベンチマーク、定性比較・失敗例可視化などをまとめた構成です。

```text
[ Input Image ]
       │
       ├──▶ [ Auroray Filter (HSV 16x16x3 -> 16x16, 17,009 params) ]
       │      └─ stride=5 スライド走査・集約（Avg+Max, weight=0.60）で境界マップ出力
       │
       ├──▶ [ Quantitative Evaluator ]
       │      └─ P / R / EdgeF1 / ConnCov / LongIoU / TopKIoU / LongArc 算出
       │
       ├──▶ [ Benchmark Runner ]
       │      └─ CUDA / CPU 実行時間・FPS・推論/後処理内訳の計測
       │
       └──▶ [ Visualization & UI ]
              └─ 比較グリッド・パッチ入出力可視化・リアルタイム表示ツール

```

### 主な役割

* **合成シーン＆教師生成**: 背景・介在物・主対象・照明・劣化の生成と、中心 10×10 通過条件に基づく 16×16 ターゲットマップ作成。
* **Auroray フィルター**: 14ch 局所特徴と超小型 2D CNN（17,009 パラメータ）によるパッチ境界推定とスライド集約。
* **評価・ベンチマーク・可視化**: 各データセットでの定量指標算出、CUDA / CPU 速度計測、比較画像や限界事例の確認。

---

## 🚀 使い方（Usage）

`app.toml`（`dataset`、`log`、`space` 等のパス設定）をもとに動作します。

### 1. 起動コマンド

```bash
auroray

```

### 2. メニュー操作

```text
═════════════════════════════════════════════════════════════════
    V1 Filter Boundary System
═════════════════════════════════════════════════════════════════
 [ Operations ]
    [1] Train V1Filter (Edge Confidence)
    [t] Run BoundaryVisualizer
    [u] Launch V1Extractor UI
-----------------------------------------------------------------
 [ Others ]
    [9] Initialize Workspace (Reset)
    [q] Quit
═════════════════════════════════════════════════════════════════
Enter choice:

```

### 3. CLIからの直接実行

* **学習**: `auroray train-v1`（または `auroray 1`）
* **可視化パイプライン**: `auroray visual`（または `auroray t`）
* **UI起動**: `auroray ui`（または `auroray u`）
* **ワークスペース初期化**: `auroray init`（または `auroray 9`）

---

## 🎯 今後の展望

* **隣接境界の選別改善と合成データ工夫**: 代表物体と隣接する境界での不要な線残りを減らすための合成条件・教師設計の検討。
* **領域化・要素別検証・汎化拡張**: 閉じた領域化処理の改善、陰影・迷彩・遮蔽などの要素別検証、主観評価、他手法・他ドメインでの検証、および特徴クラスタリング等を通じた分類モデルへの展開。

```
