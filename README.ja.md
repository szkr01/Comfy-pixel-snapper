# ComfyUI Pixel Snapper

**Sprite Fusion Pixel Snapper** の ComfyUI カスタムノード移植版です。

[English Docs](README.md)

AIで生成されたピクセルアートの乱れや不整合を修正し、完璧なグリッドにスナップさせるためのツールです。

## 特徴

- **グリッドスナップ**: 画像の内容からグリッドを自動検出し、ピクセルをスナップさせます。
- **パレット量子化**: K-Meansクラスタリングを使用して、色を厳密なパレットに量子化します。
- **解像度の独立性**: 出力はグリッドセルに合わせてリサイズ（ダウンサンプリング）されるため、その後きれいにアップスケールするのに最適です。

## インストール方法

1. このリポジトリを `ComfyUI/custom_nodes` ディレクトリにクローンします:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/YourUsername/Comfy-pixel-snapper.git
   ```

2. 依存関係をインストールします:
   ```bash
   pip install -r Comfy-pixel-snapper/requirements.txt
   ```
   (主に `numpy` と `Pillow` が必要です)

## 使い方

1. **ノードの追加**: 右クリック -> `SpriteFusion` -> `Pixel Snapper` を選択します。
2. **入力の接続**: `IMAGE` 入力を接続します（Load Image や VAE Decode などから）。
3. **設定**:
   - `k_colors`: パレットの色数（デフォルト: 16）。
   - `k_seed`: 色クラスタリング用のシード値。
4. **出力の接続**: グリッドにスナップされた `IMAGE` が出力されます。

### 解像度に関する注意
このノードは、**検出されたグリッド解像度**で画像を出力します（例: 64x64のピクセルアートグリッドを持つ1024x1024の画像の場合、出力は64x64になります）。必要に応じて、ComfyUIのアップスケールノード（`ImageScale` や `Upscale Image (using Model)` など）を使用して元のサイズに戻すことができます。

## 謝辞

オリジナルのRust実装は [Sprite Fusion](https://spritefusion.com) の [Hugo Duprez](https://www.hugoduprez.com/) 氏によるものです。

## ライセンス

MITライセンス。詳細は [LICENSE](LICENSE) をご覧ください。
