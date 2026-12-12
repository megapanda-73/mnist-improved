# mnist-improved

PyTorch 公式のサンプル [pytorch/examples の mnist/main.py](https://github.com/pytorch/examples/blob/main/mnist/main.py) を、
人工知能応用特論Ⅰで学んだ内容をもとに改良したものです。
元のコードは BSD 3-Clause License で公開されています。

## 環境構築

[uv](https://docs.astral.sh/uv/) を使います。

```
git clone https://github.com/megapanda-73/mnist-improved.git
cd mnist-improved
uv sync
```

## 実行方法

```
uv run main.py --epochs 1
```

MNIST のデータはプロジェクト内の `data/` に自動でダウンロードされます。
`--save-model` を付けると、学習済みモデルを `models/mnist_cnn.pt` に保存します。

## テスト

```
uv run pytest
```

## 元のコードからの主な変更点

- uv でライブラリを管理し、`pyproject.toml` と `uv.lock` で環境を再現できるようにした
- 1つのファイルにまとまっていた処理を、src レイアウトのパッケージに分けた
  - `model.py`: モデルの定義
  - `training.py`: 学習と評価
  - `utils.py`: 乱数のシードの固定
- すべての関数の引数と戻り値に型ヒントを付けた
- 変数名を内容が分かるものに変えた（`data, target` を `images, labels` など）
- データの保存先を、プロジェクトの外の `../data` から、プロジェクト内の `data/` に変えた
- 乱数のシードを PyTorch だけでなく Python と NumPy でも固定するようにした
- 評価関数が平均損失と正解率を返すようにし、テストで使えるようにした
- pytest によるテストを追加した（出力の形、確率の和、シードの再現性、学習で損失が下がること）
- Ruff で整形とチェックを行った
