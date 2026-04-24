# Plataforma de Análisis de Indicadores Financieros (IFv7)

CONSUCOOPに報告される月次財務指標の分析を行うStreamlitアプリケーション。

## 機能

- 📊 データ概要・要約統計
- 📈 時系列分析(移動平均、コホート比較)
- ⚠️ 急変検知(MoM / YoY)
- 🔗 因果探索(LiNGAM)
- 🤖 予測AI(Ridge / RF / GBM / SVR / XGBoost)
- 🏥 PEARLS健全性スコア

## ローカル実行

```bash
pip install -r requirements.txt
streamlit run IFv7.py
```

## Streamlit Community Cloud へのデプロイ

### 1. GitHubリポジトリの準備

以下のファイルをリポジトリのルートに配置:

```
your-repo/
├── IFv7.py              # メインアプリ
├── requirements.txt     # Python依存関係
├── packages.txt         # システム依存関係(graphviz)
├── .streamlit/
│   └── config.toml      # Streamlit設定
├── .gitignore
└── README.md
```

### 2. デプロイ手順

1. [share.streamlit.io](https://share.streamlit.io/) にログイン
2. **New app** をクリック
3. リポジトリ・ブランチ・メインファイルパス(`IFv7.py`)を指定
4. **Deploy** をクリック

### 3. 注意事項

- `packages.txt` により `graphviz` がシステムインストールされる(LiNGAM可視化に必要)
- Excel(`.xlsx`)対応のため `openpyxl` を含めている
- ファイルアップロード上限は `config.toml` で200MBに設定済み
- LLM機能は使用していないため、APIキー等のSecretsは不要

## トラブルシューティング

| 症状 | 対応 |
|---|---|
| `ModuleNotFoundError: lingam` | `requirements.txt` に `lingam` があるか確認 |
| graphviz描画エラー | `packages.txt` に `graphviz` があるか確認 |
| Excel読込失敗 | `openpyxl` が `requirements.txt` にあるか確認 |
| メモリ不足 | Community Cloud無料枠は1GB。大きなファイルはサンプリング推奨 |

## バージョン

IFv7 — LLMなし、古典的ML + 因果推論のみ
