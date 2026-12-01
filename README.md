# 脚踝康复资料助手

面向健康教育的中英双语资料检索原型。整理 70 份来源资料、1,087 个文本片段，通过预设通用问题演示中文或英文检索，并展示原文、页码与来源链接。

## 在线演示配置

- 入口文件：`app.py`
- Python：3.12
- 向量模型：`intfloat/multilingual-e5-base`，首次运行从 Hugging Face 下载。
- 默认使用快速双语检索；可选精排模型不在默认演示中加载，以控制内存占用。
- 不包含本地 `.env`、API 密钥或个人材料。默认不调用付费 API，返回原始英文资料及受控中文回答。
- 初次启动或休眠后唤醒需要加载模型，请耐心等待。

## Streamlit Community Cloud

1. 将本目录文件上传到自己有权限的 GitHub 仓库。
2. 在 https://share.streamlit.io/ 登录，创建应用并选择对应仓库、分支及 `app.py`。
3. 在 Advanced settings 选择 Python 3.12；无需配置 API 密钥。
4. 等待构建完成，将访问权限设为公开，并用未登录窗口检查演示网址。

应用默认不开启重排模型。若部署环境有足够内存，可设置 `RAG_ENABLE_RERANKER=true` 后使用可选精排。

## 本地运行

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

已有模型缓存时可设置 `RAG_MODEL_CACHE_DIR` 指向缓存目录，并设置 `RAG_ALLOW_MODEL_DOWNLOAD=false` 完全离线运行。

## 演示范围

公开版仅提供 20 个通用问题或虚构场景示例供选择，不提供个人症状、病史或检查结果输入。完整研究原型在本地保留。

本项目仅用于健康教育资料检索与 RAG 实验，不提供诊断或个体化康复方案，尚未经临床验证。自动回归测试只检查软件行为与检索一致性，不代表医学正确性或临床安全性认证。
