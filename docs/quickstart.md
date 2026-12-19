# 本地运行

在仓库根目录使用 Python 3.12。下面的演示无需模型密钥。

## 安装依赖

```sh
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 请改用 .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 启动服务

每个进程使用独立终端，并在各终端激活同一个虚拟环境。启动后端前，在 PowerShell 执行 `$env:RAG_MODE='offline'`，在 Bash 执行 `export RAG_MODE=offline`。

**API**

```sh
uvicorn app.web:app --host 127.0.0.1 --port 18082
```

**前端**

```sh
python -m scripts.serve_frontend --port 5173 --api-port 18082
```

打开 http://127.0.0.1:5173 。创建本地账号并登录，导入构造教学条款，选择版本后查询住院材料。

[查看界面截图](assets/screenshot.png)

## Docker Compose

复制 `.env.example` 为 `.env`，将 `APP_JWT_SECRET` 替换为至少 32 位随机值。
运行 `docker compose up --build -d`，通过上面的前端地址访问。运行 `docker compose down` 停止服务并保留数据卷。

默认容器使用 SQLite 和离线演示配置。PostgreSQL 和 Milvus 需单独部署并安装 `requirements-infra.txt` 中的依赖。

## 真实模型

以下变量用于直接运行的服务进程。真实请求可能产生费用，密钥只在服务端设置。

RAG_MODE=live，RAG_API_KEY设置服务端密钥；回答、向量化与重排均可能计费。


独立评测脚本也支持 `DASHSCOPE_API_KEY` 作为备用配置。
