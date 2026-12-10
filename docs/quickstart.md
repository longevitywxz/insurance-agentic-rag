# 先运行，再理解

Python 3.12。前端独立放在 `frontend/`，后端提供API。
默认示例不调用付费模型，不能用来证明语义质量。

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
pip install -r requirements.txt
export RAG_MODE=offline
uvicorn app.web:app --host 127.0.0.1 --port 18082
```

Windows使用 `$env:RAG_MODE='offline'` 或 `$env:HMX_MODEL_MODE='demo'` 设置环境。
在页面创建本地账号，密码不少于6位。

再开终端：

```sh
python -m scripts.serve_frontend --port 5173 --api-port 18082
```

打开 http://127.0.0.1:5173 。前端只把API请求转给本机指定端口。
开发代理会缓冲响应，SSE协议验收应直连后端；部署Nginx配置关闭了流缓冲。

## 容器方式

复制 `.env.example` 为 `.env`，为APP_JWT_SECRET设置至少32位随机值，设置本地登录密码。
`docker compose up --build -d`，`docker compose logs api` 查看启动，`docker compose down` 停止。
不加 `-v` 可保留命名数据卷。首次发布需在自己的机器核对重启与恢复。

默认Compose使用SQLite，便于跑通。真实PostgreSQL/MySQL、Kafka、Milvus可通过适配配置接入，
需安装 `requirements-infra.txt` 并分别配置服务地址，不能把默认离线运行当成这些中间件的验收。

## 真实模型

RAG_MODE=live，RAG_API_KEY设置服务端密钥；回答、向量化与重排均可能计费。
不把密钥放在前端、截图或Issue里。CI从不使用真实供应商。
