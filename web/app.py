"""
app.py — Flask应用入口
=======================
拆分架构:
  web/
  ├── app.py          ← 本文件: 应用工厂 + 模板路由 + 启动
  ├── db.py           ← 数据库层 (users + history)
  ├── auth.py         ← 认证中间件 (session/decorators)
  ├── llm_admin.py    ← LLM配置管理
  ├── routes.py       ← 所有API路由 (Blueprint)
  └── templates/
      ├── index.html  ← 主界面
      └── login.html  ← 登录页

启动:
  python web/app.py [--port 5000] [--host 0.0.0.0]
"""

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from flask import Flask, Response, redirect
try:
    from flask_cors import CORS
except ImportError:
    CORS = None

from web import db
from web.auth import current_user
from web.routes import bp as api_bp

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _read_template(name: str) -> str:
    p = _TEMPLATES_DIR / name
    return p.read_text(encoding="utf-8")


def create_app():
    app = Flask(__name__)
    app.secret_key = os.environ.get("OLED_WEB_SECRET", "oled_patent_scientist_dev_secret")
    if CORS:
        CORS(app, supports_credentials=True)

    # 初始化数据库
    db.init_all()

    # 注册API路由
    app.register_blueprint(api_bp)

    # ── 页面路由 ──
    @app.route("/")
    def index():
        if not current_user():
            return redirect("/login")
        return Response(_read_template("index.html"), mimetype="text/html")

    @app.route("/login")
    def login_page():
        if current_user():
            return redirect("/")
        return Response(_read_template("login.html"), mimetype="text/html")

    return app


if __name__ == "__main__":
    import argparse
    pa = argparse.ArgumentParser(description="OLED Patent Scientist Web Server")
    pa.add_argument("--port", type=int, default=5000)
    pa.add_argument("--host", default="0.0.0.0")
    a = pa.parse_args()
    app = create_app()
    print(f"""
  ┌──────────────────────────────────────┐
  │  OLED Patent Scientist v1.0          │
  │  http://127.0.0.1:{a.port:<5d}              │
  │  8-Agent: A0→A1→A5→A2→A3→A4→A6→A7   │
  └──────────────────────────────────────┘
""")
    app.run(host=a.host, port=a.port, debug=False)
