"""
routes.py — Flask路由层
========================
所有API端点，按功能分组:
  /api/auth/*      — 认证
  /api/admin/*     — 管理
  /api/analyze     — 分析
  /api/history/*   — 历史
  /api/health      — 健康检查
"""

import json
import sqlite3
from datetime import datetime, timezone

import pandas as pd
from flask import Blueprint, request, jsonify, Response, session, redirect
from werkzeug.security import check_password_hash, generate_password_hash

from web.auth import current_user, login_required, admin_required
from web import db, llm_admin

# 延迟导入，避免循环
_runner = None

def _get_runner():
    global _runner
    if _runner is None:
        from pipeline.runner import PipelineRunner
        _runner = PipelineRunner(["a0", "a1", "a5", "a2", "a3", "a4", "a6", "a7"])
    return _runner


# ── Blueprint ──
bp = Blueprint("api", __name__)


# ═══════════════════════════════════════
#  健康检查
# ═══════════════════════════════════════
@bp.route("/api/health")
def health():
    try:
        from rdkit import Chem; rdkit = True
    except ImportError:
        rdkit = False
    return jsonify({"status": "ok", "rdkit": rdkit,
                    "agents": ["a0", "a1", "a5", "a2", "a3", "a4", "a6", "a7"]})


# ═══════════════════════════════════════
#  认证
# ═══════════════════════════════════════
@bp.route("/api/auth/me")
def auth_me():
    u = current_user()
    if not u:
        return jsonify({"logged_in": False})
    return jsonify({"logged_in": True, "user": u})


@bp.route("/api/auth/register", methods=["POST"])
def auth_register():
    p = request.get_json(silent=True) or {}
    username = (p.get("username") or "").strip()
    password = (p.get("password") or "").strip()
    if len(username) < 3:
        return jsonify({"error": "用户名至少3位"}), 400
    if len(password) < 6:
        return jsonify({"error": "密码至少6位"}), 400

    pw_hash = generate_password_hash(password)
    try:
        user_count = db.count_users()
        is_admin = user_count == 0
        status = "approved" if is_admin else "pending"
        uid = db.create_user(username, pw_hash, is_admin=is_admin, status=status)

        if status == "approved":
            session["uid"] = uid
            return jsonify({"ok": True, "approved": True,
                            "user": {"id": uid, "username": username, "is_admin": is_admin}})
        return jsonify({"ok": True, "approved": False,
                        "message": "注册申请已提交，等待管理员审批"})
    except sqlite3.IntegrityError:
        return jsonify({"error": "用户名已存在"}), 400


@bp.route("/api/auth/login", methods=["POST"])
def auth_login():
    p = request.get_json(silent=True) or {}
    username = (p.get("username") or "").strip()
    password = (p.get("password") or "").strip()
    if not username or not password:
        return jsonify({"error": "请输入用户名和密码"}), 400

    row = db.get_user_by_username(username)
    if not row or not check_password_hash(row["password_hash"], password):
        return jsonify({"error": "用户名或密码错误"}), 400
    if row["status"] != "approved":
        return jsonify({"error": "账号待管理员审批"}), 403

    session["uid"] = row["id"]
    return jsonify({"ok": True, "user": {"id": row["id"], "username": row["username"],
                                         "is_admin": bool(row["is_admin"])}})


@bp.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    session.clear()
    return jsonify({"ok": True})


# ═══════════════════════════════════════
#  管理员 — LLM配置
# ═══════════════════════════════════════
@bp.route("/api/admin/llm/config")
@admin_required
def admin_llm_config():
    return jsonify(llm_admin.public_summary())


@bp.route("/api/admin/llm/mode", methods=["POST"])
@admin_required
def admin_llm_mode():
    p = request.get_json(silent=True) or {}
    try:
        llm_admin.apply_mode(p.get("mode", ""), p.get("provider", ""))
        return jsonify({"ok": True, "config": llm_admin.public_summary()})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@bp.route("/api/admin/llm/api-key", methods=["POST"])
@admin_required
def admin_llm_api_key():
    provider = ""
    api_key = ""
    if request.is_json:
        p = request.get_json(silent=True) or {}
        provider = (p.get("provider") or "").strip()
        api_key = (p.get("api_key") or "").strip()
    else:
        provider = (request.form.get("provider") or "").strip()
        api_key = (request.form.get("api_key") or "").strip()
        f = request.files.get("key_file")
        if f and f.filename:
            api_key = f.stream.read().decode("utf-8", errors="ignore").strip()

    if not provider:
        return jsonify({"error": "缺少provider"}), 400
    if not api_key:
        return jsonify({"error": "API Key 不能为空"}), 400
    try:
        llm_admin.set_api_key(provider, api_key)
        return jsonify({"ok": True, "config": llm_admin.public_summary()})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@bp.route("/api/admin/llm/local-weights-dir", methods=["POST"])
@admin_required
def admin_llm_local_weights_dir():
    p = request.get_json(silent=True) or {}
    try:
        llm_admin.set_weights_dir(p.get("weights_dir", ""))
        return jsonify({"ok": True, "config": llm_admin.public_summary()})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ═══════════════════════════════════════
#  管理员 — 用户管理
# ═══════════════════════════════════════
@bp.route("/api/admin/users")
@admin_required
def admin_users():
    return jsonify({"users": db.list_users()})


@bp.route("/api/admin/users/create", methods=["POST"])
@admin_required
def admin_users_create():
    p = request.get_json(silent=True) or {}
    username = (p.get("username") or "").strip()
    password = (p.get("password") or "").strip()
    is_admin = bool(p.get("is_admin", False))
    if len(username) < 3:
        return jsonify({"error": "用户名至少3位"}), 400
    if len(password) < 6:
        return jsonify({"error": "密码至少6位"}), 400
    try:
        db.create_user(username, generate_password_hash(password), is_admin=is_admin, status="approved")
        return jsonify({"ok": True, "users": db.list_users()})
    except sqlite3.IntegrityError:
        return jsonify({"error": "用户名已存在"}), 400


@bp.route("/api/admin/users/<int:uid>/approve", methods=["POST"])
@admin_required
def admin_users_approve(uid: int):
    user = db.get_user_by_id(uid)
    if not user:
        return jsonify({"error": "用户不存在"}), 404
    db.approve_user(uid)
    return jsonify({"ok": True, "users": db.list_users()})


@bp.route("/api/admin/users/<int:uid>/set-admin", methods=["POST"])
@admin_required
def admin_users_set_admin(uid: int):
    p = request.get_json(silent=True) or {}
    target_admin = bool(p.get("is_admin", False))
    me = current_user()
    user = db.get_user_by_id(uid)
    if not user:
        return jsonify({"error": "用户不存在"}), 404
    if user["status"] != "approved":
        return jsonify({"error": "请先审批该账号"}), 400
    if uid == me["id"] and not target_admin and db.count_admins() <= 1:
        return jsonify({"error": "至少保留1个管理员"}), 400
    db.set_user_admin(uid, target_admin)
    return jsonify({"ok": True, "users": db.list_users()})


@bp.route("/api/admin/users/<int:uid>", methods=["DELETE"])
@admin_required
def admin_users_delete(uid: int):
    me = current_user()
    user = db.get_user_by_id(uid)
    if not user:
        return jsonify({"error": "用户不存在"}), 404
    if uid == me["id"]:
        return jsonify({"error": "不能删除当前登录用户"}), 400
    if user["is_admin"] and db.count_admins() <= 1:
        return jsonify({"error": "至少保留1个管理员"}), 400
    db.delete_user(uid)
    return jsonify({"ok": True, "users": db.list_users()})


# ═══════════════════════════════════════
#  历史记录
# ═══════════════════════════════════════
@bp.route("/api/history/records")
@login_required
def history_records():
    u = current_user()
    return jsonify(db.list_history(u["id"]))


@bp.route("/api/history/records/<int:rid>")
@login_required
def history_record_detail(rid: int):
    u = current_user()
    row = db.get_history(u["id"], rid)
    if not row:
        return jsonify({"error": "记录不存在"}), 404
    try: payload = json.loads(row["input_payload"] or "{}")
    except Exception: payload = {}
    try: results = json.loads(row["result_json"] or "[]")
    except Exception: results = []
    return jsonify({"id": row["id"], "title": row["title"], "input_mode": row["input_mode"],
                    "input_payload": payload, "results": results,
                    "created_at": row["created_at"], "updated_at": row["updated_at"]})


def _safe_ascii_filename(name: str, default: str = "file") -> str:
    raw = (name or "").strip() or default
    safe = "".join(ch if (ch.isascii() and (ch.isalnum() or ch in "-_")) else "_" for ch in raw)
    safe = safe.strip("._")
    return safe or default


@bp.route("/api/history/records/<int:rid>/export/json")
@login_required
def history_record_export_json(rid: int):
    u = current_user()
    row = db.get_history(u["id"], rid)
    if not row:
        return jsonify({"error": "记录不存在"}), 404

    try:
        payload = json.loads(row["input_payload"] or "{}")
    except Exception:
        payload = {}
    try:
        results = json.loads(row["result_json"] or "[]")
    except Exception:
        results = []

    audit_summaries = []
    if isinstance(results, list):
        try:
            from export.exporter import build_case_audit_summary
            for idx, c in enumerate(results):
                if not isinstance(c, dict):
                    continue
                s = build_case_audit_summary(c)
                s["result_index"] = idx
                audit_summaries.append(s)
        except Exception:
            audit_summaries = []

    export_obj = {
        "id": row["id"],
        "title": row["title"],
        "input_mode": row["input_mode"],
        "input_payload": payload,
        "results": results,
        "audit_summaries": audit_summaries,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    body = json.dumps(export_obj, ensure_ascii=False, indent=2)
    filename = _safe_ascii_filename(f"history_{rid}", default="history")
    return Response(
        body,
        mimetype="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}.json"'},
    )


@bp.route("/api/history/records/<int:rid>/export/txt")
@login_required
def history_record_export_txt(rid: int):
    u = current_user()
    row = db.get_history(u["id"], rid)
    if not row:
        return jsonify({"error": "记录不存在"}), 404

    try:
        results = json.loads(row["result_json"] or "[]")
    except Exception:
        results = []

    if not isinstance(results, list) or not results:
        return jsonify({"error": "记录中没有可导出的专利文书"}), 400

    idx = request.args.get("idx", default=0, type=int)
    if idx is None:
        idx = 0
    if idx < 0 or idx >= len(results):
        return jsonify({"error": f"idx超出范围(0~{len(results)-1})"}), 400

    case_dict = results[idx]
    if not isinstance(case_dict, dict):
        return jsonify({"error": "导出数据格式异常"}), 400

    from export.exporter import export_patent_txt
    text = export_patent_txt(case_dict)

    case_name = ((case_dict.get("input") or {}).get("name") or row["title"] or f"history_{rid}_{idx+1}")
    filename = _safe_ascii_filename(case_name, default=f"history_{rid}_{idx+1}")
    return Response(
        text,
        mimetype="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}_patent.txt"'},
    )


@bp.route("/api/history/records/<int:rid>", methods=["PATCH"])
@login_required
def history_record_rename(rid: int):
    u = current_user()
    p = request.get_json(silent=True) or {}
    title = (p.get("title") or "").strip()
    if not title:
        return jsonify({"error": "标题不能为空"}), 400
    if len(title) > 120:
        return jsonify({"error": "标题过长"}), 400
    now = datetime.now(timezone.utc).isoformat()
    ok = db.rename_history(u["id"], rid, title)
    if not ok:
        return jsonify({"error": "记录不存在"}), 404
    return jsonify({"ok": True, "id": rid, "title": title, "updated_at": now})


@bp.route("/api/history/records/<int:rid>", methods=["DELETE"])
@login_required
def history_record_delete(rid: int):
    u = current_user()
    ok = db.delete_history(u["id"], rid)
    if not ok:
        return jsonify({"error": "记录不存在"}), 404
    return jsonify({"ok": True})


# ═══════════════════════════════════════
#  分析（核心API）
# ═══════════════════════════════════════

def _read_uploaded_table(file_storage):
    """读取上传的csv/xlsx/xls文件"""
    filename = (file_storage.filename or "").strip().lower()
    if not filename:
        raise ValueError("未选择文件")
    if filename.endswith(".csv"):
        return pd.read_csv(file_storage.stream, sep=None, engine="python")
    if filename.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_storage.stream)
    # fallback
    try:
        file_storage.stream.seek(0)
        return pd.read_csv(file_storage.stream, sep=None, engine="python")
    except Exception:
        file_storage.stream.seek(0)
        try:
            return pd.read_excel(file_storage.stream)
        except Exception as e:
            raise ValueError("仅支持 csv/xlsx/xls") from e


@bp.route("/api/analyze", methods=["POST"])
@login_required
def analyze():
    from pipeline.patent_case import PatentCase
    try:
        u = current_user()
        runner = _get_runner()
        now = datetime.now(timezone.utc).isoformat()

        if request.is_json:
            p = request.get_json(silent=True) or {}

            if "smiles" in p:
                d = p.get("data", {})
                case = PatentCase(smiles=p["smiles"],
                                  computed={k: v for k, v in d.items() if k != "SMILES"},
                                  name=d.get("Name", ""))
                case = runner.run_single(case)
                results = [case.to_dict()]
                title = db.make_history_title(u["id"], "single", now[:10])
                hid = db.insert_history(u["id"], title, "single",
                                        {"smiles": p["smiles"]}, results)
                return jsonify({"results": results, "history_id": hid})

            if "csv" in p:
                cases = runner.run_csv(p["csv"])
                results = [c.to_dict() for c in cases]
                title = db.make_history_title(u["id"], "batch_text", now[:10])
                hid = db.insert_history(u["id"], title, "batch_text",
                                        {"preview": str(p["csv"])[:1200]}, results)
                return jsonify({"results": results, "history_id": hid})

            return jsonify({"error": "缺少smiles或csv"}), 400

        # 文件上传
        file = request.files.get("file")
        if file and file.filename:
            df = _read_uploaded_table(file)
            cases = runner.run_dataframe(df)
            results = [c.to_dict() for c in cases]
            title = db.make_history_title(u["id"], "batch_file", now[:10])
            hid = db.insert_history(u["id"], title, "batch_file",
                                    {"filename": file.filename, "rows": len(df)}, results)
            return jsonify({"results": results, "history_id": hid})

        return jsonify({"error": "请提交JSON或上传文件"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 400
