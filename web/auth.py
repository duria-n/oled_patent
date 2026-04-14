"""
auth.py — 认证中间件
=====================
会话管理、登录/注册装饰器、当前用户获取
"""

from functools import wraps
from flask import session, jsonify
from web.db import get_user_by_id


def current_user():
    """获取当前登录用户，未登录或状态异常返回None"""
    uid = session.get("uid")
    if not uid:
        return None
    u = get_user_by_id(uid)
    if not u or u["status"] != "approved":
        session.clear()
        return None
    return u


def login_required(fn):
    """需要登录的API装饰器"""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not current_user():
            return jsonify({"error": "请先登录"}), 401
        return fn(*args, **kwargs)
    return wrapper


def admin_required(fn):
    """需要管理员权限的API装饰器"""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        u = current_user()
        if not u:
            return jsonify({"error": "请先登录"}), 401
        if not u["is_admin"]:
            return jsonify({"error": "仅管理员可访问"}), 403
        return fn(*args, **kwargs)
    return wrapper
