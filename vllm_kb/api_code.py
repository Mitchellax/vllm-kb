"""代码检索路由（code）：/code/search、/code/file、/code/diff、/code/versions。

版本化代码仓符号索引（本地快照），与社区/文档检索存储独立（data/code）。
从 api.py 拆出，行为不变。注册函数接收 ctx（create_app 构建的共享上下文）。

代码图谱检索（gh-puller 接入）见 api_code_graph.py，与本组并列、不替换。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from pydantic import BaseModel

if TYPE_CHECKING:
    from .api import _AppContext  # noqa: F401


def split_repo_version(spec: str, default_repo: Optional[str] = None,
                       repo_ids=()) -> tuple[Optional[str], str]:
    """拆分跨命名空间/跨仓 diff 的版本参数。

    支持形态（镜像 tag 不含冒号，故不会误拆普通版本号）：
    - `vllm-ascend:{版本}` / `vllm:{版本}` / 配置 profile id（含 `cann/hccl:{版本}`）
      → (repo, 版本)；profile id 里可带 `/`，按最长匹配避免 `cann` 抢 `cann/hccl`；
    - `img:{tag}`            → (img:{tag}, {tag})（该命名空间的版本键就是镜像 tag）
    - `fork:{model}@{sha12}` → (fork:{model}, {sha12})
    - `fork:{model}`         → (fork:{model}, '')：留空表示"用该命名空间唯一版本"，
                               多于一个版本时由调用方提示补 @{sha12}
    - 其它 `{前缀}:{版本}`（如未传 repo_ids 的 `mooncake:0.3.9`）→ 也按 profile id 拆
      （git tag 不允许冒号，故不会误拆普通版本号）
    - 无冒号                   → (default_repo, 原样版本号)

    `repo_ids` 传配置里的 code.repos[].id；模块级函数便于单测，端点内会动态传入。
    """
    spec = str(spec or "")
    if spec.startswith("img:"):
        return spec, spec[4:]
    if spec.startswith("fork:"):
        body = spec[5:]
        if "@" in body:
            model, ver = body.split("@", 1)
            return f"fork:{model}", ver
        return spec, ""
    ids: list[str] = []
    for ns in ("vllm-ascend", "vllm"):
        if ns not in ids:
            ids.append(ns)
    for ns in repo_ids or ():
        if ns and ns not in ids:
            ids.append(ns)
    for ns in sorted(ids, key=len, reverse=True):
        if spec.startswith(ns + ":"):
            return ns, spec[len(ns) + 1:]
    # 未显式传 repo_ids 时也支持 profile id（mooncake:0.3.9、cann/hccl:0.18.0 等）；
    # git tag 不允许冒号，剩余 `前缀:版本` 都按命名空间前缀拆（fork:/img: 已在上方处理）。
    if ":" in spec:
        prefix, rest = spec.split(":", 1)
        if prefix and rest:
            return prefix, rest
    return default_repo, spec


# 兼容旧命名（旧实现是 register 内的局部函数；现在模块级暴露便于测试）
_split_repo_version = split_repo_version


class CodeSearchRequest(BaseModel):
    keyword: str
    version: Optional[str] = None
    limit: Optional[int] = 20
    repo: Optional[str] = None  # vllm-ascend | vllm | fork:{model} | img:{tag}
    path: Optional[str] = None  # 限定文件路径子串（如 worker/model_runner_v1.py）
    per_version: Optional[bool] = False  # 每个版本各自收集命中（对比版本差异用）
    kind: Optional[str] = None  # def | op | env | msg（msg=报错字面量 LIKE 子串检索）


def register(app, ctx) -> None:
    from fastapi import HTTPException

    cfg = ctx.cfg

    def _code_index_for(repo: Optional[str]):
        """按 repo 取代码仓访问器：legacy + 配置 profile + fork/img 命名空间。

        - legacy：vllm-ascend（默认，data/code/）| vllm（data/code/vllm/）；
        - 配置 profile：cfg.code.repos[].id（如 mooncake / cann/hccl / Ascend/pytorch），
          动态白名单，未配置的 repo 一律返回 None（/code/versions 空、其余 503）；
        - fork:{model}：0day 开发分支的 **vllm 源码**快照（data/code/forks/{model}/）；
        - img:{tag}：0day 镜像内 **vllm-ascend 插件源码**（data/code/images/{tag}/）；
        - img（无 tag）：聚合视图，只用于 /code/versions 列举（其余端点需带 tag）。

        两个命名空间都与官方 rc/release 版本物理隔离——必须显式传前缀才会命中，
        默认检索永不混入 0day 代码。
        """
        from .code_index import CodeIndexError, VersionedCode, configured_repo_ids

        r = repo or "vllm-ascend"
        allowed = {"vllm-ascend", "vllm"} | set(configured_repo_ids(cfg))
        if r not in allowed and not r.startswith(("fork:", "img:")):
            return None
        try:
            return VersionedCode(cfg, repo=r)
        except CodeIndexError as e:
            if "非法" in str(e):
                raise HTTPException(status_code=400, detail=str(e))
            return None
        except Exception:
            return None

    def _all_repo_ids() -> list[str]:
        """repo=all 覆盖范围：旧两仓（vllm-ascend + vllm）+ 配置的 profile（去重保序）。"""
        from .code_index import configured_repo_ids

        ids = ["vllm-ascend", "vllm"]
        for rid in configured_repo_ids(cfg):
            if rid not in ids:
                ids.append(rid)
        return ids

    def _version_meta(ci, version: Optional[str]) -> dict:
        """取版本元信息（commit/date）；版本为空/无 meta 时返回空串（不抛错）。"""
        if not version:
            return {"commit": "", "date": ""}
        try:
            info = ci.version_info(version)
        except Exception:
            info = {}
        return {
            "commit": str((info or {}).get("commit") or ""),
            "date": str((info or {}).get("date") or ""),
        }

    def _code_call(fn, *args, **kwargs):
        """统一代码仓调用异常处理：
        - 版本未预存（客户端请求问题）→ 404，带可用版本与预存指引；
        - 符号索引未构建/其他意外（服务端状态）→ 503，不向客户端泄漏堆栈。
        """
        from .code_index import CodeIndexError

        try:
            return fn(*args, **kwargs)
        except CodeIndexError as e:
            if "未预存" in str(e):
                raise HTTPException(status_code=404, detail=str(e))
            raise HTTPException(status_code=503, detail=str(e))
        except Exception as e:
            print(f"[api] code 调用异常（{type(e).__name__}: {e}）", flush=True)
            raise HTTPException(status_code=503, detail="代码仓检索暂时不可用（详见服务端日志）")

    @app.get("/code/versions")
    def code_versions(repo: Optional[str] = None):
        import json as _json

        r = repo or "vllm-ascend"
        # img（无 tag）：聚合列举已提取镜像——agent 发现 img: 前缀的入口
        if r == "img":
            from .code_index import list_image_snapshots

            images = list_image_snapshots(cfg.resolve(cfg.storage.code_root))
            return {
                "repo": "img",
                "versions": [i["tag"] for i in images],
                "images": images,
                "note": ("已提取的 0day 镜像插件源码（repo=img:{tag} 检索；版本键 = 镜像 tag）。"
                         "未列的镜像：python scripts/build_image_snapshots.py --tag <tag>"),
            }
        if r == "all":
            by_repo = {}
            for rp in _all_repo_ids():
                try:
                    ci2 = _code_index_for(rp)
                except HTTPException:
                    ci2 = None
                by_repo[rp] = ci2.available_versions if ci2 else []
            from .code_index import version_sort_key

            merged = sorted({v for vs in by_repo.values() for v in vs},
                            key=lambda v: (version_sort_key(v), v))
            return {"repo": "all", "versions": merged, "by_repo": by_repo,
                    "note": ("多仓联合列举（默认两仓 vllm-ascend + vllm；配置的 "
                             "code.repos 自动纳入）；检索用 repo=all，fork/img 命名空间用显式前缀")}
        ci = _code_index_for(repo)
        if ci is None:
            return {"repo": r, "versions": [],
                    "note": "code_index 未初始化（检查 config.storage.code_root）"}
        versions = ci.available_versions
        version_details = []
        for v in versions:
            info = ci.version_info(v)
            version_details.append({
                "version": v,
                "date": str(info.get("date") or ""),
                "commit": str(info.get("commit") or ""),
                "ref": str(info.get("ref") or ""),
                "commit_date": str(info.get("commit_date") or ""),
            })
        branches = ci.branches
        main_info = ci.version_info("main") if "main" in versions else None
        payload = {
            "repo": r,
            "versions": versions,
            # 旧字段兼容：versions 仍是版本字符串列表（client/SKILL 与旧测试依赖）；
            # 日期/commit 放 version_details；branches/main 给出分支与日期。
            "version_details": version_details,
            "branches": branches,
            "main": main_info,
            "note": ("预存版本源码快照（含 main 分支）；未列的版本请先运行 "
                     "scripts/build_repo_snapshots.py（多仓 profile）或旧脚本 "
                     "build_code_snapshots.py / build_vllm_snapshots.py"),
        }
        meta_path = ci.root / "meta.json"
        if meta_path.exists():
            try:
                meta = _json.loads(meta_path.read_text(encoding="utf-8"))
                if r.startswith(("fork:", "img:")):
                    payload["meta"] = meta
                elif isinstance(meta, dict):
                    # 多仓根 meta 的 versions/main/branches 已在上面结构化返回；
                    # 这里只留轻量来源信息（避免 client 把整份清单打印出来）。
                    payload["meta"] = {
                        k: v for k, v in meta.items()
                        if k not in ("versions", "main", "branches")
                    }
            except Exception:
                pass
        if r.startswith("fork:"):
            payload["note"] = ("fork 快照版本 = 镜像锁定 commit（SHA 前 12 位）；"
                               "预存请运行 scripts/build_fork_snapshots.py")
        elif r.startswith("img:"):
            payload["note"] = ("镜像插件源码快照（版本键 = 镜像 tag = "
                               f"{r[4:]}）；预存请运行 scripts/build_image_snapshots.py --tag {r[4:]}")
        elif r not in ("vllm-ascend", "vllm"):
            payload["note"] = ("预存版本源码快照（含 main 分支）；未列的版本请先运行 "
                               f"scripts/build_repo_snapshots.py --repo-id {r}")
        return payload

    @app.post("/code/search")
    def code_search(req: CodeSearchRequest):
        """代码仓检索：符号索引精确命中 → 关键词全文兜底；kind=msg 走报错字面量 LIKE 检索。

        - kind=msg：报错字面量索引（raise/assert/logger.error 字符串参数）子串检索，
          定位"报错文本来自哪段代码"（无需全文 grep）；
        - path：限定文件路径子串（--in-file）；per_version：每个版本各自收集命中，
          输出各版本行号便于对比"哪个版本引入/移动了该代码"；
        - repo=all：**vllm-ascend + vllm 联合检索**（2026-10 业务维护反馈：vllm 与 va
          拆开定位"缺哪边都不太好"——一次查两仓并标注来源，命中按 repo 分组）；
          配置了 code.repos 时自动纳入；fork:/img: 命名空间版本键不同，保持显式前缀检索。
        - 响应带 version/commit/date（能取到则填，取不到空串）；repo=all 的每个 part 也带。
        """
        repo = req.repo
        if repo == "all":
            return _code_search_multi(req)
        ci = _code_index_for(repo)
        if ci is None:
            raise HTTPException(status_code=503, detail="code_index 未初始化（运行 scripts/build_code_snapshots.py）")
        part = _code_search_one(ci, req)
        return {"mode": part["mode"], "symbol": req.keyword, "repo": repo or "vllm-ascend",
                "version": req.version, "commit": part.get("commit", ""),
                "date": part.get("date", ""), "hits": part["hits"]}

    def _code_search_one(ci, req) -> dict:
        """单仓检索（单仓与 repo=all 共用）：返回 mode/hits + commit/date。"""
        meta = _version_meta(ci, req.version)
        if req.kind == "msg":
            hits = _code_call(ci.search_messages, req.keyword, req.version, limit=req.limit or 20)
            return {"mode": "message_index", "hits": hits, **meta}
        symbols = _code_call(ci.search_symbols, req.keyword, req.version, limit=req.limit or 20,
                             kind=req.kind)
        if symbols and not req.per_version:
            return {"mode": "symbol_index", "hits": symbols, **meta}
        greps = _code_call(ci.grep, req.keyword, req.version, limit=req.limit or 20,
                           path_sub=req.path, per_version=bool(req.per_version))
        return {"mode": "grep_per_version" if req.per_version else "grep",
                "hits": greps, **meta}

    def _code_search_multi(req) -> dict:
        """repo=all：旧两仓 + 配置 profile 联合检索，结果按 repo 分组。"""
        results = []
        for rp in _all_repo_ids():
            try:
                ci = _code_index_for(rp)
            except HTTPException as e:
                results.append({"repo": rp, "note": str(e.detail), "hits": []})
                continue
            if ci is None:
                results.append({"repo": rp, "note": "code_index 未初始化", "hits": []})
                continue
            try:
                part = _code_search_one(ci, req)
            except HTTPException as e:
                # 某仓未建索引/版本未预存：不拖垮整个 all，标注该仓后继续
                results.append({"repo": rp, "note": str(e.detail), "hits": []})
                continue
            part["repo"] = rp
            results.append(part)
        # 顶层 commit/date：仅当所有仓都能取到且一致时才填（跨仓通常不同，留空避免误导）
        commits = [str(p.get("commit") or "") for p in results]
        dates = [str(p.get("date") or "") for p in results]
        commit = commits[0] if commits and all(commits) and len(set(commits)) == 1 else ""
        date = dates[0] if dates and all(dates) and len(set(dates)) == 1 else ""
        return {"mode": "multi_repo", "symbol": req.keyword, "repo": "all",
                "version": req.version, "commit": commit, "date": date,
                "results": results}

    @app.get("/code/file")
    def code_file(version: str, path: str, max_chars: int = 20000, repo: Optional[str] = None):
        """读取指定版本的源码文件片段（按需解压；截断时末尾带明确标记）。"""
        ci = _code_index_for(repo)
        if ci is None:
            raise HTTPException(status_code=503, detail="code_index 未初始化")
        text = _code_call(ci.read_file, version, path, max_chars)
        if text is None:
            raise HTTPException(status_code=404, detail=f"{version}:{path} 不存在（repo={repo or 'vllm-ascend'}）")
        meta = _version_meta(ci, version)
        return {"version": version, "repo": repo or "vllm-ascend", "path": path,
                "content": text, "commit": meta["commit"], "date": meta["date"]}

    def _split_repo_version(spec: str, default_repo: Optional[str]) -> tuple[Optional[str], str]:
        """端点内拆分：动态传入配置 profile id（支持 cann/hccl:0.18.0）。"""
        from .code_index import configured_repo_ids

        return split_repo_version(spec, default_repo, configured_repo_ids(cfg))

    @app.get("/code/diff")
    def code_diff(version1: str, version2: str, path: str,
                  keyword: Optional[str] = None, context: int = 3,
                  repo: Optional[str] = None):
        """精确 diff：同一文件在两个快照间的 unified diff（可跨命名空间）。

        - 同仓跨版本：`diff v0.22.1rc1 v0.23.0rc1 <path>` —— 定位"哪个版本引入/修改"；
        - 跨命名空间：版本参数带前缀，如 `diff img:glm5.2 vllm-ascend:0.23.0 <path>`
          —— "这个 0day 镜像的插件代码相对官方同基线改了什么"；
          `fork:{model}@{sha12}` 亦可与官方版本对比；
          多仓 profile 亦可带前缀（如 `cann/hccl:0.18.0` / `mooncake:main`）；
        - `--keyword` 只显示含关键词的差异行。
        - 响应带 version1/version2、commit1/commit2、date1/date2 与 versions 明细。
        """
        import difflib

        repo1, ver1 = _split_repo_version(version1, repo)
        repo2, ver2 = _split_repo_version(version2, repo)
        ci1 = _code_index_for(repo1)
        if ci1 is None:
            raise HTTPException(status_code=503, detail=f"code_index 未初始化（repo={repo1}）")
        ci2 = ci1 if repo2 == repo1 else _code_index_for(repo2)
        if ci2 is None:
            raise HTTPException(status_code=503, detail=f"code_index 未初始化（repo={repo2}）")
        # fork:{model} 未给 @sha：命名空间唯一版本时自动取用（0day 镜像通常只锁一个 SHA）
        for ci, rp, ver in ((ci1, repo1, ver1), (ci2, repo2, ver2)):
            if rp and rp.startswith("fork:") and not ver:
                vs = ci.available_versions
                if len(vs) == 1:
                    if ci is ci1:
                        repo1, ver1 = rp, vs[0]
                    else:
                        repo2, ver2 = rp, vs[0]
                else:
                    raise HTTPException(
                        status_code=400,
                        detail=f"{rp} 有多个版本 {vs}：请用 fork:{{model}}@{{sha12}} 指定",
                    )
        p1 = _code_call(ci1.find_file, ver1, path)
        p2 = _code_call(ci2.find_file, ver2, path)
        missing = [f"{r}:{v}" for r, v, p in ((repo1, ver1, p1), (repo2, ver2, p2)) if p is None]
        if missing:
            raise HTTPException(
                status_code=404,
                detail=f"未预存文件 {path}（缺失：{missing}）；"
                       f"repo={repo1 or 'vllm-ascend'} / {repo2 or 'vllm-ascend'}",
            )
        t1 = p1.read_text(encoding="utf-8", errors="replace").splitlines()
        t2 = p2.read_text(encoding="utf-8", errors="replace").splitlines()
        diff_lines = list(difflib.unified_diff(
            t1, t2, fromfile=f"{repo1 or 'vllm-ascend'}:{ver1}:{path}",
            tofile=f"{repo2 or 'vllm-ascend'}:{ver2}:{path}",
            n=context, lineterm=""))
        out: list[str] = []
        shown = 0
        for line in diff_lines:
            if line.startswith(("+++", "---", "@@")):
                out.append(line)  # 头部/块标记始终显示
            elif keyword and keyword.lower() not in line.lower():
                continue
            else:
                out.append(line)
                shown += 1
        m1 = _version_meta(ci1, ver1)
        m2 = _version_meta(ci2, ver2)
        r1 = repo1 or "vllm-ascend"
        r2 = repo2 or "vllm-ascend"
        return {
            "path": path, "v1": version1, "v2": version2,
            "repo": r1, "repo2": r2,
            # 单值 version/commit/date 取新侧（v2），便于统一消费；两侧明细见
            # version1/version2、commit1/commit2、date1/date2 与 versions。
            "version": ver2, "commit": m2["commit"], "date": m2["date"],
            "version1": ver1, "version2": ver2,
            "commit1": m1["commit"], "commit2": m2["commit"],
            "date1": m1["date"], "date2": m2["date"],
            "versions": [
                {"repo": r1, "version": ver1, "commit": m1["commit"], "date": m1["date"]},
                {"repo": r2, "version": ver2, "commit": m2["commit"], "date": m2["date"]},
            ],
            "lines1": len(t1), "lines2": len(t2), "keyword": keyword, "context": context,
            "diff": "\n".join(out),
            "note": f"无包含关键词 '{keyword}' 的差异行（v1/v2 该文件可能无差异）"
                    if shown == 0 and keyword else None,
        }
