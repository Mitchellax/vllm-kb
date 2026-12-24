"""向量库 lane 列回填（检索分道的一次性迁移）。

背景：检索分道（docs/analysis/design-retrieval-layering.md）要求向量表带 lane
结构化列（召回侧下推过滤）。新构建的表自动带列（vectorstore._row）；**旧库**
没有该列——检索层会退化为"扩容召回 + 后过滤"（正确但浪费召回席位），跑本脚本
一次性回填后恢复下推。

用法（建议先停 serve_api——与建图同级的数据写操作）：
    python scripts/backfill_lane.py [--config config.json]

流程（幂等）：
    1. 表已有 lane 列 → 只统计分布并退出；
    2. add_columns 加 lane 默认 'case'；
    3. update 按 meta_json 的 source_type 前缀把 doc_* 行改为 'reference'。

列值按 meta_json 的 `"source_type": "doc_` 子串判定（json.dumps 默认空格格式）；
派生规则与 config.lane_for_source_type 一致。回填不触碰向量列，不重嵌。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vllm_kb.config import AppConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="向量库 lane 列回填（检索分道迁移）")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = AppConfig.load(args.config, require_keys=False)
    from vllm_kb.vectorstore import LanceDBVectorStore

    store = LanceDBVectorStore(cfg.resolve(cfg.storage.lancedb_path))
    if store._table is None:
        print("[lane] 向量表为空（尚无数据），首次构建会自动带 lane 列，无需回填")
        return 0
    tbl = store._table
    if "lane" in tbl.schema.names:
        rows = tbl.to_arrow().select(["lane"]).to_pylist()
        dist: dict[str, int] = {}
        for r in rows:
            v = r["lane"] if isinstance(r, dict) else r
            dist[v] = dist.get(v, 0) + 1
        print(f"[lane] lane 列已存在，当前分布: {dist}——无需回填")
        return 0

    total = tbl.count_rows()
    print(f"[lane] 回填 {total} 行：add_columns(默认 case) → update(doc_* → reference)")
    tbl.add_columns({"lane": "'case'"})
    # update 的 values 是普通值（非 SQL 字面量），where 支持 contains 函数
    tbl.update(where="contains(meta_json, '\"source_type\": \"doc_')",
               values={"lane": "reference"})
    rows = tbl.to_arrow().select(["lane"]).to_pylist()
    dist: dict[str, int] = {}
    for r in rows:
        v = r["lane"] if isinstance(r, dict) else r
        dist[v] = dist.get(v, 0) + 1
    print(f"[lane] 回填完成，分布: {dist}")
    if dist.get("reference", 0) == 0:
        print("[lane] 提示：reference 行数为 0——库里可能没有 doc_* 文档（业务来源未导入）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
