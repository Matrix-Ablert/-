#!/usr/bin/env bash
set -euo pipefail

# 2026 年《最优化理论》课件合并 + 分章/汇总打印 PDF 一键构建脚本
# 用法：
#   bash 作业与练习/2026秋作业/scripts/build_all.sh                  # 合并全部章节 PPT 并编译分章与汇总 PDF
#   KEEP_HOMEWORK=1 bash 作业与练习/2026秋作业/scripts/build_all.sh  # 章节 PPT 中保留原作业页

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${OUT_DIR}/../.." && pwd)"
TEX_DIR="${OUT_DIR}/tex"
BUILD_DIR="/tmp/opt26_texbuild"

echo "=== [1/2] 合并章节课件 PDF ==="
cd "${ROOT_DIR}"
osascript -l JavaScript "${SCRIPT_DIR}/merge_ppts.js"

echo ""
echo "=== [2/2] 使用 XeLaTeX 编译全部习题与解答 PDF ==="
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

XELATEX_BIN="$(command -v xelatex || echo /Library/TeX/texbin/xelatex)"
if [[ ! -x "${XELATEX_BIN}" ]]; then
  echo "[ERROR] 未找到 xelatex，请确认已安装 TeX Live / MacTeX。" >&2
  exit 1
fi

for texfile in "${TEX_DIR}"/*.tex; do
  base="$(basename "${texfile}" .tex)"
  case "${base}" in
    all_homeworks_print)
      out_name="最优化理论2026_历次作业题目汇总_打印版.pdf"
      ;;
    all_homeworks_solution)
      out_name="最优化理论2026_历次作业答案汇总.pdf"
      ;;
    *)
      out_name="${base}.pdf"
      ;;
  esac
  echo "  -> 编译 ${base}.tex => ${out_name} ..."
  "${XELATEX_BIN}" -interaction=nonstopmode -halt-on-error -output-directory="${BUILD_DIR}" "${texfile}" > "${BUILD_DIR}/${base}_pass1.log"
  "${XELATEX_BIN}" -interaction=nonstopmode -halt-on-error -output-directory="${BUILD_DIR}" "${texfile}" > "${BUILD_DIR}/${base}_pass2.log"
  cp "${BUILD_DIR}/${base}.pdf" "${OUT_DIR}/${out_name}"
  if grep -q "Overfull \\\\hbox" "${BUILD_DIR}/${base}_pass2.log"; then
    echo "     [提示] ${base}.tex 存在 Overfull hbox："
    grep "Overfull \\\\hbox" "${BUILD_DIR}/${base}_pass2.log" | sed 's/^/       /'
  fi
done

echo ""
echo "全部构建完成！输出目录：${OUT_DIR}"
