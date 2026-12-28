#!/usr/bin/env osascript -l JavaScript
/**
 * 2026 年《最优化理论》课件自动按章合并脚本（macOS 原生 PDFKit，无损矢量复制）
 *
 * 功能：
 *   1. 自动扫描根目录包含 YYYY.M.D / YYYY.MM.DD 日期的 PDF 课件并按时间升序排列；
 *   2. 自动识别章节封面（第 X 章）及无封面新章续接（如 12.9 p.35 进入第 6 章），精准跨章拆分；
 *   3. 自动识别同章完整前缀覆盖更新（如 11.25 从 1/65 起完整覆盖 11.23），避免整段重复；
 *   4. 自动剔除首行为「作业」的内嵌习题页（与往年 opt_chapter*.pdf 纯净讲义格式一致）；
 *   5. 自动对跨周重复帧去重（按同帧号 + 同首行标题匹配，兼容 PDF 数学字体编码差异）；
 *   6. 自动依据各页页脚节名与 § 目录页重建 PDF 侧边栏书签（Outline）；
 *   7. 自动输出每章页数、剔除作业页明细、去重明细与缺失帧号区间报告。
 *
 * 用法：
 *   osascript -l JavaScript 作业与练习/2026秋作业/scripts/merge_ppts.js
 *   # 可选保留作业页：
 *   KEEP_HOMEWORK=1 osascript -l JavaScript 作业与练习/2026秋作业/scripts/merge_ppts.js
 */

ObjC.import('Foundation');
ObjC.import('PDFKit');
ObjC.import('stdlib');

const fm = $.NSFileManager.defaultManager;
const envDict = $.NSProcessInfo.processInfo.environment;
const envKeepHw = envDict.objectForKey('KEEP_HOMEWORK');
const KEEP_HOMEWORK = (!envKeepHw.isNil()) ? ObjC.unwrap(envKeepHw) === '1' : false;

const cwd = ObjC.unwrap(fm.currentDirectoryPath);
const args = $.NSProcessInfo.processInfo.arguments;
const scriptPath = ObjC.unwrap($.NSURL.fileURLWithPath(ObjC.unwrap(args.objectAtIndex(args.count - 1))).URLByStandardizingPath.path);
const hwDir = scriptPath.replace(/\/scripts\/merge_ppts\.js$/, '');
const rootDir = hwDir.replace(/\/作业与练习\/2026秋作业$/, '');
const outDir = rootDir + '/课件';

const CN_NUM = {
  '一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
  '六': 6, '七': 7, '八': 8, '九': 9, '十': 10
};
const NUM_CN = ['', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十'];

function parseDateKey(filename) {
  const m = filename.match(/(20\d{2})\.(\d{1,2})\.(\d{1,2})/);
  if (!m) return null;
  return `${m[1]}.${m[2].padStart(2, '0')}.${m[3].padStart(2, '0')}`;
}

function getLines(txt) {
  return txt.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
}

function parseFooter(txt) {
  const lines = getLines(txt);
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i];
    const m = line.match(/^(.*?)\s*(\d{1,3})\s*\/\s*(\d{2,3})$/);
    if (m) {
      let section = m[1].trim();
      const frame = parseInt(m[2], 10);
      const total = parseInt(m[3], 10);
      if (frame >= 1 && frame <= total && total <= 300) {
        if (!section && i > 0 && !lines[i - 1].startsWith('§')) {
          const cand = lines[i - 1];
          if (cand.length <= 24 && !/[。，：；=<>≤≥]/.test(cand)) {
            section = cand;
          }
        }
        return { section, frame, total, raw: `${frame} / ${total}` };
      }
    }
  }
  for (let i = lines.length - 1; i >= 0; i--) {
    const m = lines[i].match(/(\d{1,3})\s*\/\s*(\d{2,3})/);
    if (m) {
      const frame = parseInt(m[1], 10);
      const total = parseInt(m[2], 10);
      if (frame >= 1 && frame <= total && total <= 300) {
        return { section: '', frame, total, raw: `${frame} / ${total}` };
      }
    }
  }
  return { section: '', frame: null, total: null, raw: '' };
}

function detectChapterStart(txt) {
  const lines = getLines(txt);
  if (lines.length < 2) return null;
  const head = lines.slice(0, 6).join(' ');
  const m = head.match(/第([一二三四五六七八九十\d]+)章[：:\s]*([^\s]+)?/);
  if (!m) return null;
  const isCover = lines[0].includes('最优化理论') || head.includes('王晓') || head.includes('2026');
  if (!isCover) return null;
  const numStr = m[1];
  const chNum = CN_NUM[numStr] || parseInt(numStr, 10);
  const titleLine = lines.find(l => /第[一二三四五六七八九十\d]+章/.test(l)) || `第${numStr}章`;
  return { chNum, title: titleLine };
}

function isHomeworkSlide(txt) {
  const lines = getLines(txt);
  if (lines.length === 0) return false;
  return /^作业(\s*[（(].*[)）])?$/.test(lines[0]);
}

function isTocDividerSlide(txt) {
  const lines = getLines(txt);
  if (lines.length === 0) return false;
  return lines[0].startsWith('§');
}

function titleKey(txt) {
  const lines = getLines(txt);
  const first = lines[0] || '';
  // 仅保留中英文与数字以规避 PDF 数学符号编码差异
  return first.replace(/[^\u4e00-\u9fa5A-Za-z0-9]/g, '');
}

function normalizeForDup(txt) {
  return txt.replace(/\d{1,3}\s*\/\s*\d{2,3}/g, '').replace(/\s+/g, '');
}

function newChapterObj(chNum, title) {
  return {
    chNum,
    title,
    pages: [],
    hwExcluded: [],
    dupsRemoved: [],
    supersededFiles: [],
    framesSeen: [],
    maxFrameSeen: 0,
    lastFrameTotal: null
  };
}

// 1. 扫描根目录 2026 PDF 课件并按日期排序
const rawFiles = ObjC.unwrap(fm.contentsOfDirectoryAtPathError(rootDir, null))
  .map(x => ObjC.unwrap(x))
  .filter(x => x.endsWith('.pdf') && parseDateKey(x) !== null)
  .sort((a, b) => parseDateKey(a).localeCompare(parseDateKey(b)));

console.log(`发现 ${rawFiles.length} 份带日期的 2026 课件（KEEP_HOMEWORK=${KEEP_HOMEWORK}）：`);
rawFiles.forEach((f, idx) => console.log(`  [${String(idx + 1).padStart(2, ' ')}] ${parseDateKey(f)}  ${f}`));

// 2. 遍历全部页面，按章归类、前缀覆盖处理、剔除作业页、跨文件去重
const chapters = new Map();
let currentChapter = null;

for (const file of rawFiles) {
  const fullPath = rootDir + '/' + file;
  const doc = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(fullPath));
  if (!doc || Number(doc.pageCount) === 0) {
    console.log(`[WARN] 无法打开: ${file}`);
    continue;
  }
  const n = Number(doc.pageCount);
  for (let i = 0; i < n; i++) {
    const page = doc.pageAtIndex(i);
    const txt = page && page.string ? ObjC.unwrap(page.string) : '';
    const lines = getLines(txt);
    const firstLine = lines[0] || '';
    const footer = parseFooter(txt);

    // 2a. 检测带封面的新章或同章完整覆盖更新（如 11.25 从 1/65 完整覆盖 11.23）
    const chInfo = detectChapterStart(txt);
    if (chInfo) {
      if (chapters.has(chInfo.chNum)) {
        const oldCh = chapters.get(chInfo.chNum);
        const oldFiles = Array.from(new Set(oldCh.pages.map(p => p.file)));
        const fresh = newChapterObj(chInfo.chNum, chInfo.title);
        fresh.supersededFiles = oldFiles.concat(oldCh.supersededFiles);
        chapters.set(chInfo.chNum, fresh);
      } else {
        chapters.set(chInfo.chNum, newChapterObj(chInfo.chNum, chInfo.title));
      }
      currentChapter = chapters.get(chInfo.chNum);
    } else if (
      // 2b. 检测无封面页的新章续接（如 12.9 p.35: 上一章已至末帧，此处分母跳变且帧号重置为 <=2，首行为「本章内容」）
      currentChapter &&
      firstLine === '本章内容' &&
      footer.frame !== null && footer.frame <= 2 &&
      footer.total !== null &&
      currentChapter.lastFrameTotal !== null &&
      footer.total !== currentChapter.lastFrameTotal &&
      currentChapter.maxFrameSeen >= currentChapter.lastFrameTotal - 2
    ) {
      const nextNum = currentChapter.chNum + 1;
      const inferredTitle = nextNum === 6
        ? '第六章：随机一阶优化算法（续）'
        : `第${NUM_CN[nextNum] || nextNum}章`;
      if (!chapters.has(nextNum)) {
        chapters.set(nextNum, newChapterObj(nextNum, inferredTitle));
      }
      currentChapter = chapters.get(nextNum);
    }

    if (!currentChapter) {
      console.log(`[WARN] 跳过无所属章节的页面: ${file} p.${i + 1}`);
      continue;
    }

    if (footer.total) currentChapter.lastFrameTotal = footer.total;
    if (footer.frame !== null) {
      if (footer.frame > currentChapter.maxFrameSeen) currentChapter.maxFrameSeen = footer.frame;
    }

    // 2c. 跨文件重复帧检测（回看当前章尾部最多 6 页，规避数学字体 ToUnicode 编码差异）
    const norm = normalizeForDup(txt);
    const tKey = titleKey(txt);
    let dupMatch = null;
    if (!isTocDividerSlide(txt) && !chInfo) {
      const lookback = Math.min(6, currentChapter.pages.length);
      for (let b = 1; b <= lookback; b++) {
        const cand = currentChapter.pages[currentChapter.pages.length - b];
        if (cand.file === file) continue;
        const exactSame = norm.length > 30 && cand.norm === norm;
        const frameAndTitleSame =
          footer.frame !== null &&
          cand.footer.frame !== null &&
          footer.frame === cand.footer.frame &&
          tKey.length >= 3 &&
          tKey === cand.tKey;
        if (exactSame || frameAndTitleSame) {
          dupMatch = cand;
          break;
        }
      }
    }

    if (dupMatch) {
      currentChapter.dupsRemoved.push({
        file,
        srcPage: i + 1,
        frame: footer.raw,
        title: firstLine,
        dupOf: `${dupMatch.file} p.${dupMatch.srcPage}`
      });
      continue;
    }

    if (footer.frame !== null) {
      currentChapter.framesSeen.push({ frame: footer.frame, file, srcPage: i + 1, isHw: isHomeworkSlide(txt) });
    }

    // 2d. 剔除内嵌「作业」页
    if (!KEEP_HOMEWORK && isHomeworkSlide(txt)) {
      currentChapter.hwExcluded.push({
        file,
        srcPage: i + 1,
        frame: footer.raw,
        section: footer.section
      });
      continue;
    }

    currentChapter.pages.push({
      page,
      file,
      srcPage: i + 1,
      txt,
      norm,
      tKey,
      footer,
      isToc: isTocDividerSlide(txt),
      isCover: Boolean(chInfo)
    });
  }
}

// 3. 输出各章合并 PDF 并重建 PDF 书签
const sortedChNums = Array.from(chapters.keys()).sort((a, b) => a - b);
console.log('\n================ 章节合并结果 ================');

for (const chNum of sortedChNums) {
  const ch = chapters.get(chNum);
  const outDoc = $.PDFDocument.alloc.init;

  for (let idx = 0; idx < ch.pages.length; idx++) {
    outDoc.insertPageAtIndex(ch.pages[idx].page, idx);
  }

  // 从本章所有 § 目录页 / 本章内容页提取规范节名白名单，彻底避免正文末行与页脚粘连造成杂项书签
  const canonicalSections = [];
  const canonicalSet = new Set();
  for (let idx = 0; idx < ch.pages.length; idx++) {
    const item = ch.pages[idx];
    const lines = getLines(item.txt);
    for (const ln of lines) {
      const m = ln.match(/^§\s*(.+)$/);
      if (m) {
        const name = m[1].trim();
        if (name && !canonicalSet.has(name)) {
          canonicalSet.add(name);
          canonicalSections.push(name);
        }
      }
    }
  }
  // 按名称长度降序匹配，防止短节名误匹配长节名后缀
  const sortedCanonical = canonicalSections.slice().sort((a, b) => b.length - a.length);

  // 根据页脚节名首次出现位置自动重建节级书签（若前一页为 § 目录过渡页则指向该过渡页）
  const seenSections = new Set();
  const bookmarks = [];
  for (let idx = 0; idx < ch.pages.length; idx++) {
    const item = ch.pages[idx];
    if (item.isCover || item.isToc) continue;
    let rawSec = item.footer.section.replace(/\s*Fig\..*$/, '').trim();
    if (!rawSec) continue;
    let sec = '';
    if (sortedCanonical.length > 0) {
      for (const cand of sortedCanonical) {
        if (rawSec === cand || rawSec.endsWith(cand)) {
          sec = cand;
          break;
        }
      }
    } else if (!/[。？！：；•]/.test(rawSec) && rawSec.length <= 24) {
      sec = rawSec;
    }
    if (!sec || seenSections.has(sec)) continue;
    seenSections.add(sec);
    let targetIdx = idx;
    if (idx > 0 && ch.pages[idx - 1].isToc) {
      targetIdx = idx - 1;
    }
    bookmarks.push({ label: sec, pageIdx: targetIdx });
  }

  if (bookmarks.length > 0) {
    const outlineRoot = $.PDFOutline.alloc.init;
    for (let b = 0; b < bookmarks.length; b++) {
      const bm = bookmarks[b];
      const child = $.PDFOutline.alloc.init;
      child.label = bm.label;
      const targetPage = outDoc.pageAtIndex(bm.pageIdx);
      const bounds = targetPage.boundsForBox($.kPDFDisplayBoxMediaBox);
      const dest = $.PDFDestination.alloc.initWithPageAtPoint(targetPage, $.NSMakePoint(0, bounds.size.height));
      child.destination = dest;
      outlineRoot.insertChildAtIndex(child, b);
    }
    outDoc.outlineRoot = outlineRoot;
  }

  const outPath = `${outDir}/opt_chapter${chNum}.pdf`;
  const ok = outDoc.writeToFile(outPath);

  // 统计缺失帧号区间
  const frameNums = Array.from(new Set(ch.framesSeen.map(x => x.frame))).sort((a, b) => a - b);
  const gaps = [];
  if (frameNums.length > 0 && frameNums[0] > 1) {
    gaps.push(`1–${frameNums[0] - 1}（章首缺页/无封面）`);
  }
  for (let k = 1; k < frameNums.length; k++) {
    if (frameNums[k] > frameNums[k - 1] + 1) {
      gaps.push(`${frameNums[k - 1] + 1}–${frameNums[k] - 1}`);
    }
  }
  if (ch.lastFrameTotal && frameNums.length > 0 && frameNums[frameNums.length - 1] < ch.lastFrameTotal) {
    gaps.push(`${frameNums[frameNums.length - 1] + 1}–${ch.lastFrameTotal}（章末待补）`);
  }

  console.log(`\n[opt_chapter${chNum}.pdf] ${ch.title}`);
  console.log(`  写入成功: ${ok} | 输出页数: ${Number(outDoc.pageCount)}`);
  if (ch.supersededFiles.length > 0) {
    console.log(`  已被新版完整覆盖的旧文件: ${ch.supersededFiles.join(', ')}`);
  }
  console.log(`  剔除作业页 (${ch.hwExcluded.length}): ${ch.hwExcluded.map(x => `${x.file} p.${x.srcPage} [${x.frame}]`).join('; ') || '无'}`);
  console.log(`  去重页面 (${ch.dupsRemoved.length}): ${ch.dupsRemoved.map(x => `${x.file} p.${x.srcPage} [${x.frame}] "${x.title}" (同 ${x.dupOf})`).join('; ') || '无'}`);
  console.log(`  重建书签 (${bookmarks.length}): ${bookmarks.map(b => `${b.label}(p.${b.pageIdx + 1})`).join(' | ')}`);
  console.log(`  缺失帧检测: ${gaps.length > 0 ? gaps.join(', ') : '无缺失（完整）'}`);
}
