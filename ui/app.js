"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const chatBody = $("#chatBody");
const turns = [];
const riskFindings = [];
const reviewRuns = [];
let sessionId = null;
let latestReview = null;
let evidenceById = new Map();

async function apiRequest(path, options = {}) {
  const response = await fetch(path, options);
  let payload = {};
  try { payload = await response.json(); } catch { /* A non-JSON error is handled below. */ }
  if (!response.ok) {
    const detail = payload.detail;
    const message = typeof detail === "string"
      ? detail
      : detail?.message || detail?.detail || `Request failed (${response.status}).`;
    throw new Error(message);
  }
  return payload;
}

function escapeHTML(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[char]);
}

function toast(message) {
  const element = $("#toast");
  element.textContent = message;
  element.classList.add("show");
  clearTimeout(window.toastTimer);
  window.toastTimer = setTimeout(() => element.classList.remove("show"), 2600);
}

function downloadBlob(filename, contents, type) {
  const blob = new Blob([contents], { type });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  toast("Summary downloaded for this session");
}

function downloadText(filename, contents) {
  downloadBlob(filename, contents, "text/markdown;charset=utf-8");
}

function currentReviewPerspective() {
  return $("#reviewMode").value === "neutral"
    ? "Neutral review"
    : $("#reviewingParty").value.trim() || "Not set";
}

function visibleChat() {
  return $$(".msg", chatBody).map((message) => {
    const role = message.classList.contains("user") ? "Question" : "EGLR-HV";
    const content = $(".bubble", message)?.innerText.replace(/\s+/g, " ").trim() || "";
    return `${role}: ${content}`;
  }).join("\n\n");
}

function contractSummaryText() {
  const findings = riskFindings.length
    ? riskFindings.map((risk, index) => [
      `### Finding ${index + 1}: ${risk.type}`,
      `- **Level:** ${risk.level}`,
      `- **Score:** ${risk.score}/100 (uncalibrated review-priority heuristic; not a probability)`,
      `- **Explanation:** ${risk.note}`,
      `- **Evidence:** ${risk.citedPassages.map((passage) => `${passage.document_name}: ${passage.passage}`).join(" | ")}`,
    ].join("\n")).join("\n\n")
    : "No evidence-linked risk findings were returned for this session.";

  return `# Contract Review Summary\n\n**Document:** ${$("#contractName").textContent}\n**Review perspective:** ${currentReviewPerspective()}\n**Session:** ${sessionId ? "Temporary API session" : "No contract uploaded"}\n\n## Risk findings\n\n${findings}\n\nRisk scores are uncalibrated heuristic review-priority scores, not probabilities of legal harm or legal correctness. Human review is recommended.`;
}

function doChatDownload() {
  downloadText(
    "eglr-session-chat-summary.md",
    `# Current Session Chat Summary\n\n**Contract:** ${$("#contractName").textContent}\n**Storage:** Generated from the current in-browser session.\n\n## Conversation and answer-level risk notes\n\n${visibleChat()}\n\n> Mockup content only. No live model response or document retrieval was used.`,
  );
}

function doContractDownload() {
  downloadText("eglr-contract-summary.md", contractSummaryText());
}

let exportTarget = "chat";
const exportDialog = $("#exportDialog");

function openExportDialog(target) {
  exportTarget = target;
  const chat = target === "chat";
  $("#exportTitle").textContent = chat ? "Export chat summary" : "Export contract summary";
  $("#exportDescription").textContent = chat
    ? "Download this session’s questions, answers, and answer-level risk notes."
    : "Download the contract overview and its evidence-linked risk findings.";
  exportDialog.showModal();
}

$("#downloadChat").addEventListener("click", () => openExportDialog("chat"));
$("#downloadChatSide").addEventListener("click", () => openExportDialog("chat"));
$("#downloadContract").addEventListener("click", () => openExportDialog("contract"));
$("#downloadContractSide").addEventListener("click", () => openExportDialog("contract"));
$("#closeExport").addEventListener("click", () => exportDialog.close());

function selectedSummary() {
  return exportTarget === "chat"
    ? {
      name: "eglr-session-chat-summary",
      title: "EGLR-HV Session Chat Summary",
      text: `# Current Session Chat Summary\n\n**Contract:** ${$("#contractName").textContent}\n**Storage:** Generated from this browser session.\n\n## Conversation and answer-level risk notes\n\n${visibleChat()}\n\n> Automated NLI results are support signals and do not establish legal correctness. Risk scores are uncalibrated review-priority heuristics.`,
    }
    : {
      name: "eglr-contract-summary",
      title: "EGLR-HV Contract Review Summary",
      text: contractSummaryText(),
    };
}

function markdownToHTML(markdown) {
  const escape = (value) => escapeHTML(value)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
  const output = [];
  let listOpen = false;
  for (const line of markdown.split(/\r?\n/)) {
    if (/^\s*[-*]\s+/.test(line)) {
      if (!listOpen) { output.push("<ul>"); listOpen = true; }
      output.push(`<li>${escape(line.replace(/^\s*[-*]\s+/, ""))}</li>`);
      continue;
    }
    if (listOpen) { output.push("</ul>"); listOpen = false; }
    if (!line.trim()) continue;
    if (line.startsWith("### ")) output.push(`<h3>${escape(line.slice(4))}</h3>`);
    else if (line.startsWith("## ")) output.push(`<h2>${escape(line.slice(3))}</h2>`);
    else if (line.startsWith("# ")) output.push(`<h1>${escape(line.slice(2))}</h1>`);
    else if (line.startsWith("> ")) output.push(`<blockquote>${escape(line.slice(2))}</blockquote>`);
    else output.push(`<p>${escape(line)}</p>`);
  }
  if (listOpen) output.push("</ul>");
  return output.join("\n");
}

function printAsPDF(title, markdown) {
  const printWindow = window.open("", "_blank");
  if (!printWindow) {
    toast("Allow the print window to open, then choose Save as PDF.");
    return;
  }
  printWindow.document.open();
  printWindow.document.write(`<!doctype html><html lang="en"><head><meta charset="utf-8"><title>${escapeHTML(title)}</title><style>
    body{font:11pt/1.55 Arial,sans-serif;color:#182230;max-width:800px;margin:40px auto;padding:0 28px}h1{font:700 22pt Georgia,serif;border-bottom:2px solid #d4af37;padding-bottom:10px}h2{font:700 15pt Georgia,serif;margin-top:24px}h3{font:700 12pt Georgia,serif;margin-top:18px}p,li{white-space:pre-wrap}blockquote{border-left:3px solid #d4af37;padding:8px 14px;color:#536174;background:#f6f3ed}code{font-family:monospace}strong{font-weight:700}@media print{body{margin:18mm auto;padding:0}}
  </style></head><body>${markdownToHTML(markdown)}<script>window.addEventListener('load',()=>setTimeout(()=>window.print(),250));<\/script></body></html>`);
  printWindow.document.close();
}

function xmlEscape(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;" })[char]);
}

function markdownParagraphs(markdown) {
  return markdown.split(/\r?\n/).filter((line) => line.trim()).map((line) => {
    let text = line.trim().replace(/^#{1,3}\s+/, "").replace(/^[-*]\s+/, "").replace(/^>\s+/, "").replace(/\*\*/g, "").replace(/`/g, "");
    const heading = /^#{1,3}\s+/.test(line.trim());
    const style = heading ? "<w:pPr><w:pStyle w:val=\"Heading1\"/></w:pPr>" : "";
    return `<w:p>${style}<w:r><w:t xml:space="preserve">${xmlEscape(text)}</w:t></w:r></w:p>`;
  }).join("");
}

function crc32(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1));
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function makeStoredZip(files) {
  const encoder = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;
  const write16 = (view, position, value) => view.setUint16(position, value, true);
  const write32 = (view, position, value) => view.setUint32(position, value >>> 0, true);

  for (const [name, content] of files) {
    const filename = encoder.encode(name);
    const data = encoder.encode(content);
    const checksum = crc32(data);
    const local = new Uint8Array(30 + filename.length + data.length);
    const lv = new DataView(local.buffer);
    write32(lv, 0, 0x04034b50); write16(lv, 4, 20); write16(lv, 6, 0x0800);
    write16(lv, 8, 0); write16(lv, 10, 0); write16(lv, 12, 0);
    write16(lv, 10, 0); write16(lv, 12, 0x21);
    write32(lv, 14, checksum); write32(lv, 18, data.length); write32(lv, 22, data.length);
    write16(lv, 26, filename.length); write16(lv, 28, 0);
    local.set(filename, 30); local.set(data, 30 + filename.length);
    localParts.push(local);

    const central = new Uint8Array(46 + filename.length);
    const cv = new DataView(central.buffer);
    write32(cv, 0, 0x02014b50); write16(cv, 4, 20); write16(cv, 6, 20);
    write16(cv, 8, 0x0800); write16(cv, 10, 0); write16(cv, 12, 0); write16(cv, 14, 0x21);
    write32(cv, 16, checksum); write32(cv, 20, data.length); write32(cv, 24, data.length);
    write16(cv, 28, filename.length); write16(cv, 30, 0); write16(cv, 32, 0);
    write16(cv, 34, 0); write16(cv, 36, 0); write32(cv, 38, 0); write32(cv, 42, offset);
    central.set(filename, 46); centralParts.push(central);
    offset += local.length;
  }

  const centralSize = centralParts.reduce((total, part) => total + part.length, 0);
  const end = new Uint8Array(22);
  const ev = new DataView(end.buffer);
  write32(ev, 0, 0x06054b50); write16(ev, 4, 0); write16(ev, 6, 0);
  write16(ev, 8, files.length); write16(ev, 10, files.length);
  write32(ev, 12, centralSize); write32(ev, 16, offset); write16(ev, 20, 0);
  return new Blob([...localParts, ...centralParts, end], { type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document" });
}

function downloadDOCX(filename, title, markdown) {
  const documentXML = `<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:pPr><w:pStyle w:val="Title"/></w:pPr><w:r><w:t>${xmlEscape(title)}</w:t></w:r></w:p>${markdownParagraphs(markdown)}<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr></w:body></w:document>`;
  const files = [
    ["[Content_Types].xml", `<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>`],
    ["_rels/.rels", `<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>`],
    ["word/document.xml", documentXML],
    ["word/_rels/document.xml.rels", `<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"></Relationships>`],
  ];
  const blob = makeStoredZip(files);
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  toast("Editable Word summary downloaded");
}

$("#exportDialog").addEventListener("click", (event) => {
  if (event.target === exportDialog) exportDialog.close();
});
$$('[data-export-format]').forEach((button) => button.addEventListener("click", () => {
  const summary = selectedSummary();
  const format = button.dataset.exportFormat;
  exportDialog.close();
  if (format === "md") downloadText(`${summary.name}.md`, summary.text);
  if (format === "pdf") printAsPDF(summary.title, summary.text);
  if (format === "docx") downloadDOCX(`${summary.name}.docx`, summary.title, summary.text);
}));

function selectEvidence(evidenceId) {
  const caption = $("#evidenceCaption");
  const evidence = evidenceById.get(evidenceId);
  if (!evidence) {
    caption.textContent = "This passage is not part of the latest review response.";
    return;
  }

  $$(".cite").forEach((citation) => citation.classList.toggle(
    "selected",
    citation.dataset.evidenceId === evidenceId,
  ));
  const start = evidence.char_start == null ? "" : ` · characters ${evidence.char_start}–${evidence.char_end}`;
  const pages = Array.isArray(evidence.pages) ? evidence.pages : [];
  const page = pages.length ? pages[0] : null;
  const pdfUrl = sessionId && page
    ? `/session/${encodeURIComponent(sessionId)}/document.pdf#page=${encodeURIComponent(page)}`
    : null;
  const pdfLink = pdfUrl
    ? `<a class="pdf-page-link" href="${pdfUrl}" target="_blank" rel="noopener noreferrer">Open original PDF at page ${page} ↗</a>`
    : `<div class="doc-type">PDF page metadata unavailable · extracted source text</div>`;
  $("#docView").innerHTML = `<h3 class="doc-head">${escapeHTML(evidence.document_name)}</h3><div class="doc-type">Cited source passage · ${page ? `PDF page ${page}` : "contract-scoped"}</div>${pdfLink}<div class="doc-rule"></div><p class="doc-paragraph"><span class="highlight flash">${escapeHTML(evidence.text)}</span></p><div class="doc-footer">Evidence ID · ${escapeHTML(evidence.evidence_id)}${pages.length > 1 ? ` · pages ${escapeHTML(pages.join(", "))}` : ""}</div>`;
  $("#pagePill").textContent = page ? `PDF PAGE ${page}` : `SOURCE · ${evidence.evidence_id}`;
  caption.textContent = `Selected source: ${evidence.document_name}${page ? ` · PDF page ${page}` : ""}${start}`;
  $("#docView").scrollTo({ top: 0, behavior: "smooth" });
}

document.addEventListener("click", (event) => {
  const citation = event.target.closest(".cite");
  if (citation?.dataset.evidenceId) selectEvidence(citation.dataset.evidenceId);

  const verifyButton = event.target.closest(".verify-button");
  if (verifyButton) verifyReviewClaims(verifyButton);

  const suggestion = event.target.closest(".suggestion");
  if (suggestion) {
    $("#questionInput").value = suggestion.textContent.trim();
    $("#questionInput").focus();
  }
});

function riskCardMarkup(risk, compact = false) {
  const scoreText = risk.score == null ? "N/A" : `${risk.score}<small> / 100</small>`;
  const riskTitle = risk.title || risk.type;
  const evidence = risk.citedPassages?.length
    ? risk.citedPassages.map((passage) => `<button type="button" class="cite" data-evidence-id="${escapeHTML(passage.evidence_id)}">Evidence · ${escapeHTML(passage.document_name)} ↗</button>`).join(" ")
    : `<span class="no-evidence">No cited passage was returned</span>`;

  if (compact) {
    return `<details class="answer-risk" open data-level="${escapeHTML(risk.level)}">
      <summary><span>${escapeHTML(riskTitle)} risk</span><span class="summary-score">${escapeHTML(risk.level)} · ${risk.score == null ? "N/A" : `${escapeHTML(risk.score)}/100`}</span></summary>
      <div class="answer-risk-content">
        <div class="answer-risk-meta"><span><b>TERM</b> ${escapeHTML(riskTitle)}</span><span><b>TYPE</b> ${escapeHTML(risk.type)}</span><span><b>LEVEL</b> ${escapeHTML(risk.level)}</span><span><b>SCORE</b> ${risk.score == null ? "N/A" : `${escapeHTML(risk.score)}/100`}</span></div>
        <p class="answer-risk-note">${escapeHTML(risk.note)}</p>${evidence}
        <div class="risk-disclaimer"><strong>Heuristic only.</strong> ${escapeHTML(risk.scoreDefinition || "Score is uncalibrated and is not a probability of legal harm.")}</div>
      </div>
    </details>`;
  }

  return `<article class="risk-card" data-level="${escapeHTML(risk.level)}">
    <div class="risk-top"><div><div class="risk-label">Risk finding · ${escapeHTML(risk.perspective || "review perspective")}</div><div class="risk-kind">${escapeHTML(riskTitle)}</div><div class="risk-label">${escapeHTML(risk.type)}</div></div><div class="risk-level" data-level="${escapeHTML(String(risk.level).toUpperCase())}"><i></i><span>${escapeHTML(risk.level)}</span></div></div>
    ${risk.question ? `<div class="risk-question">Question: ${escapeHTML(risk.question)}</div>` : ""}
    <div class="risk-detail"><div><div class="risk-label">Review-priority score</div><div class="risk-score">${scoreText}</div></div><div class="risk-note">${escapeHTML(risk.note)}</div></div>
    <div class="risk-evidence">${evidence}</div>
    <div class="risk-disclaimer"><strong>Heuristic only.</strong> ${escapeHTML(risk.scoreDefinition || "Uncalibrated review-priority score; not a probability of legal harm.")} Human review recommended.</div>
  </article>`;
}

function addRiskToRegister(risk, question) {
  if (!risk) return;
  const record = { ...risk, question };
  riskFindings.push(record);
  const card = document.createElement("div");
  card.innerHTML = riskCardMarkup(record);
  $(".register-empty", $("#riskRegister"))?.remove();
  $("#riskRegister").append(card.firstElementChild);
  updateOverview();
}

function updateOverview() {
  const reviews = turns
    .filter((turn) => turn.kind === "assistant" && turn.answerData?.response)
    .map((turn) => turn.answerData.response);
  const claims = reviews.flatMap((response) => response.review.atomic_claims || []);
  const verificationFlags = reviews
    .flatMap((response) => response.verified_propositions || [])
    .filter((item) => ["Unsupported", "Partially Supported"].includes(item.groundedness?.groundedness));

  $("#highRiskCount").textContent = String(riskFindings.filter((risk) => risk.level === "High").length).padStart(2, "0");
  $("#mediumRiskCount").textContent = String(riskFindings.filter((risk) => risk.level === "Medium").length).padStart(2, "0");
  $("#evidenceClaimCount").textContent = String(claims.filter((claim) => claim.cited_evidence_ids?.length).length).padStart(2, "0");
  $("#verificationFlagCount").textContent = String(verificationFlags.length).padStart(2, "0");
}

const finePointer = matchMedia("(pointer:fine)").matches
  && !matchMedia("(prefers-reduced-motion: reduce)").matches;

if (finePointer) {
  document.body.classList.add("cursor-enabled");
  const cursor = $("#customCursor");
  const canvas = $("#cursorRibbon");
  const context = canvas.getContext("2d", { alpha: true });
  const points = [];
  const maxAge = 560;
  let width = 0;
  let height = 0;
  let pixelRatio = 1;
  let frameId = 0;
  let visible = false;
  const now = () => performance.now();

  function resizeRibbon() {
    pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = Math.round(width * pixelRatio);
    canvas.height = Math.round(height * pixelRatio);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  }

  function setCursorPosition(x, y) {
    cursor.style.left = `${x}px`;
    cursor.style.top = `${y}px`;
  }

  function ribbonPath(offsetX, offsetY) {
    const path = new Path2D();
    const shifted = points.map((point) => ({ x: point.x + offsetX, y: point.y + offsetY }));
    const oldest = shifted[shifted.length - 1];
    path.moveTo(oldest.x, oldest.y);
    for (let i = shifted.length - 2; i >= 0; i -= 1) {
      const point = shifted[i];
      const next = shifted[i - 1] || point;
      const midX = (point.x + next.x) / 2;
      const midY = (point.y + next.y) / 2;
      path.quadraticCurveTo(point.x, point.y, midX, midY);
    }
    const newest = shifted[0];
    path.lineTo(newest.x, newest.y);
    return path;
  }

  function drawRibbon(timestamp) {
    frameId = 0;
    context.clearRect(0, 0, width, height);
    while (points.length && timestamp - points[points.length - 1].time > maxAge) points.pop();

    if (visible && points.length > 1 && !document.body.classList.contains("native-cursor-active")) {
      const head = points[0];
      const tail = points[points.length - 1];
      const dx = head.x - tail.x;
      const dy = head.y - tail.y;
      const length = Math.hypot(dx, dy) || 1;
      const normalX = -dy / length;
      const normalY = dx / length;
      const age = Math.max(0, timestamp - head.time);
      const fade = Math.max(0, 1 - age / maxAge);
      const gradient = context.createLinearGradient(tail.x, tail.y, head.x, head.y);
      gradient.addColorStop(0, "rgba(104,213,233,0)");
      gradient.addColorStop(0.52, "rgba(104,213,233,0.28)");
      gradient.addColorStop(1, "rgba(226,185,111,0.55)");

      context.lineCap = "round";
      context.lineJoin = "round";
      context.globalAlpha = fade;
      context.strokeStyle = gradient;
      context.shadowBlur = 9;
      context.shadowColor = "rgba(104,213,233,0.28)";
      context.lineWidth = 4.2;
      context.stroke(ribbonPath(0, 0));

      context.shadowBlur = 6;
      context.lineWidth = 1.55;
      context.strokeStyle = "rgba(128,224,236,0.58)";
      context.stroke(ribbonPath(normalX * 2.8, normalY * 2.8));
      context.lineWidth = 1.25;
      context.strokeStyle = "rgba(226,185,111,0.48)";
      context.stroke(ribbonPath(-normalX * 2.8, -normalY * 2.8));

      context.globalAlpha = 1;
      context.shadowBlur = 0;
    }

    if (visible && points.length) frameId = requestAnimationFrame(drawRibbon);
  }

  resizeRibbon();

  document.addEventListener("pointermove", (event) => {
    if (event.pointerType !== "mouse" && event.pointerType !== "pen") return;
    const x = event.clientX;
    const y = event.clientY;
    const time = now();
    if (document.body.classList.contains("native-cursor-active")) return;

    if (!visible) {
      visible = true;
      canvas.style.opacity = "1";
      cursor.style.opacity = "1";
      points.length = 0;
    }

    const last = points[0];
    if (!last || Math.hypot(x - last.x, y - last.y) > 1.2) {
      points.unshift({ x, y, time });
      if (points.length > 34) points.length = 34;
    } else {
      last.time = time;
    }

    setCursorPosition(x, y);
    cursor.classList.toggle("hover", Boolean(event.target.closest("button,a,.cite,select")));
    if (!frameId) frameId = requestAnimationFrame(drawRibbon);
  }, { passive: true });

  window.addEventListener("resize", resizeRibbon, { passive: true });
  document.addEventListener("pointerleave", () => {
    visible = false;
    cursor.style.opacity = "0";
    canvas.style.opacity = "0";
    points.length = 0;
    if (frameId) cancelAnimationFrame(frameId);
    frameId = 0;
    context.clearRect(0, 0, width, height);
  });
}

function escapeText(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

let searchScope = "contract";

function setSearchScope(scope) {
  searchScope = scope;
  const globalMode = scope === "global";
  $$(".scope-button").forEach((button) => button.classList.toggle("active", button.dataset.scope === scope));
  $("#scopeNote").hidden = !globalMode;
  $("#conversationSubtitle").textContent = globalMode
    ? "Corpus comparison · independent reference examples"
    : "Contract search · current uploaded PDF only";
  $("#questionInput").placeholder = globalMode
    ? "Search the corpus for comparable clause examples…"
    : "Ask a question about this contract…";
  $("#questionInput").setAttribute("aria-label", globalMode
    ? "Search the global corpus for comparable clause examples"
    : "Ask about this contract");
  $("#composerScopeHint").textContent = globalMode
    ? "Reference examples only · excluded from contract answers, risk findings, and /verify"
    : "Answers and risk findings use this uploaded contract only";
  $(".review-perspective").hidden = globalMode;
  $(".suggestions").hidden = globalMode;
  const emptyState = $("#chatEmpty");
  if (emptyState) {
    emptyState.textContent = globalMode
      ? "Search the frozen benchmark corpus for separately cited examples from other contracts."
      : "Upload a PDF, choose a review perspective, and ask a question to start a contract-scoped review.";
  }
}

$$('.scope-button').forEach((button) => button.addEventListener("click", () => setSearchScope(button.dataset.scope)));

function addMessage(kind, text, answerData) {
  const wrapper = document.createElement("div");
  wrapper.className = `msg ${kind}`;
  const avatar = document.createElement("div");
  avatar.className = "msg-avatar";
  avatar.textContent = kind === "user" ? "AR" : "§";
  const content = document.createElement("div");
  content.className = "msg-content";
  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.textContent = `${kind === "user" ? "YOU" : "EGLR-HV"} · JUST NOW`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (kind === "user") {
    bubble.textContent = text;
  } else if (answerData?.error) {
    bubble.textContent = `${answerData.globalError ? "Global corpus comparison" : "Review"} could not be completed: ${answerData.error}`;
  } else {
    const response = answerData.response;
    const review = response.review;
    bubble.textContent = review.review_summary;

    review.atomic_claims.forEach((claim) => {
      const verified = response.verified_propositions.find((item) => item.claim === claim.claim);
      const status = verified?.groundedness?.groundedness || "Unverifiable";
      const line = document.createElement("div");
      line.className = `claim-line ${status === "Partially Supported" || status === "Unsupported" ? "partial" : ""}`;
      const citations = claim.cited_evidence_ids
        .map((id) => evidenceById.get(id))
        .filter(Boolean)
        .map((item) => `<button type="button" class="cite" data-evidence-id="${escapeHTML(item.evidence_id)}">${escapeHTML(item.document_name)} · ${escapeHTML(item.evidence_id)} ↗</button>`)
        .join(" ");
      line.innerHTML = `<span class="claim-status">${escapeHTML(status.toUpperCase())}</span><span>${escapeHTML(claim.claim)} ${citations}</span>`;
      bubble.append(line);
    });

    const findings = review.risk_findings.map((finding) => ({
      type: finding.risk_type,
      title: finding.title || finding.risk_type,
      level: finding.risk_level,
      score: finding.risk_score,
      scoreDefinition: finding.score_definition,
      note: finding.explanation,
      perspective: finding.reviewing_party,
      citedPassages: finding.cited_passages,
    }));
    if (findings.length) {
      findings.forEach((risk) => {
        bubble.insertAdjacentHTML("beforeend", riskCardMarkup(risk, true));
        addRiskToRegister(risk, text);
      });
    } else {
      const note = document.createElement("div");
      note.className = "answer-risk-unassessed";
      note.textContent = "No evidence-supported risk finding was returned for this question. This does not mean the contract is risk-free.";
      bubble.append(note);
    }

    if (review.atomic_claims.length) {
      const verify = document.createElement("button");
      verify.type = "button";
      verify.className = "verify-button";
      verify.dataset.reviewIndex = String(answerData.reviewIndex);
      verify.textContent = "Run /verify on these claims";
      bubble.append(verify);
    }

    const foot = document.createElement("div");
    foot.className = "answer-foot";
    const modelCacheHits = Object.entries(response.model_cache_hits_before_request || {})
      .filter(([, hit]) => hit)
      .map(([name]) => name.replaceAll("_", " "));
    const cacheNote = response.document_cache_hit
      ? "document reused"
      : "document prepared";
    const modelNote = modelCacheHits.length
      ? `models reused: ${modelCacheHits.join(", ")}`
      : "models loaded on this request";
    const requestTime = Number(response.total_request_seconds || 0).toFixed(1);
    foot.textContent = `API review · ${response.generation_provider} / ${response.generation_model} · ${requestTime}s total · ${cacheNote} · ${modelNote} · automated NLI signals`;
    bubble.append(foot);
  }

  content.append(meta, bubble);
  wrapper.append(avatar, content);
  chatBody.append(wrapper);
  chatBody.scrollTo({ top: chatBody.scrollHeight, behavior: "smooth" });
  turns.push({ kind, text, answerData, scope: searchScope });
  updateOverview();
}

function addGlobalComparison(question, result) {
  const wrapper = document.createElement("div");
  wrapper.className = "msg assistant global-message";
  const avatar = document.createElement("div");
  avatar.className = "msg-avatar global-avatar";
  avatar.textContent = "↗";
  const content = document.createElement("div");
  content.className = "msg-content";
  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.textContent = "GLOBAL CORPUS · REFERENCE ONLY";
  const bubble = document.createElement("div");
  bubble.className = "bubble global-bubble";

  const corpus = result.corpus || {};
  const examples = Array.isArray(result.examples) ? result.examples : [];
  const sourceCount = new Set(examples.map((item) => item.document_id)).size;
  const count = document.createElement("p");
  count.className = "global-count";
  count.textContent = examples.length
    ? `Found ${examples.length} ranked passage examples from ${sourceCount} distinct contracts in the ${corpus.name || "global corpus"} (${corpus.document_count ?? "?"} contracts; ${corpus.chunk_count ?? "?"} passages).`
    : `No matching passages were returned from the ${corpus.name || "global corpus"}.`;
  bubble.append(count);

  if (result.summary) {
    const summaryBlock = document.createElement("section");
    summaryBlock.className = "global-synthesis";
    const summaryHeading = document.createElement("h3");
    summaryHeading.textContent = "Summary of retrieved examples";
    const summaryText = document.createElement("p");
    summaryText.className = "global-summary";
    summaryText.textContent = result.summary;
    summaryBlock.append(summaryHeading, summaryText);

    const comparisons = Array.isArray(result.term_comparisons) ? result.term_comparisons : [];
    if (comparisons.length) {
      const comparisonHeading = document.createElement("h3");
      comparisonHeading.textContent = "Term comparison";
      summaryBlock.append(comparisonHeading);
      const comparisonList = document.createElement("div");
      comparisonList.className = "global-comparison-list";
      comparisons.forEach((item) => {
        const card = document.createElement("article");
        card.className = "global-comparison";
        const title = document.createElement("strong");
        title.textContent = item.dimension;
        const detail = document.createElement("p");
        detail.textContent = item.comparison;
        const refs = document.createElement("span");
        refs.className = "global-comparison-refs";
        refs.textContent = `Examples ${item.example_ranks.join(", ")}`;
        card.append(title, detail, refs);
        comparisonList.append(card);
      });
      summaryBlock.append(comparisonList);
    }

    const status = document.createElement("small");
    status.className = "global-synthesis-note";
    status.textContent = result.summary_status === "generated"
      ? `AI-generated synthesis of these retrieved examples · ${result.summary_provider || "configured provider"} / ${result.summary_model || "configured model"}`
      : "Synthesis unavailable; the retrieved passages are still shown below.";
    summaryBlock.append(status);
    bubble.append(summaryBlock);
  }

  const list = document.createElement("div");
  list.className = "global-result-list";
  examples.forEach((item) => {
    const card = document.createElement("article");
    card.className = "global-result";
    const heading = document.createElement("div");
    heading.className = "global-result-heading";
    const title = document.createElement("strong");
    title.textContent = `Example ${item.rank} · ${item.document_title || item.document_id}`;
    const method = document.createElement("span");
    method.textContent = (item.retrieval_methods || []).join(" + ") || "retrieved";
    heading.append(title, method);
    const passage = document.createElement("p");
    passage.className = "global-passage";
    passage.textContent = item.text;
    const citation = document.createElement("div");
    citation.className = "global-source";
    const paragraph = Number.isInteger(item.paragraph_index)
      ? `paragraph ${item.paragraph_index + 1}`
      : "paragraph unavailable";
    citation.textContent = `Corpus source · ${item.document_id} · ${paragraph} · chunk ${item.chunk_id}`;
    card.append(heading, passage, citation);
    list.append(card);
  });
  bubble.append(list);

  const limitations = document.createElement("div");
  limitations.className = "global-limitations";
  limitations.textContent = (result.limitations || []).join(" ");
  bubble.append(limitations);
  const foot = document.createElement("div");
  foot.className = "answer-foot";
  foot.textContent = "AI synthesis is limited to the displayed corpus examples · never added to contract evidence or /verify";
  bubble.append(foot);

  content.append(meta, bubble);
  wrapper.append(avatar, content);
  chatBody.append(wrapper);
  chatBody.scrollTo({ top: chatBody.scrollHeight, behavior: "smooth" });
  turns.push({ kind: "assistant", text: question, answerData: { globalComparison: result }, scope: "global" });
}

async function runGlobalComparison(question) {
  return apiRequest("/compare/global", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, top_k: 5 }),
  });
}

async function verifyReviewClaims(button) {
  const response = reviewRuns[Number(button.dataset.reviewIndex)];
  if (!sessionId || !response) return;
  const claims = response.review.atomic_claims
    .filter((item) => item.cited_evidence_ids?.length)
    .slice(0, 50)
    .map((item) => ({ claim: item.claim, evidence_ids: item.cited_evidence_ids.slice(0, 5) }));
  if (!claims.length) {
    toast("This review has no cited claims to send to /verify.");
    return;
  }

  button.disabled = true;
  button.textContent = "Verifying claims…";
  try {
    const result = await apiRequest("/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, claims }),
    });
    const panel = document.createElement("div");
    panel.className = "answer-risk-unassessed";
    const rows = result.results.map((item) => {
      const outcomes = item.comparisons.map((comparison) =>
        `${comparison.evidence_id} [${comparison.verification_source || "cited passage"}; ${comparison.window_count || 1} window(s)]: ${comparison.label || "NLI result"} (entailment ${Number(comparison.entailment_score || 0).toFixed(2)}, contradiction ${Number(comparison.contradiction_score || 0).toFixed(2)})`
      ).join("; ");
      return `${item.claim} — ${outcomes}`;
    });
    panel.textContent = `Automated NLI support checks (not legal correctness): ${rows.join(" | ")}`;
    button.after(panel);
    button.remove();
  } catch (error) {
    toast(`Verification failed: ${error.message}`);
    button.disabled = false;
    button.textContent = "Retry /verify";
  }
}

function pendingMessage(question, scope = searchScope) {
  const wrapper = document.createElement("div");
  wrapper.className = "msg assistant pending";
  const progressText = scope === "global"
    ? "Searching the separate benchmark corpus for cross-contract reference passages."
    : "Reviewing the contract and checking cited claims. This can take a while while local models load.";
  wrapper.innerHTML = `<div class="msg-avatar">§</div><div class="msg-content"><div class="msg-meta">${scope === "global" ? "CORPUS REFERENCE" : "EGLR-HV"} · RUNNING</div><div class="bubble">${progressText}</div></div>`;
  chatBody.append(wrapper);
  chatBody.scrollTo({ top: chatBody.scrollHeight, behavior: "smooth" });
  return wrapper;
}

async function runReview(question) {
  if (!sessionId) throw new Error("Upload a PDF contract before asking a review question.");
  const neutral = $("#reviewMode").value === "neutral";
  const reviewingParty = neutral ? "Neutral review" : $("#reviewingParty").value.trim();
  if (!reviewingParty) throw new Error("Enter the party name or choose Neutral review.");
  const response = await apiRequest("/review", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, question, reviewing_party: reviewingParty }),
  });
  latestReview = response;
  evidenceById = new Map(response.evidence.map((item) => [item.evidence_id, item]));
  $("#pagePill").textContent = `${response.evidence.length} CITED CHUNKS`;
  return response;
}

$("#reviewMode").addEventListener("change", (event) => {
  const neutral = event.target.value === "neutral";
  $("#partyNameField").hidden = neutral;
  if (!neutral) $("#reviewingParty").focus();
});

$("#chatForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = $("#questionInput");
  const question = input.value.trim();
  if (!question) return;
  addMessage("user", question);
  input.value = "";
  $(".chat-empty")?.remove();
  const requestScope = searchScope;
  const pending = pendingMessage(question, requestScope);
  const submit = $(".send-btn", event.currentTarget);
  submit.disabled = true;
  try {
    if (requestScope === "global") {
      const result = await runGlobalComparison(question);
      pending.remove();
      addGlobalComparison(question, result);
      return;
    }
    const response = await runReview(question);
    pending.remove();
    const reviewIndex = reviewRuns.push(response) - 1;
    addMessage("assistant", question, { response, reviewIndex });
  } catch (error) {
    pending.remove();
    addMessage("assistant", question, { error: error.message, globalError: requestScope === "global" });
    const last = $(".msg.assistant:last-child .bubble", chatBody);
    if (last) last.textContent = `Review could not be completed: ${error.message}`;
  } finally {
    submit.disabled = false;
  }
});

$("#questionInput").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("#chatForm").requestSubmit();
  }
});

$("#clearChat").addEventListener("click", () => {
  chatBody.innerHTML = `<div class="chat-empty" id="chatEmpty">${searchScope === "global" ? "Search the frozen benchmark corpus for separately cited examples from other contracts." : "Conversation cleared. Ask another question about the uploaded contract."}</div>`;
  turns.length = 0;
  updateOverview();
  toast("Current conversation cleared");
});

const fileInput = $("#fileInput");
const overlay = $("#dropOverlay");
function setUploadOverlayOpen(isOpen) {
  overlay.classList.toggle("show", isOpen);
  document.body.classList.toggle("native-cursor-active", isOpen);
}

$("#uploadButton").addEventListener("click", () => setUploadOverlayOpen(true));
$("#chooseFile").addEventListener("click", () => fileInput.click());
overlay.addEventListener("click", (event) => {
  if (event.target === overlay) setUploadOverlayOpen(false);
});
fileInput.addEventListener("cancel", () => setUploadOverlayOpen(false));

function resetSessionUI() {
  sessionId = null;
  latestReview = null;
  evidenceById = new Map();
  riskFindings.length = 0;
  reviewRuns.length = 0;
  turns.length = 0;
  updateOverview();
  chatBody.innerHTML = '<div class="chat-empty">Upload a PDF, choose a review perspective, and ask a question to start a contract-scoped review.</div>';
  $("#riskRegister").innerHTML = '<div class="register-empty">Risk findings from completed reviews will appear here.</div>';
  $("#docView").innerHTML = '<h3 class="doc-head">No contract selected</h3><div class="doc-type">Upload a PDF to inspect cited evidence</div><div class="doc-rule"></div><p class="doc-placeholder">A selected clause or source passage will appear here when you open one of the answer citations.</p>';
  $("#evidenceCaption").textContent = "No cited passage selected";
  $("#pagePill").textContent = "NO SOURCE SELECTED";
  $("#contractName").textContent = "No contract uploaded";
  $("#contractMeta").textContent = "Upload a PDF to begin";
}

async function uploadContract(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    toast("The review API currently accepts PDF files only.");
    return;
  }
  const previousSession = sessionId;
  const form = new FormData();
  form.append("file", file);
  setUploadOverlayOpen(false);
  toast("Uploading PDF to the temporary review session…");
  try {
    const uploaded = await apiRequest("/upload", { method: "POST", body: form });
    sessionId = uploaded.session_id;
    resetReviewContentForUploadedPDF(file.name);
    if (previousSession) {
      apiRequest(`/session/${encodeURIComponent(previousSession)}`, { method: "DELETE" }).catch(() => {});
    }
    toast(`${uploaded.filename} uploaded. Enter your party name and ask a question.`);
  } catch (error) {
    toast(`Upload failed: ${error.message}`);
  } finally {
    fileInput.value = "";
  }
}

function resetReviewContentForUploadedPDF(filename) {
  latestReview = null;
  evidenceById = new Map();
  riskFindings.length = 0;
  reviewRuns.length = 0;
  turns.length = 0;
  updateOverview();
  chatBody.innerHTML = '<div class="chat-empty">PDF uploaded. Choose a party-specific or neutral perspective, then ask a question about this contract.</div>';
  $("#riskRegister").innerHTML = '<div class="register-empty">Risk findings from completed reviews will appear here.</div>';
  $("#docView").innerHTML = `<h3 class="doc-head">${escapeHTML(filename)}</h3><div class="doc-type">Uploaded PDF · source text appears when a citation is selected</div><div class="doc-rule"></div><p class="doc-placeholder">Ask a question to retrieve and inspect cited contract passages.</p>`;
  $("#evidenceCaption").textContent = "No cited passage selected";
  $("#pagePill").textContent = "PDF UPLOADED";
  $("#contractName").textContent = filename;
  $("#contractMeta").textContent = "Temporary API review session";
  if ($("#reviewMode").value === "party") $("#reviewingParty").focus();
}

fileInput.addEventListener("change", async () => {
  const file = fileInput.files[0];
  if (!file) {
    setUploadOverlayOpen(false);
    return;
  }
  await uploadContract(file);
});

document.addEventListener("dragover", (event) => {
  if (!event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  setUploadOverlayOpen(true);
  $("#dropCard").classList.add("dragging");
});
document.addEventListener("dragleave", (event) => {
  if (event.clientX === 0 || event.clientY === 0 || event.clientX >= innerWidth || event.clientY >= innerHeight) {
    setUploadOverlayOpen(false);
    $("#dropCard").classList.remove("dragging");
  }
});
document.addEventListener("drop", (event) => {
  if (!event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  setUploadOverlayOpen(false);
  $("#dropCard").classList.remove("dragging");
  const file = event.dataTransfer.files[0];
  if (file) uploadContract(file);
});

$("#deleteSession").addEventListener("click", async () => {
  if (!sessionId) {
    toast("There is no active review session to delete.");
    return;
  }
  const deleting = sessionId;
  try {
    await apiRequest(`/session/${encodeURIComponent(deleting)}`, { method: "DELETE" });
    resetSessionUI();
    toast("Temporary contract session deleted.");
  } catch (error) {
    toast(`Could not delete the session: ${error.message}`);
  }
});

apiRequest("/health").then((health) => {
  $("#serviceStatus").textContent = health.status === "ok" ? "API CONNECTED" : "API STATUS";
}).catch(() => {
  $("#serviceStatus").textContent = "API OFFLINE";
});

function showView(view) {
  const diagnostics = view === "diagnostics";
  $("#reviewView").style.display = diagnostics ? "none" : "grid";
  $("#lowerGrid").style.display = diagnostics ? "none" : "grid";
  $("#diagnosticView").classList.toggle("show", diagnostics);
  $$(".nav-btn").forEach((button) => button.classList.toggle("active", button.dataset.view === view));
  $$(".mode-switch button").forEach((button) => {
    button.classList.toggle("active", button.dataset.mode === (diagnostics ? "diagnostics" : "review"));
  });
  if (view === "findings" || view === "evidence") {
    const target = view === "findings" ? $("#riskRegister") : $("#evidencePanel");
    target.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

$$(".nav-btn").forEach((button) => button.addEventListener("click", () => showView(button.dataset.view)));
$$('.mode-switch button').forEach((button) => button.addEventListener("click", () => showView(button.dataset.mode)));

$("#runBenchmark").addEventListener("click", () => {
  const split = $("#benchmarkSplit").selectedOptions[0].textContent;
  const scope = $("#benchmarkScope").selectedOptions[0].textContent;
  const conditions = $("#benchmarkConditions").selectedOptions[0].textContent;
  toast(`Preview only: ${split.split("·")[0].trim()}, ${scope.toLowerCase()}, ${conditions.split(" · ").length} conditions. No benchmark was run.`);
});
