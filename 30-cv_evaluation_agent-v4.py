# =============================================================================
# CV Değerlendirme Agent v4
# =============================================================================
#
# v4 yenilikleri (v3 üzerine):
# - Alıntı doğrulama: her cv_quote CV metninde aranır (birebir + fuzzy), `verified` alanı
# - Yapılandırılmış çıktı: Ollama json_schema (with_structured_output), <JSON> etiketi yok
# - Skor tutarlılığı: genel skor subscores'tan ağırlıklı hesaplanır, karar eşiklerden türetilir
# - Markdown rapor JSON'dan kodla üretilir (JSON ile rapor birbirinden sapmaz)
# - Critic: deterministik kontroller (doğrulanamayan alıntı, tutarsızlık) + LLM critic
# - İlan toplu modda bir kez ayrıştırılır; parse_job ile extract_cv_info paralel çalışır
# - Kırpma uyarıları (sessiz bilgi kaybı yok), num_ctx ayarı
# - Toplu sıralama: doğrulama oranı, eksik beceriler, hata yakalama, ilerleme çubuğu
#
# Kurulum:
# pip install langgraph langchain langchain-ollama gradio pypdf langchain-community pydantic
#
# Çalıştırma:
# python 30-cv_evaluation_agent-v4.py
# cd /Users/yunus/Downloads/
# /Users/yunus/Downloads/30-cv_evaluation_agent-v4.py

# → http://127.0.0.1:7865

from __future__ import annotations

import json
import operator
import os
import re
import shutil
import unicodedata
from datetime import datetime
from difflib import SequenceMatcher
from typing import Annotated, Any, List, Literal, Optional, Type, TypedDict, TypeVar

import gradio as gr
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, ValidationError

# =============================================================================
# Konfigürasyon
# =============================================================================

MODEL_MAIN = "llama3"
MODEL_CRITIC = "llama3"  # İdealde farklı/daha güçlü bir model kullan.

NUM_CTX = 12288  # Ollama varsayılanı (2048) bu iş için çok düşük; sessizce kırpar.
CV_MAX_CHARS = 10000
JOB_MAX_CHARS = 5000

CV_DIR = "cv_files"
REPORT_DIR = "cv_reports_v4"

os.makedirs(CV_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

LLM_MAIN = ChatOllama(model=MODEL_MAIN, temperature=0, num_ctx=NUM_CTX)
LLM_CRITIC = ChatOllama(model=MODEL_CRITIC, temperature=0, num_ctx=NUM_CTX)
# Structured output desteklenmezse kullanılan yedek (JSON modu)
LLM_MAIN_JSON = ChatOllama(model=MODEL_MAIN, temperature=0, num_ctx=NUM_CTX, format="json")
LLM_CRITIC_JSON = ChatOllama(model=MODEL_CRITIC, temperature=0, num_ctx=NUM_CTX, format="json")

CRITIC_REVISE_THRESHOLD = 75
QUOTE_MATCH_THRESHOLD = 0.85  # fuzzy eşleşme oranı

# Genel skor = alt skorların ağırlıklı ortalaması (toplam 1.0)
SCORE_WEIGHTS = {
    "technical_fit": 0.40,
    "experience_depth": 0.25,
    "role_level_fit": 0.20,
    "communication_evidence": 0.15,
}
# (alt sınır, karar) — yukarıdan aşağı ilk uyan
DECISION_THRESHOLDS = [(80, "strong_yes"), (65, "yes"), (45, "maybe"), (0, "no")]

Decision = Literal["strong_yes", "yes", "maybe", "no"]
DECISION_LABELS = {
    "strong_yes": "Güçlü evet",
    "yes": "Evet",
    "maybe": "Belki / mülakat önerilir",
    "no": "Hayır",
}

# =============================================================================
# Pydantic şemaları
# =============================================================================


class Subscores(BaseModel):
    technical_fit: int = Field(ge=0, le=100, description="İlandaki teknik gereksinimlere uyum")
    experience_depth: int = Field(ge=0, le=100, description="Deneyimin derinliği ve süresi")
    role_level_fit: int = Field(ge=0, le=100, description="Rol/kıdem seviyesine uyum")
    communication_evidence: int = Field(
        ge=0, le=100, description="CV'de iletişim/etki/sonuç odaklılık kanıtı"
    )


class LLMFinding(BaseModel):
    """LLM'in ürettiği kanıt: doğrulama alanları yok."""

    claim: str = Field(min_length=3)
    cv_quote: str = Field(min_length=3, max_length=400)
    section_hint: str = Field(default="", description="Örn: İş Deneyimi, Eğitim, Beceriler")


class EvalReportLLM(BaseModel):
    """LLM'den istenen şema. Nihai skor/karar kodla hesaplanır."""

    overall_score_estimate: int = Field(ge=0, le=100)
    decision_estimate: Decision
    subscores: Subscores
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    grounded_findings: List[LLMFinding] = Field(default_factory=list, max_length=12)
    missing_skills: List[str] = Field(default_factory=list)
    risk_flags: List[str] = Field(default_factory=list)
    fairness_notes: List[str] = Field(default_factory=list)
    summary: str = Field(min_length=10)


class GroundedFinding(BaseModel):
    claim: str
    cv_quote: str
    section_hint: str = ""
    verified: bool = False
    match_ratio: float = 0.0


class Verification(BaseModel):
    total_quotes: int = 0
    verified_quotes: int = 0
    ratio: float = 0.0


class EvalReportV4(BaseModel):
    score: int = Field(ge=0, le=100)  # subscores'tan hesaplanan
    decision: Decision  # score'dan türetilen
    llm_score_estimate: int = Field(ge=0, le=100)
    llm_decision_estimate: Decision
    subscores: Subscores
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    grounded_findings: List[GroundedFinding] = Field(default_factory=list)
    verification: Verification = Field(default_factory=Verification)
    missing_skills: List[str] = Field(default_factory=list)
    risk_flags: List[str] = Field(default_factory=list)
    fairness_notes: List[str] = Field(default_factory=list)
    consistency_notes: List[str] = Field(default_factory=list)
    summary: str


class CriticLLM(BaseModel):
    critical_issues: List[str] = Field(default_factory=list)
    missing: List[str] = Field(default_factory=list)
    strong_points: List[str] = Field(default_factory=list)
    confidence: int = Field(ge=0, le=100, description="Raporun güvenilirlik skoru")


# =============================================================================
# Skor / karar (deterministik)
# =============================================================================


def compute_score(sub: Subscores) -> int:
    total = sum(getattr(sub, k) * w for k, w in SCORE_WEIGHTS.items())
    return int(round(total))


def decision_from_score(score: int) -> str:
    for lower, label in DECISION_THRESHOLDS:
        if score >= lower:
            return label
    return "no"


# =============================================================================
# Alıntı doğrulama (deterministik)
# =============================================================================


def normalize_text(s: str) -> str:
    """Büyük/küçük harf, noktalama, satır sonu ve PDF çıkarım farklarını yok sayar."""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("İ", "i").replace("I", "ı")  # Türkçe i/İ, ı/I
    s = s.lower()
    s = s.replace("\u00ad", "")  # soft hyphen
    s = re.sub(r"[^\w]+", " ", s, flags=re.UNICODE)
    s = s.replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


class QuoteVerifier:
    """CV'yi bir kez normalize eder; birçok alıntıyı hızlıca doğrular."""

    def __init__(self, cv_text: str, threshold: float = QUOTE_MATCH_THRESHOLD):
        self.threshold = threshold
        self.cv_norm = normalize_text(cv_text)
        self.cv_tokens = self.cv_norm.split()

    def verify(self, quote: str) -> tuple[bool, float]:
        nq = normalize_text(quote)
        if len(nq) < 3 or not self.cv_tokens:
            return False, 0.0
        if nq in self.cv_norm:
            return True, 1.0

        q_tokens = nq.split()
        n = len(q_tokens)
        sm = SequenceMatcher(None, autojunk=False)
        sm.set_seq2(nq)
        best = 0.0
        # n-1, n, n+1 uzunluğunda pencereler (alıntıda küçük kelime farkları için)
        for size in sorted({max(1, n - 1), n, n + 1}):
            if size > len(self.cv_tokens):
                size = len(self.cv_tokens)
            for i in range(0, len(self.cv_tokens) - size + 1):
                window = " ".join(self.cv_tokens[i : i + size])
                sm.set_seq1(window)
                if sm.real_quick_ratio() < self.threshold or sm.quick_ratio() < self.threshold:
                    continue
                r = sm.ratio()
                if r > best:
                    best = r
                    if best >= 0.999:
                        break
        return best >= self.threshold, round(best, 3)


def build_final_report(llm_rep: EvalReportLLM, cv_text: str) -> EvalReportV4:
    verifier = QuoteVerifier(cv_text)
    findings: list[GroundedFinding] = []
    for f in llm_rep.grounded_findings:
        ok, ratio = verifier.verify(f.cv_quote)
        findings.append(
            GroundedFinding(
                claim=f.claim,
                cv_quote=f.cv_quote,
                section_hint=f.section_hint,
                verified=ok,
                match_ratio=ratio,
            )
        )
    total = len(findings)
    ver = sum(1 for f in findings if f.verified)
    verification = Verification(
        total_quotes=total,
        verified_quotes=ver,
        ratio=round(ver / total, 3) if total else 0.0,
    )

    score = compute_score(llm_rep.subscores)
    decision = decision_from_score(score)

    notes: list[str] = []
    if abs(llm_rep.overall_score_estimate - score) > 15:
        notes.append(
            f"Modelin tahmini skoru ({llm_rep.overall_score_estimate}) alt skorlardan "
            f"hesaplanan skordan ({score}) belirgin farklı; hesaplanan skor kullanıldı."
        )
    if llm_rep.decision_estimate != decision:
        notes.append(
            f"Modelin kararı ('{llm_rep.decision_estimate}') skor eşiklerinden türetilen "
            f"karardan ('{decision}') farklı; eşik tabanlı karar kullanıldı."
        )
    if total == 0:
        notes.append("Hiç kanıt alıntısı üretilmedi; bulgular doğrulanamaz.")

    return EvalReportV4(
        score=score,
        decision=decision,
        llm_score_estimate=llm_rep.overall_score_estimate,
        llm_decision_estimate=llm_rep.decision_estimate,
        subscores=llm_rep.subscores,
        strengths=llm_rep.strengths,
        weaknesses=llm_rep.weaknesses,
        grounded_findings=findings,
        verification=verification,
        missing_skills=llm_rep.missing_skills,
        risk_flags=llm_rep.risk_flags,
        fairness_notes=llm_rep.fairness_notes,
        consistency_notes=notes,
        summary=llm_rep.summary,
    )


# =============================================================================
# Yapılandırılmış LLM çağrısı
# =============================================================================

T = TypeVar("T", bound=BaseModel)


def _extract_json_object(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def structured_invoke(
    llm: ChatOllama,
    llm_json: ChatOllama,
    schema: Type[T],
    prompt: str,
) -> tuple[Optional[T], str]:
    """
    1) Ollama json_schema ile structured output
    2) Olmazsa JSON modu + manuel doğrulama
    3) Doğrulama hatasında tek seferlik onarım
    Dönüş: (nesne veya None, not)
    """
    try:
        out = llm.with_structured_output(schema, method="json_schema").invoke(prompt)
        if isinstance(out, schema):
            return out, "structured_output"
        if isinstance(out, dict):
            return schema.model_validate(out), "structured_output"
    except Exception as exc:  # noqa: BLE001 - yedeğe düş
        first_err = str(exc)[:200]
    else:
        first_err = "boş çıktı"

    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    fallback_prompt = (
        f"{prompt}\n\nYanıtın SADECE bu JSON şemasına uyan tek bir JSON nesnesi olsun:\n{schema_json}"
    )
    raw = (llm_json.invoke(fallback_prompt).content or "").strip()
    try:
        return schema.model_validate_json(_extract_json_object(raw)), f"json_modu ({first_err})"
    except (ValidationError, ValueError) as exc:
        err = str(exc)[:1500]

    repair_prompt = (
        f"Aşağıdaki JSON şemaya uymuyor. Düzeltilmiş TEK bir JSON nesnesi üret.\n\n"
        f"Hata:\n{err}\n\nHatalı JSON:\n{raw[:5000]}\n\nŞema:\n{schema_json}"
    )
    raw2 = (llm_json.invoke(repair_prompt).content or "").strip()
    try:
        return schema.model_validate_json(_extract_json_object(raw2)), "onarım_başarılı"
    except (ValidationError, ValueError) as exc:
        return None, f"yapılandırılmış çıktı başarısız: {str(exc)[:200]}"


# =============================================================================
# State
# =============================================================================


class CVAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    warnings: Annotated[list, operator.add]
    cv_text: str
    job_text: str
    job_parsed: str
    cv_info: str
    match_result: str
    gap_result: str
    report_markdown: str
    report_json: str
    critic: str
    critic_score: int  # -1 = belirsiz
    revision_count: int
    max_revisions: int
    output_mode: str  # structured_output / json_modu / onarım_başarılı / başarısız


# =============================================================================
# Dosya / metin
# =============================================================================


def extract_text_from_file(path: str) -> str:
    try:
        if path.lower().endswith(".pdf"):
            loader = PyPDFLoader(path)
        else:
            loader = TextLoader(path, encoding="utf-8")
        docs = loader.load()
        return "\n\n".join(doc.page_content for doc in docs).strip()
    except Exception as exc:
        return f"Dosya okunamadı: {exc}"


def parse_report_json(json_str: str) -> Optional[EvalReportV4]:
    try:
        return EvalReportV4.model_validate_json(json_str)
    except (ValidationError, ValueError):
        return None


# =============================================================================
# Rapor (JSON → Markdown, kodla)
# =============================================================================


def _bullets(items: list[str], empty: str = "_Yok_") -> str:
    return "\n".join(f"- {x}" for x in items) if items else empty


def render_markdown(r: EvalReportV4, warnings: Optional[list[str]] = None) -> str:
    v = r.verification
    lines = [
        "# CV Değerlendirme Raporu (v4)",
        "",
        "## Yönetici Özeti",
        f"**Skor:** {r.score}/100 &nbsp;|&nbsp; **Karar:** {DECISION_LABELS.get(r.decision, r.decision)}",
        "",
        r.summary,
        "",
    ]
    if warnings:
        lines += ["> **Uyarılar**", *[f"> - {w}" for w in warnings], ""]

    lines += [
        "## Alt Skorlar",
        "| Boyut | Skor | Ağırlık |",
        "| --- | --- | --- |",
    ]
    labels = {
        "technical_fit": "Teknik uyum",
        "experience_depth": "Deneyim derinliği",
        "role_level_fit": "Rol/seviye uyumu",
        "communication_evidence": "İletişim/etki kanıtı",
    }
    for k, w in SCORE_WEIGHTS.items():
        lines.append(f"| {labels[k]} | {getattr(r.subscores, k)} | %{int(w * 100)} |")
    lines += [
        "",
        f"_Genel skor alt skorların ağırlıklı ortalamasıdır. Model tahmini: "
        f"{r.llm_score_estimate}/100._",
        "",
        "## Kanıtlı Bulgular",
        f"Doğrulanan alıntı: **{v.verified_quotes}/{v.total_quotes}**",
        "",
    ]
    if r.grounded_findings:
        for f in r.grounded_findings:
            mark = "✅" if f.verified else "⚠️ doğrulanamadı"
            hint = f" _({f.section_hint})_" if f.section_hint else ""
            lines.append(f"- {mark} **{f.claim}**{hint}")
            lines.append(f"  > {f.cv_quote}")
    else:
        lines.append("_Kanıt alıntısı üretilmedi._")

    lines += [
        "",
        "## Güçlü Yönler",
        _bullets(r.strengths),
        "",
        "## Gelişme Alanları",
        _bullets(r.weaknesses),
        "",
        "## Eksik Beceriler",
        _bullets(r.missing_skills),
        "",
        "## Risk İşaretleri",
        _bullets(r.risk_flags),
        "",
        "## Adalet Notları",
        _bullets(r.fairness_notes),
    ]
    if r.consistency_notes:
        lines += ["", "## Tutarlılık Notları", _bullets(r.consistency_notes)]
    return "\n".join(lines)


# =============================================================================
# Graph node'ları
# =============================================================================


def node_parse_job(state: CVAgentState) -> dict:
    # Toplu modda ilan önceden ayrıştırılmış gelir; tekrar LLM çağrısı yapma.
    if state.get("job_parsed", "").strip():
        return {"messages": [HumanMessage(content="parse_job: önceden ayrıştırılmış ilan kullanıldı")]}
    job = state.get("job_text", "").strip()
    if not job:
        return {
            "job_parsed": "İş ilanı boş.",
            "messages": [HumanMessage(content="parse_job: boş ilan")],
        }
    out = parse_job_text(job)
    return {"job_parsed": out, "messages": [HumanMessage(content="parse_job tamamlandı")]}


def parse_job_text(job_text: str) -> str:
    prompt = f"""Aşağıdaki iş ilanını yapılandırılmış şekilde özetle (Türkçe).

İLAN METNİ:
{job_text[:JOB_MAX_CHARS]}

Şu başlıkları kullan:
## Rol ve Seviye
## Zorunlu Gereksinimler
## Tercih Edilenler
## Red Flag / Belirsizlikler
## Anahtar Teknolojiler ve Araçlar
## Yumuşak Beceri Beklentileri

Madde işaretli liste kullan. Tahminde bulunuyorsan bunu açıkça yaz."""
    return (LLM_MAIN.invoke(prompt).content or "").strip()


def node_extract_cv_info(state: CVAgentState) -> dict:
    cv_text = state.get("cv_text", "")
    if not cv_text.strip():
        return {
            "cv_info": "CV metni bulunamadı.",
            "messages": [HumanMessage(content="extract_cv_info: CV metni boş")],
        }
    prompt = f"""Aşağıdaki CV metnini analiz et ve yapılandırılmış olarak çıkar (Türkçe).

CV Metni:
{cv_text[:CV_MAX_CHARS]}

Başlıklar:
## Kişisel Bilgiler
## Eğitim
## İş Deneyimi
## Teknik Beceriler
## Soft Beceriler
## Sertifikalar ve Başarılar

Bilgi yoksa "Belirtilmemiş" yaz. CV'de olmayan bilgi ekleme."""
    result = (LLM_MAIN.invoke(prompt).content or "").strip()
    return {"cv_info": result, "messages": [HumanMessage(content="extract_cv_info tamamlandı")]}


def node_match_skills(state: CVAgentState) -> dict:
    cv_info = state.get("cv_info", "")
    job_parsed = state.get("job_parsed", "")
    cv_text = state.get("cv_text", "")
    if not cv_info.strip() or not job_parsed.strip():
        return {
            "match_result": "CV bilgisi veya iş ilanı özeti eksik.",
            "messages": [HumanMessage(content="match_skills: eksik girdi")],
        }
    prompt = f"""CV profilini, yapılandırılmış iş ilanı özetiyle karşılaştır.

CV Özeti:
{cv_info[:3000]}

İş İlanı Özeti:
{job_parsed[:3000]}

Kanıt için aşağıdaki HAM CV metninden (gerekirse kısa alıntı yap) yararlan:
--- CV HAM METİN (alıntı için) ---
{cv_text[:CV_MAX_CHARS]}
---

Türkçe çıktı:
## Zorunlu Gereksinimler — Karşılandı mı?
(her madde için: Karşılandı / Kısmen / Karşılanmadı + kısa not + mümkünse CV alıntısı)

## Tercih Edilenler
## Kritik Boşluklar
## İşe Alım Riski Notları

Not: Alıntıları CV'den kelimesi kelimesine al; CV'de yoksa "kanıt yok" yaz."""
    result = (LLM_MAIN.invoke(prompt).content or "").strip()
    return {"match_result": result, "messages": [HumanMessage(content="match_skills tamamlandı")]}


def node_gap_analysis(state: CVAgentState) -> dict:
    match_result = state.get("match_result", "")
    job_parsed = state.get("job_parsed", "")
    if not match_result.strip():
        return {
            "gap_result": "Önce beceri eşleştirmesi yapılmalı.",
            "messages": [HumanMessage(content="gap_analysis: match yok")],
        }
    prompt = f"""Eşleştirme ve iş ilanı özetine göre gelişim planı (Türkçe).

Eşleştirme:
{match_result[:3000]}

İlan Özeti:
{job_parsed[:2000]}

## Kritik Eksikler
## Öğrenme Önerileri
## Kısa Vade (0-3 ay)
## Uzun Vade (3-12 ay)
## Alternatif Pozisyon Önerileri"""
    result = (LLM_MAIN.invoke(prompt).content or "").strip()
    return {"gap_result": result, "messages": [HumanMessage(content="gap_analysis tamamlandı")]}


def _report_prompt_v4(state: CVAgentState, revision_hint: str = "") -> str:
    return f"""Profesyonel bir CV değerlendirmesi üret (Türkçe, JSON şemasına uygun).

HAM CV (cv_quote alıntıları SADECE buradan, kelimesi kelimesine kopyalanmalı):
{state.get("cv_text", "")[:CV_MAX_CHARS]}

CV Özeti:
{state.get("cv_info", "")[:2000]}

Eşleştirme:
{state.get("match_result", "")[:2500]}

Gelişim Analizi:
{state.get("gap_result", "")[:2000]}

İş İlanı Özeti:
{state.get("job_parsed", "")[:2500]}

REVİZYON NOTU:
{revision_hint or "İlk sürüm."}

Kurallar:
- subscores: her biri 0-100 tam sayı. technical_fit ilandaki zorunlu teknik maddelere, experience_depth
  deneyimin süre/derinliğine, role_level_fit kıdem uyumuna, communication_evidence ölçülebilir
  sonuç/etki anlatımına dayanmalı.
- grounded_findings: 5-10 kayıt. cv_quote CV'den KELİMESİ KELİMESİNE, en fazla 1-2 cümlelik kopya olmalı;
  parafraz etme, uydurma, birden fazla yeri birleştirme. Emin değilsen kaydı ekleme.
- Cinsiyet, yaş, medeni hal, din, etnik köken, fotoğraf, isim vb. üzerinden çıkarım yapma;
  fairness_notes'a bu konuda ne yaptığını kısaca yaz.
- CV'de olmayan beceriyi güçlü yön olarak yazma; eksikse missing_skills'e koy.
- summary 2-4 cümle olsun."""


def _generate(state: CVAgentState, revision_hint: str = "") -> dict:
    prompt = _report_prompt_v4(state, revision_hint)
    llm_rep, note = structured_invoke(LLM_MAIN, LLM_MAIN_JSON, EvalReportLLM, prompt)
    if llm_rep is None:
        return {
            "output_mode": "başarısız",
            "warnings": [f"Rapor yapılandırılamadı: {note}"],
        }
    final = build_final_report(llm_rep, state.get("cv_text", ""))
    return {
        "report_json": final.model_dump_json(indent=2),
        "output_mode": note.split(" ")[0],
    }


def node_generate_report(state: CVAgentState) -> dict:
    out = _generate(state)
    out["messages"] = [HumanMessage(content=f"generate_report tamamlandı ({out['output_mode']})")]
    return out


def deterministic_checks(report: EvalReportV4) -> tuple[int, list[str]]:
    """(ceza puanı, sorun listesi) — LLM'e güvenmeyen kontroller."""
    penalty = 0
    issues: list[str] = []
    unverified = [f for f in report.grounded_findings if not f.verified]
    if unverified:
        penalty += min(36, 12 * len(unverified))
        for f in unverified:
            issues.append(f"CV'de bulunamayan alıntı: «{f.cv_quote[:120]}» (iddia: {f.claim[:80]})")
    if not report.grounded_findings:
        penalty += 25
        issues.append("Hiç kanıt alıntısı yok.")
    if report.consistency_notes:
        penalty += 10
        issues.extend(report.consistency_notes)
    return penalty, issues


def node_critic_review(state: CVAgentState) -> dict:
    report = parse_report_json(state.get("report_json", ""))
    if report is None:
        return {
            "critic": "## Kritik Hatalar\n- Rapor yapılandırılamadı.\n\n## Güven Skoru\n0/100",
            "critic_score": 0,
            "messages": [HumanMessage(content="critic_review: rapor yok (skor 0)")],
        }

    penalty, det_issues = deterministic_checks(report)
    prompt = f"""Aşağıdaki CV değerlendirme raporunu kalite açısından eleştir (Türkçe).

CV (başı):
{state.get("cv_text", "")[:3500]}

RAPOR (JSON):
{report.model_dump_json()[:3500]}

Kontrol listesi:
- Güçlü yönler/iddialar CV ile uyumlu mu? Abartı veya halüsinasyon var mı?
- Alt skorlar gerekçelerle tutarlı mı?
- İlanın zorunlu gereksinimleri ele alınmış mı?
confidence: raporun güvenilirliği (0-100)."""
    critic_llm, note = structured_invoke(LLM_CRITIC, LLM_CRITIC_JSON, CriticLLM, prompt)

    base = critic_llm.confidence if critic_llm else 70
    score = max(0, base - penalty)

    md = ["## Deterministik Kontroller", _bullets(det_issues, "_Sorun yok_"), ""]
    if critic_llm:
        md += [
            "## Kritik Hatalar",
            _bullets(critic_llm.critical_issues),
            "",
            "## Eksikler",
            _bullets(critic_llm.missing),
            "",
            "## Güçlü Yanlar",
            _bullets(critic_llm.strong_points),
            "",
        ]
    else:
        md += [f"_LLM critic çalışmadı ({note}); varsayılan taban skor 70 kullanıldı._", ""]
    md += [
        "## Güven Skoru",
        f"LLM: {base}/100 − ceza {penalty} = **{score}/100**",
    ]
    # Revizyon için ipucu: LLM sorunları da det_issues'e eklenir
    state_issues = det_issues + (critic_llm.critical_issues if critic_llm else [])
    return {
        "critic": "\n".join(md) + "\n\n<!--ISSUES-->" + json.dumps(state_issues, ensure_ascii=False),
        "critic_score": score,
        "messages": [HumanMessage(content=f"critic_review tamamlandı ({score}/100)")],
    }


def _issues_from_critic(critic: str) -> list[str]:
    marker = "<!--ISSUES-->"
    if marker in critic:
        try:
            return json.loads(critic.split(marker, 1)[1])
        except Exception:
            return []
    return []


def node_revise_report(state: CVAgentState) -> dict:
    issues = _issues_from_critic(state.get("critic", ""))
    hint = (
        "Önceki sürümde şu sorunlar bulundu; düzelt:\n"
        + "\n".join(f"- {i}" for i in issues[:10])
        + "\nDoğrulanamayan alıntıları CV'den kelimesi kelimesine yeniden kopyala veya kaldır."
    )
    out = _generate(state, revision_hint=hint)
    out["revision_count"] = state.get("revision_count", 0) + 1
    # Revizyon başarısız olursa önceki rapor korunur (report_json anahtarı dönmez).
    out["messages"] = [
        HumanMessage(content=f"revise_report tamamlandı ({out['revision_count']}, {out['output_mode']})")
    ]
    return out


def route_after_critic(state: CVAgentState) -> str:
    score = state.get("critic_score", -1)
    if (
        score >= 0
        and score < CRITIC_REVISE_THRESHOLD
        and state.get("revision_count", 0) < state.get("max_revisions", 1)
    ):
        return "revise"
    return "finalize"


def build_cv_graph():
    graph = StateGraph(CVAgentState)
    graph.add_node("parse_job", node_parse_job)
    graph.add_node("extract_cv_info", node_extract_cv_info)
    graph.add_node("match_skills", node_match_skills)
    graph.add_node("gap_analysis", node_gap_analysis)
    graph.add_node("generate_report", node_generate_report)
    graph.add_node("critic_review", node_critic_review)
    graph.add_node("revise_report", node_revise_report)

    # parse_job ve extract_cv_info birbirinden bağımsız → paralel
    graph.add_edge(START, "parse_job")
    graph.add_edge(START, "extract_cv_info")
    graph.add_edge(["parse_job", "extract_cv_info"], "match_skills")
    graph.add_edge("match_skills", "gap_analysis")
    graph.add_edge("gap_analysis", "generate_report")
    graph.add_edge("generate_report", "critic_review")
    graph.add_conditional_edges(
        "critic_review",
        route_after_critic,
        {"revise": "revise_report", "finalize": END},
    )
    graph.add_edge("revise_report", "critic_review")
    return graph.compile()


CV_AGENT = build_cv_graph()


# =============================================================================
# Tek CV çalıştırma
# =============================================================================


def run_cv_evaluation(cv_text: str, job_text: str, job_parsed: str = "") -> dict[str, Any]:
    """
    Sözlük döner: job_parsed, cv_info, match, gap, report_md, report_json, critic,
    trace, status, score, decision, verification, missing_skills, warnings, error
    """
    empty: dict[str, Any] = {
        "job_parsed": "", "cv_info": "", "match": "", "gap": "", "report_md": "",
        "report_json": "{}", "critic": "", "trace": "", "status": "",
        "score": -1, "decision": "?", "verification": None, "missing_skills": [],
        "warnings": [], "error": None,
    }
    if not cv_text.strip():
        return {**empty, "status": "⚠️ CV metni boş.", "error": "cv_empty"}
    if not job_text.strip():
        return {**empty, "status": "⚠️ İş ilanı boş.", "error": "job_empty"}

    warnings: list[str] = []
    if len(cv_text) > CV_MAX_CHARS:
        warnings.append(
            f"CV {len(cv_text)} karakter; yalnızca ilk {CV_MAX_CHARS} karakter değerlendirildi."
        )
        cv_text = cv_text[:CV_MAX_CHARS]
    if len(job_text) > JOB_MAX_CHARS and not job_parsed:
        warnings.append(
            f"İlan {len(job_text)} karakter; yalnızca ilk {JOB_MAX_CHARS} karakter kullanıldı."
        )

    initial: CVAgentState = {
        "messages": [HumanMessage(content="v4 değerlendirme başlıyor.")],
        "warnings": list(warnings),
        "cv_text": cv_text,
        "job_text": job_text,
        "job_parsed": job_parsed,
        "cv_info": "",
        "match_result": "",
        "gap_result": "",
        "report_markdown": "",
        "report_json": "",
        "critic": "",
        "critic_score": -1,
        "revision_count": 0,
        "max_revisions": 1,
        "output_mode": "",
    }
    final: dict[str, Any] = dict(initial)
    final_warnings = list(warnings)
    trace_lines = ["### v4 Agent izi\n"]
    step = 0
    keys_track = [
        "job_parsed", "cv_info", "match_result", "gap_result", "report_json",
        "critic", "critic_score", "revision_count", "output_mode",
    ]

    try:
        for event in CV_AGENT.stream(initial):
            step += 1
            for node_name, node_out in event.items():
                for k in keys_track:
                    if k in node_out:
                        final[k] = node_out[k]
                if "warnings" in node_out:
                    final_warnings.extend(node_out["warnings"])
                msgs = node_out.get("messages", [])
                if msgs:
                    trace_lines.append(f"**{step} — {node_name}** → {msgs[-1].content}")
            trace_lines.append("")
    except Exception as exc:
        trace_lines.append(f"❌ {exc}")
        return {**empty, "trace": "\n".join(trace_lines), "status": f"❌ Hata: {exc}", "error": str(exc)}

    report = parse_report_json(final.get("report_json", ""))
    if report is not None:
        report_md = render_markdown(report, final_warnings)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        md_path = os.path.join(REPORT_DIR, f"report_v4_{stamp}.md")
        json_path = os.path.join(REPORT_DIR, f"report_v4_{stamp}.json")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(report_md)
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(report.model_dump_json(indent=2))
        trace_lines.append(f"Rapor kaydedildi: `{md_path}`, `{json_path}`")
        score, decision = report.score, report.decision
        ver = report.verification
        missing = report.missing_skills
        ver_txt = f"{ver.verified_quotes}/{ver.total_quotes}"
    else:
        report_md = "**Rapor üretilemedi.** " + "; ".join(final_warnings)
        score, decision, ver, missing, ver_txt = -1, "?", None, [], "—"

    cscore = final.get("critic_score", -1)
    cpart = f"{cscore}/100" if cscore >= 0 else "belirlenemedi"
    status = (
        f"{'✅' if report else '⚠️'} Tamamlandı. Skor: {score if score >= 0 else '—'} | "
        f"Karar: {DECISION_LABELS.get(decision, decision)} | Critic: {cpart}\n"
        f"• Doğrulanan alıntı: **{ver_txt}**\n"
        f"• Çıktı modu: **{final.get('output_mode') or '—'}** | Revizyon: **{final.get('revision_count', 0)}** "
        f"(critic skoru {CRITIC_REVISE_THRESHOLD} altındaysa rapor bir kez yeniden yazılır)"
    )
    if final_warnings:
        status += "\n• Uyarılar: " + " | ".join(final_warnings)

    critic_display = (final.get("critic", "") or "").split("<!--ISSUES-->")[0]
    return {
        "job_parsed": final.get("job_parsed", ""),
        "cv_info": final.get("cv_info", ""),
        "match": final.get("match_result", ""),
        "gap": final.get("gap_result", ""),
        "report_md": report_md,
        "report_json": report.model_dump_json(indent=2) if report else "{}",
        "critic": critic_display,
        "trace": "\n".join(trace_lines),
        "status": status,
        "score": score,
        "decision": decision,
        "verification": ver_txt,
        "missing_skills": missing,
        "warnings": final_warnings,
        "error": None if report else "no_report",
    }


def load_cv_file(file_path: Optional[str]) -> tuple[str, str]:
    if not file_path:
        return "", "Dosya seçilmedi."
    try:
        basename = os.path.basename(file_path)
        stem, ext = os.path.splitext(basename)
        dest = os.path.join(CV_DIR, f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}")
        shutil.copy(file_path, dest)
        text = extract_text_from_file(dest)
        if not text or text.startswith("Dosya okunamadı"):
            return "", f"⚠️ {text}"
        extra = f" — ⚠️ {CV_MAX_CHARS} karakterden uzun, kırpılacak" if len(text) > CV_MAX_CHARS else ""
        return text, f"✅ {basename} kaydedildi ({len(text.split())} kelime){extra}"
    except Exception as exc:
        return "", f"❌ {exc}"


# =============================================================================
# Toplu sıralama
# =============================================================================


def run_batch_ranking(job_text: str, items: list[tuple[str, str]], progress=None) -> str:
    """items: (görünen_ad, cv_text). İlan bir kez ayrıştırılır; tablo skora göre sıralanır."""
    if not job_text.strip():
        return "*İş ilanı gerekli.*"
    items = [(l, t) for l, t in items if t.strip()]
    if not items:
        return "*Değerlendirilecek CV yok.*"

    job_parsed = parse_job_text(job_text)  # tek sefer
    rows: list[dict[str, Any]] = []
    for i, (label, cv_txt) in enumerate(items):
        if progress is not None:
            progress((i, len(items)), desc=f"{label} değerlendiriliyor")
        res = run_cv_evaluation(cv_txt, job_text, job_parsed=job_parsed)
        rows.append({"label": label, **res})

    rows.sort(key=lambda r: r["score"], reverse=True)
    lines = [
        "| Sıra | Aday / Dosya | Skor | Karar | Doğrulanan alıntı | Başlıca eksikler | Not |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, r in enumerate(rows, 1):
        score = r["score"] if r["score"] >= 0 else "—"
        decision = DECISION_LABELS.get(r["decision"], r["decision"])
        missing = ", ".join(r["missing_skills"][:3]) or "—"
        note = "❌ hata" if r["error"] else ("⚠️ " + "; ".join(r["warnings"])[:60] if r["warnings"] else "")
        lines.append(
            f"| {i} | {r['label']} | {score} | {decision} | {r['verification'] or '—'} | {missing[:80]} | {note} |"
        )
    lines.append("\n_Skorlar yerel modelin çıktısıdır; karar vermeden önce kanıtlı bulguları inceleyin._")
    return "\n".join(lines)


# =============================================================================
# Gradio
# =============================================================================

with gr.Blocks(title="CV Agent v4", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# CV Değerlendirme Agent v4")
    gr.Markdown(
        "Doğrulanmış alıntılar + yapılandırılmış çıktı + hesaplanan skor/karar + toplu sıralama."
    )

    cv_text_state = gr.State("")

    with gr.Tabs():
        with gr.Tab("Giriş"):
            with gr.Row():
                with gr.Column():
                    cv_file = gr.File(label="CV (PDF/TXT)", type="filepath")
                    cv_status = gr.Textbox(label="CV durumu", interactive=False)
                    cv_preview = gr.Textbox(label="CV önizleme", lines=10, interactive=False)
                with gr.Column():
                    job_input = gr.Textbox(
                        label="İş ilanı", lines=14, placeholder="Pozisyon, gereksinimler..."
                    )
            eval_btn = gr.Button("Değerlendirmeyi başlat", variant="primary")
            eval_status = gr.Textbox(label="Durum", lines=5, interactive=False)

            gr.Markdown("### Toplu sıralama (isteğe bağlı)")
            batch_files = gr.File(label="Birden fazla CV seç", file_count="multiple", type="filepath")
            batch_btn = gr.Button("Aynı ilana göre sırala")
            batch_out = gr.Markdown("*Toplu sonuç burada.*")

        with gr.Tab("İlan özeti"):
            job_parsed_out = gr.Markdown("*İlan ayrıştırıldıktan sonra.*")

        with gr.Tab("Analiz"):
            with gr.Row():
                cv_info_out = gr.Markdown()
                match_out = gr.Markdown()
            gap_out = gr.Markdown()

        with gr.Tab("Rapor"):
            report_out = gr.Markdown()
            with gr.Row():
                dl_md = gr.Button("Raporu indir (.md)")
                dl_json = gr.Button("JSON indir")
            dl_file = gr.File(label="İndirilen dosya", visible=False)

        with gr.Tab("JSON"):
            json_out = gr.Textbox(label="report_json", lines=26, interactive=False)

        with gr.Tab("Critic"):
            critic_out = gr.Markdown()

        with gr.Tab("İz"):
            trace_out = gr.Markdown()

    def on_upload(path):
        text, status = load_cv_file(path)
        preview = text[:900] + "\n..." if len(text) > 900 else text
        return text, status, preview

    cv_file.change(
        fn=on_upload,
        inputs=[cv_file],
        outputs=[cv_text_state, cv_status, cv_preview],
    )

    def on_eval(cv_t, job_t):
        if not cv_t.strip():
            m = "*CV yok.*"
            return m, m, m, m, m, "{}", m, m, "⚠️ CV yükleyin."
        if not job_t.strip():
            m = "*İlan yok.*"
            return m, m, m, m, m, "{}", m, m, "⚠️ İlan girin."
        r = run_cv_evaluation(cv_t, job_t)
        return (
            r["job_parsed"], r["cv_info"], r["match"], r["gap"], r["report_md"],
            r["report_json"], r["critic"], r["trace"], r["status"],
        )

    eval_btn.click(
        fn=on_eval,
        inputs=[cv_text_state, job_input],
        outputs=[
            job_parsed_out, cv_info_out, match_out, gap_out, report_out,
            json_out, critic_out, trace_out, eval_status,
        ],
    )

    def on_dl_md(text):
        if not text or text.startswith("*"):
            return gr.File(visible=False)
        path = os.path.join(REPORT_DIR, f"rapor_v4_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return gr.File(value=path, visible=True)

    def on_dl_json(js):
        if not js or js.strip() in ("{}", ""):
            return gr.File(visible=False)
        path = os.path.join(REPORT_DIR, f"rapor_v4_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(js)
        return gr.File(value=path, visible=True)

    dl_md.click(fn=on_dl_md, inputs=[report_out], outputs=[dl_file])
    dl_json.click(fn=on_dl_json, inputs=[json_out], outputs=[dl_file])

    def on_batch(files, job_t, progress=gr.Progress()):
        if not job_t.strip():
            return "*İlan gerekli.*"
        if not files:
            return "*En az bir CV seçin.*"
        items: list[tuple[str, str]] = []
        for p in files:
            if not p:
                continue
            t, _ = load_cv_file(p)
            if t:
                items.append((os.path.basename(p), t))
        return run_batch_ranking(job_t, items, progress=progress)

    batch_btn.click(fn=on_batch, inputs=[batch_files, job_input], outputs=[batch_out])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7865)
