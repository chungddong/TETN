"""
Phase 4 검토 UI — Streamlit 기반
한 줄씩 검토하며 O/X/△ 판정 + 피드백 메모 입력
"""

import json
import streamlit as st
from pathlib import Path
import jsonlines

DATA_PATH = Path("data/output/final_glossary_v2.jsonl")
SAVE_PATH = Path("data/output/phase4_review_results.json")

st.set_page_config(page_title="용어 검토", layout="wide")

# ── 데이터 로드 ───────────────────────────────────────────────────
@st.cache_data
def load_entries():
    with jsonlines.open(DATA_PATH) as r:
        return list(r)

entries = load_entries()

# ── 검토 결과 로드/저장 ───────────────────────────────────────────
def load_results():
    if SAVE_PATH.exists():
        with open(SAVE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_results(results):
    with open(SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

if "results" not in st.session_state:
    st.session_state.results = load_results()

results = st.session_state.results

# ── 사이드바: 필터 및 진행 현황 ──────────────────────────────────
with st.sidebar:
    st.title("용어 검토")

    total = len(entries)
    reviewed = len(results)
    accepted = sum(1 for v in results.values() if v["acceptance"] == "O")
    rejected = sum(1 for v in results.values() if v["acceptance"] == "X")
    partial  = sum(1 for v in results.values() if v["acceptance"] == "△")

    st.metric("전체", total)
    col1, col2, col3 = st.columns(3)
    col1.metric("✅ O", accepted)
    col2.metric("❌ X", rejected)
    col3.metric("⚠️ △", partial)
    st.progress(reviewed / total)
    st.caption(f"{reviewed}/{total} 완료 ({reviewed/total*100:.1f}%)")

    st.divider()

    # 필터
    filter_opt = st.selectbox("표시", ["전체", "미검토", "O만", "X만", "△만",
                                       "자동수락만", "검토필요만", "자동거부만"])
    score_min = st.slider("final_score 최소", 0.0, 1.0, 0.0, 0.05)
    search = st.text_input("canonical 검색")

    st.divider()
    if st.button("💾 저장", use_container_width=True):
        save_results(results)
        st.success("저장 완료!")

# ── 항목 필터링 ──────────────────────────────────────────────────
def filter_entries(entries):
    filtered = [e for e in entries if e.get("final_score_v2", e.get("quality_score", 0)) >= score_min]
    if search:
        filtered = [e for e in filtered if search in e["canonical"]]
    if filter_opt == "미검토":
        filtered = [e for e in filtered if e["canonical"] not in results]
    elif filter_opt == "O만":
        filtered = [e for e in filtered if results.get(e["canonical"], {}).get("acceptance") == "O"]
    elif filter_opt == "X만":
        filtered = [e for e in filtered if results.get(e["canonical"], {}).get("acceptance") == "X"]
    elif filter_opt == "△만":
        filtered = [e for e in filtered if results.get(e["canonical"], {}).get("acceptance") == "△"]
    elif filter_opt == "자동수락만":
        filtered = [e for e in filtered if e.get("auto_decision") == "accept"]
    elif filter_opt == "검토필요만":
        filtered = [e for e in filtered if e.get("auto_decision") == "review"]
    elif filter_opt == "자동거부만":
        filtered = [e for e in filtered if e.get("auto_decision") == "reject"]
    return filtered

filtered = filter_entries(entries)

# ── 페이지네이션 ─────────────────────────────────────────────────
PAGE_SIZE = 10
total_pages = max(1, (len(filtered) - 1) // PAGE_SIZE + 1)

if "page" not in st.session_state:
    st.session_state.page = 0
if st.session_state.page >= total_pages:
    st.session_state.page = 0

col_prev, col_info, col_next = st.columns([1, 3, 1])
with col_prev:
    if st.button("◀ 이전", disabled=st.session_state.page == 0):
        st.session_state.page -= 1
        st.rerun()
with col_info:
    st.markdown(f"<center>{st.session_state.page+1} / {total_pages} 페이지  |  {len(filtered)}개 항목</center>", unsafe_allow_html=True)
with col_next:
    if st.button("다음 ▶", disabled=st.session_state.page >= total_pages - 1):
        st.session_state.page += 1
        st.rerun()

# ── 항목 표시 ────────────────────────────────────────────────────
page_entries = filtered[st.session_state.page * PAGE_SIZE : (st.session_state.page + 1) * PAGE_SIZE]

for entry in page_entries:
    key = entry["canonical"]
    prev = results.get(key, {})
    m = entry.get("metrics", {})

    final_score = entry.get("final_score_v2", entry.get("quality_score", 0))
    qs = entry.get("quality_score", 0)
    weirdness = entry.get("weirdness", 0)
    auto_dec = entry.get("auto_decision", "")

    score_color = "🟢" if final_score >= 0.6 else ("🟡" if final_score >= 0.43 else "🔴")
    auto_badge = {"accept": "✅자동수락", "reject": "❌자동거부", "review": "⚠️검토필요"}.get(auto_dec, "")

    with st.container(border=True):
        col_main, col_judge = st.columns([4, 1])

        with col_main:
            st.markdown(f"### {score_color} `{key}` {auto_badge}")

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("final_score", f"{final_score:.3f}")
            c2.metric("quality_score", f"{qs:.3f}")
            c3.metric("weirdness", f"{weirdness:.1f}")
            c4.metric("hdbscan_str", f"{m.get('hdbscan_strength', 0):.2f}")
            c5.metric("C-value", f"{m.get('cvalue', 0):.1f}")

            # variants
            variants = entry.get("variants", [])
            if variants:
                st.markdown(f"**variants ({len(variants)}개):** " + " · ".join(f"`{v}`" for v in variants[:8])
                            + (f" 외 {len(variants)-8}개" if len(variants) > 8 else ""))
            else:
                st.caption("variants 없음")

            # 정의
            definition = entry.get("definition") or ""
            st.markdown(f"**정의:** {definition}")

            domain = entry.get("is_domain_term", True)
            gold = entry.get("in_gold", False)
            st.caption(f"LLM 도메인판정: {'✅' if domain else '❌'}  |  gold 매칭: {'⭐' if gold else '-'}")

        with col_judge:
            st.markdown("**판정**")
            acceptance = st.radio(
                "판정",
                ["O", "X", "△", "미결"],
                index=["O", "X", "△", "미결"].index(prev.get("acceptance", "미결")),
                key=f"acc_{key}",
                label_visibility="collapsed",
            )

            feedback = st.text_area(
                "피드백",
                value=prev.get("feedback", ""),
                key=f"fb_{key}",
                height=80,
                placeholder="메모...",
            )

            if st.button("저장", key=f"save_{key}", use_container_width=True):
                results[key] = {
                    "acceptance": acceptance,
                    "feedback": feedback,
                    "quality_score": score,
                    "canonical": key,
                }
                st.session_state.results = results
                save_results(results)
                st.success("✓")

# ── 하단: 전체 저장 ──────────────────────────────────────────────
st.divider()
col_save, col_export = st.columns(2)
with col_save:
    if st.button("💾 전체 저장", use_container_width=True):
        save_results(results)
        st.success("저장 완료!")

with col_export:
    if st.button("📊 결과 분석", use_container_width=True):
        if results:
            o = sum(1 for v in results.values() if v["acceptance"] == "O")
            x = sum(1 for v in results.values() if v["acceptance"] == "X")
            d = sum(1 for v in results.values() if v["acceptance"] == "△")
            n = len(results)
            st.info(f"검토 {n}개 | O: {o} ({o/n*100:.1f}%) | X: {x} ({x/n*100:.1f}%) | △: {d} ({d/n*100:.1f}%)")

            # quality_score 구간별 acceptance rate
            import pandas as pd
            rows = []
            for v in results.values():
                qs = v.get("quality_score", 0)
                tier = "0.6+" if qs >= 0.6 else ("0.4~0.6" if qs >= 0.4 else "~0.4")
                rows.append({"tier": tier, "acceptance": v["acceptance"]})
            df = pd.DataFrame(rows)
            if not df.empty:
                summary = df.groupby(["tier", "acceptance"]).size().unstack(fill_value=0)
                st.dataframe(summary)
