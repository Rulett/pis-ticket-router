"""Demo web UI: sends a ticket to the REST API, shows the chosen route and
lets an operator confirm or correct the category.

The UI never loads the model itself; it talks to the API at ``API_URL``.
"""
from __future__ import annotations

import os

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
CATEGORY_RU = {
    "tech_support": "Технический сбой",
    "billing": "Оплата и документы",
    "access": "Доступ и учётные записи",
    "product_info": "Консультация по продукту",
    "security_incident": "Инцидент безопасности",
}
PRIORITY_RU = {"critical": "критический", "high": "высокий", "normal": "обычный", "low": "низкий"}
EXAMPLES = {
    "— выберите пример —": ("", ""),
    "Ошибка при экспорте": ("Не выгружается отчёт", "При экспорте отчёта в Excel страница зависает и через минуту выдаёт ошибку 500."),
    "Двойное списание": ("Списали дважды", "С карты дважды списали оплату за тариф Бизнес, верните лишний платёж."),
    "Блокировка аккаунта": ("Не могу войти", "После трёх попыток ввода пароля учётную запись заблокировало, помогите восстановить доступ."),
    "Вопрос о функциях": ("Интеграция", "Подскажите, есть ли у вас интеграция с Битрикс24 и сколько она стоит?"),
    "Подозрительный вход": ("Чужой вход", "Ночью в аккаунт кто-то зашёл из другой страны и выгрузил базу клиентов."),
}

st.set_page_config(page_title="Маршрутизация тикетов", page_icon="📨", layout="centered")
st.title("Маршрутизация тикетов техподдержки")


@st.cache_data(ttl=10)
def get_health() -> dict | None:
    """Fetch the API health status, cached for 10 seconds.

    Returns:
        The ``/health`` response, or None if the API is unreachable.
    """
    try:
        return httpx.get(f"{API_URL}/health", timeout=3).json()
    except httpx.HTTPError:
        return None


health = get_health()
if health is None:
    st.error("API недоступно. Проверьте, что сервис api запущен.")
elif not health.get("model_loaded"):
    st.warning("API работает, но модель не загружена (статус degraded).")
else:
    st.success(f"API доступно, модель: {health['model']}")

example = st.selectbox("Пример обращения", list(EXAMPLES))
subj_default, body_default = EXAMPLES[example]
with st.form("ticket"):
    subject = st.text_input("Тема", value=subj_default, max_chars=300)
    body = st.text_area("Текст обращения", value=body_default, height=150, max_chars=5000)
    submitted = st.form_submit_button("Определить очередь")

if submitted:
    if not body.strip():
        st.warning("Введите текст обращения.")
        st.stop()
    try:
        resp = httpx.post(f"{API_URL}/v1/tickets/classify", json={"subject": subject, "body": body}, timeout=30)
    except httpx.HTTPError as exc:
        st.error(f"Не удалось обратиться к API: {exc}")
        st.stop()
    if resp.status_code == 422:
        for d in resp.json().get("details", []):
            st.warning(f"Ошибка ввода: {d['message']}")
        st.stop()
    if resp.status_code != 200:
        st.error(f"API вернуло ошибку {resp.status_code}: {resp.text[:300]}")
        st.stop()

    r = resp.json()
    st.session_state["last"] = r
    st.session_state.setdefault("history", []).insert(0, {
        "Тема": subject, "Категория": CATEGORY_RU.get(r["category"], r["category"]),
        "Уверенность": round(r["confidence"], 3), "Очередь": r["queue"]["name"]})

r = st.session_state.get("last")
if r:
    q = r["queue"]
    st.markdown(
        f"**Категория:** {CATEGORY_RU.get(r['category'], r['category'])}  \n"
        f"**Уверенность:** {r['confidence'] * 100:.1f} %  \n"
        f"**Очередь:** {q['name']} ({q['queue_id']}), приоритет {PRIORITY_RU.get(q['priority'], q['priority'])}, "
        f"SLA {q['sla_hours']} ч")
    if r["needs_manual_review"]:
        st.warning("Уверенность ниже порога, поэтому тикет направлен на ручную сортировку.")
    probs = pd.DataFrame({"Категория": [CATEGORY_RU.get(k, k) for k in r["probabilities"]],
                          "Вероятность": list(r["probabilities"].values())}).sort_values("Вероятность", ascending=False)
    st.dataframe(probs, hide_index=True, use_container_width=True, column_config={
        "Вероятность": st.column_config.ProgressColumn("Вероятность", min_value=0.0, max_value=1.0, format="%.3f")})
    st.caption(f"request_id={r['request_id']} · модель {r['model']} · {r['latency_ms']} мс")

    with st.form("feedback"):
        st.markdown("**Проверка оператором**")
        categories = list(CATEGORY_RU)
        correct = st.selectbox("Верная категория", categories, index=categories.index(r["category"]),
                               format_func=lambda c: CATEGORY_RU[c])
        comment = st.text_input("Комментарий", max_chars=1000)
        if st.form_submit_button("Сохранить"):
            try:
                fb = httpx.post(f"{API_URL}/v1/tickets/{r['request_id']}/feedback",
                                json={"correct_category": correct, "comment": comment}, timeout=10)
            except httpx.HTTPError as exc:
                st.error(f"Не удалось обратиться к API: {exc}")
            else:
                if fb.status_code == 201:
                    st.success("Решение сохранено и попадёт в данные для дообучения.")
                else:
                    st.error(f"API вернуло ошибку {fb.status_code}: {fb.text[:300]}")

if st.session_state.get("history"):
    st.subheader("История запросов")
    st.dataframe(pd.DataFrame(st.session_state["history"]), use_container_width=True)
