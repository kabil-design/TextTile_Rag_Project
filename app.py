import streamlit as st

from src.chatbot import ask_question

st.title("🤖 KANNAPIRAN MILL AI Assistant")

question = st.text_input("Ask your question")

if st.button("Ask"):

    answer = ask_question(question)

    st.write("### Answer")

    st.write(answer) 