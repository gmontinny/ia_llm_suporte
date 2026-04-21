import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from src.document_processor import DocumentProcessor
from src.rag_chain import RAGChain
from src.config import Config

st.set_page_config(page_title="Chatbot de Atendimento RAG 🤖", page_icon="🤖")

st.title("Atendimento e Suporte Inteligente")
st.markdown("---")

# Inicialização do processador de documentos e chain
if "processor" not in st.session_state:
    st.session_state.processor = DocumentProcessor()

if "retriever" not in st.session_state:
    with st.spinner("Carregando base de conhecimento..."):
        vectorstore = st.session_state.processor.load_vectorstore()
        if not vectorstore:
            vectorstore = st.session_state.processor.process_documents()
        
        if vectorstore:
            st.session_state.retriever = st.session_state.processor.get_retriever(vectorstore)
        else:
            st.error("Nenhum documento encontrado na pasta 'documento'.")
            st.stop()

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = RAGChain(st.session_state.retriever)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        AIMessage(content="Olá! Sou seu assistente virtual. Como posso ajudar você hoje?")
    ]

# Sidebar para configurações
with st.sidebar:
    st.header("Configurações")
    if st.button("Recarregar Documentos"):
        with st.spinner("Processando..."):
            vectorstore = st.session_state.processor.process_documents()
            st.session_state.retriever = st.session_state.processor.get_retriever(vectorstore)
            st.session_state.rag_chain = RAGChain(st.session_state.retriever)
            st.success("Documentos recarregados!")

# Exibição do histórico de chat
for message in st.session_state.chat_history:
    if isinstance(message, AIMessage):
        with st.chat_message("AI"):
            st.write(message.content)
    elif isinstance(message, HumanMessage):
        with st.chat_message("Human"):
            st.write(message.content)

# Input do usuário
user_input = st.chat_input("Digite sua dúvida aqui...")

if user_input:
    # Adicionar mensagem do usuário ao histórico
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    with st.chat_message("Human"):
        st.write(user_input)

    # Geração da resposta
    with st.chat_message("AI"):
        with st.spinner("Pensando..."):
            try:
                response = st.session_state.rag_chain.invoke(
                    user_input, 
                    st.session_state.chat_history
                )
                answer = response["answer"]
                
                # Limpeza de tags (caso use modelos como DeepSeek)
                if "</think>" in answer:
                    answer = answer.split("</think>")[-1].strip()
                
                st.write(answer)
                st.session_state.chat_history.append(AIMessage(content=answer))
            except Exception as e:
                st.error(f"Ocorreu um erro: {e}")
