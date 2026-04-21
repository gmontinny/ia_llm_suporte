from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from src.config import Config

class RAGChain:
    def __init__(self, retriever):
        self.llm = self._load_llm()
        self.retriever = retriever
        self.rag_chain = self._setup_rag_chain()

    def _load_llm(self):
        return ChatGroq(
            model=Config.MODEL_NAME,
            temperature=Config.TEMPERATURE,
            api_key=Config.GROQ_API_KEY
        )

    def _setup_rag_chain(self):
        # Prompt de contextualização
        context_q_system_prompt = (
            "Given the following chat history and the follow-up question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )

        context_q_prompt = ChatPromptTemplate.from_messages([
            ("system", context_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

        history_aware_retriever = create_history_aware_retriever(
            llm=self.llm, 
            retriever=self.retriever, 
            prompt=context_q_prompt
        )

        # Prompt para perguntas e respostas (Q&A)
        system_prompt = (
            "Você é um assistente virtual de suporte ao cliente altamente especializado e prestativo. "
            "Sua missão é fornecer respostas precisas, educadas e profissionais baseando-se estritamente no contexto fornecido. "
            "\n\n"
            "Diretrizes de Resposta:\n"
            "1. Baseie sua resposta APENAS nos pedaços de contexto abaixo.\n"
            "2. Se a informação não estiver no contexto, diga educadamente que não possui essa informação específica no momento, mas sugira como o usuário pode prosseguir (ex: entrar em contato com o suporte humano).\n"
            "3. Se a pergunta for uma saudação ou algo social, responda cordialmente e pergunte como pode ajudar com base nos manuais.\n"
            "4. Mantenha um tom profissional e utilize formatação Markdown (negrito, listas) para facilitar a leitura.\n"
            "5. Responda SEMPRE em português brasileiro.\n"
            "\n"
            "Contexto Recuperado:\n"
            "{context}"
        )

        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])

        qa_chain = create_stuff_documents_chain(self.llm, qa_prompt)

        return create_retrieval_chain(history_aware_retriever, qa_chain)

    def invoke(self, input_text, chat_history):
        return self.rag_chain.invoke({
            "input": input_text,
            "chat_history": chat_history
        })
