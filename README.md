# Chatbot de Atendimento e Suporte com RAG 🤖

Este projeto implementa um chatbot inteligente utilizando a técnica de **Retrieval-Augmented Generation (RAG)** para responder dúvidas com base em documentos reais (PDFs). A solução utiliza o framework **LangChain**, modelos da **Groq** e uma interface interativa com **Streamlit**.

## 🚀 Funcionalidades

- **Processamento de Documentos**: Leitura e extração de texto de arquivos PDF localizados na pasta `documento/`.
- **RAG (Retrieval-Augmented Generation)**: Combina a potência de LLMs com uma base de conhecimento privada.
- **Memória de Contexto**: O chatbot é capaz de manter o histórico da conversa (`History Aware Retriever`), permitindo perguntas de acompanhamento.
- **Interface Web**: Chat interativo e moderno construído com Streamlit.
- **Busca Vetorial**: Utiliza FAISS para busca por similaridade semântica eficiente.

## 🛠️ Tecnologias Utilizadas

- **[LangChain](https://python.langchain.com/)**: Framework principal para orquestração da pipeline de IA.
- **[Groq Cloud](https://groq.com/)**: Infraestrutura de inferência de baixa latência para modelos como Llama 3.
- **[Streamlit](https://streamlit.io/)**: Criação da interface de usuário.
- **[FAISS](https://github.com/facebookresearch/faiss)**: Biblioteca para busca eficiente em bancos de dados vetoriais.
- **[HuggingFace Embeddings](https://huggingface.co/sentence-transformers)**: Modelos para conversão de texto em vetores (embeddings).
- **[PyMuPDF](https://pymupdf.readthedocs.io/)**: Extração de texto de documentos PDF.

## 📂 Arquitetura do Projeto

A estrutura foi desenhada seguindo boas práticas de modularização:

```text
ia_llm_financeiro/
├── app.py                # Ponto de entrada da interface Streamlit
├── documento/            # Pasta para colocar os arquivos PDF de conhecimento
├── index_faiss/          # Banco de dados vetorial local (gerado automaticamente)
├── src/
│   ├── config.py         # Configurações globais (Modelo, Temperatura, Embeddings)
│   ├── document_processor.py # Lógica de processamento, chunking e indexação
│   └── rag_chain.py      # Configuração da pipeline LangChain (RAG) avançada
├── requirements.txt      # Dependências do projeto
└── .env.example          # Exemplo de configuração de chaves de API
```

## 🧠 Melhorias de Inteligência Aplicadas

Para tornar o chatbot mais "inteligente" e preciso, foram implementadas as seguintes melhorias técnicas:

1.  **Modelo de Embeddings Superior**: Alterado para `BAAI/bge-m3`, que possui melhor compreensão semântica e suporte a múltiplos idiomas em comparação ao modelo anterior.
2.  **Refinamento do Retriever (MMR)**: Implementada a busca **Maximum Marginal Relevance (MMR)** com parâmetros otimizados (`k=5`, `fetch_k=10`). Isso garante que os trechos recuperados sejam não apenas relevantes, mas também diversos, evitando redundâncias na resposta.
3.  **Prompt Engineering Avançado**: O prompt do sistema foi reestruturado com diretrizes claras de comportamento, suporte a Markdown e instruções de fallback para casos onde a informação não consta nos documentos.
4.  **Ajuste de Temperatura**: Reduzida a temperatura do modelo para `0.3`, priorizando a precisão factual e a consistência técnica sobre a criatividade, essencial para suporte e atendimento.
5.  **Memória de Contexto Aprimorada**: Utilização de um `History Aware Retriever` que reformula perguntas do usuário baseando-se no histórico para garantir que o contexto da conversa nunca seja perdido.

### Fluxo de Funcionamento
1. **Indexação**: Os PDFs em `documento/` são divididos em chunks e convertidos em embeddings.
2. **Armazenamento**: Os vetores são salvos localmente em um índice FAISS.
3. **Recuperação**: Quando o usuário pergunta, o sistema busca os trechos mais relevantes no índice.
4. **Geração**: A LLM recebe a pergunta + histórico + contexto recuperado para gerar uma resposta precisa em português.

## ⚙️ Configuração e Instalação

### Pré-requisitos
- Python 3.10 ou superior.
- Uma chave de API da [Groq](https://console.groq.com/).

### Notas sobre Dependências
> **Importante**: Este projeto utiliza a série **0.2** do ecossistema LangChain. Além disso, as bibliotecas `torch` e `torchvision` são necessárias para o processamento de modelos HuggingFace integrados ao Streamlit. Versões inconsistentes podem causar erros de importação. Sempre utilize o `requirements.txt` fornecido para garantir a compatibilidade.

### Passo a Passo

1. **Clone o repositório**:
   ```bash
   git clone <url-do-repositorio>
   cd ia_llm_financeiro
   ```

2. **Instale as dependências**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure as variáveis de ambiente**:
   - Renomeie o arquivo `.env.example` para `.env`.
   - Adicione sua `GROQ_API_KEY` no arquivo.
   - **Aviso de Segurança**: Nunca faça commit do arquivo `.env`. Ele já está listado no `.gitignore` para sua proteção.

4. **Adicione seus documentos**:
   - Coloque os arquivos PDF que servirão de base de conhecimento na pasta `documento/`.

## 🖥️ Como Executar

Para iniciar o chatbot, execute o comando abaixo no terminal:

```bash
streamlit run app.py
```

Acesse a URL indicada (geralmente `http://localhost:8501`) no seu navegador.

---
Desenvolvido como parte do projeto de Atendimento e Suporte Inteligente com LLMs.
