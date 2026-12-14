# 💊 Agente Farmacêutico com RAG: explicador de bulas

Assistente virtual que responde dúvidas de pacientes sobre medicamentos usando **apenas as informações da bula oficial**. Foi construído com **RAG (Retrieval-Augmented Generation)**, LangChain e modelos 100% gratuitos.

> Projeto prático do curso **Arquiteturas RAG com LLMs: embeddings, busca semântica e criação de agentes com LangChain** (Alura), adaptado para rodar sem custo e com melhorias na busca.

---

## 🎯 O problema

Bulas de medicamentos são longas, técnicas e difíceis de entender. Um chatbot comum responde "de memória" e pode **inventar doses ou informações**, o que é perigoso na área da saúde.

Este agente resolve isso porque:
- responde **somente com base nos trechos da bula**;
- usa **linguagem simples** para o paciente;
- diz **"não encontrei essa informação na bula"** quando a resposta não está lá, em vez de inventar;
- permite **rastrear** de qual trecho e página veio cada informação.

Medicamentos usados: **dipirona** e **paracetamol**.

---

## 🏗️ Arquitetura

```mermaid
flowchart LR
    A[PDFs das bulas] --> B[Chunks de 600 caracteres]
    B --> C[Metadados: medicamento + categoria]
    C --> D[Embeddings multilíngues]
    D --> E[(Chroma - banco vetorial)]
    P[Pergunta do paciente] --> F{Busca híbrida}
    E --> F
    F --> G[Trechos relevantes]
    G --> H[Gemini]
    P --> H
    H --> R[Resposta baseada na bula]
```

1. **Carregamento:** leitura dos PDFs com `PyPDFLoader`.
2. **Chunking:** divisão em pedaços de 600 caracteres, com 150 de sobreposição (`RecursiveCharacterTextSplitter`).
3. **Enriquecimento com metadados:** cada chunk recebe o `medicamento` e a `categoria` (contraindicação, posologia, reações adversas, interações, superdosagem etc.).
4. **Embeddings:** cada chunk vira um vetor com um modelo multilíngue do Hugging Face.
5. **Banco vetorial:** os vetores e os metadados ficam no **Chroma**.
6. **Busca híbrida:** combina filtro por metadados, busca semântica e busca por palavra-chave.
7. **Geração:** o **Gemini** escreve a resposta usando só os trechos encontrados.

---

## 🧠 Conceitos aplicados

| Conceito | Como foi usado no projeto |
|---|---|
| **RAG (Retrieval-Augmented Generation)** | O LLM responde com base em trechos recuperados das bulas, e não "de memória". Isso reduz as alucinações. |
| **Chunking** | As bulas foram divididas em 61 chunks de 600 caracteres, com 150 de sobreposição (*overlap*) para não cortar informações no meio. |
| **Metadados** | Cada chunk recebeu `medicamento`, `categoria`, `source` e `page`. Eles servem para filtrar a busca e rastrear a origem de cada resposta. |
| **Embeddings** | Cada chunk foi convertido em um vetor de 384 dimensões que representa o seu significado. Trechos com sentido parecido ficam próximos no espaço vetorial. |
| **Busca semântica** | Encontra trechos pelo **significado**, mesmo sem palavras iguais às da pergunta. |
| **Banco vetorial** | O Chroma guarda os vetores e os metadados e faz a busca por similaridade. |
| **Filtragem por metadados** | Uma pergunta sobre "contraindicações da dipirona" busca só nos chunks com `medicamento=dipirona` e `categoria=contraindicacao`. |
| **Busca híbrida** | Combina a busca semântica com a busca por palavra-chave, para cobrir os casos em que uma das duas falha. |
| **Engenharia de prompt** | O prompt obriga o modelo a responder só com o contexto, em linguagem simples, e a admitir quando não encontrar a informação. |

---

## 🛠️ Tecnologias

| Função | Ferramenta |
|---|---|
| Orquestração | LangChain |
| Leitura de PDF | `PyPDFLoader` (pypdf) |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` (Sentence-Transformers, gratuito) |
| Banco vetorial | Chroma |
| LLM | Google Gemini (`gemini-3.5-flash-lite`, plano gratuito) |
| Ambiente | Google Colab |

---

## 🚀 Melhorias em relação ao projeto original do curso

| | Curso | Este projeto |
|---|---|---|
| Embeddings e LLM | OpenAI (pago) | Hugging Face + Gemini (**gratuito**) |
| Código | Imports antigos do LangChain e `RetrievalQA` | LangChain atual, com a cadeia montada passo a passo |
| Categorias | `"indicação"` testada antes de `"contraindicação"` (classificação errada) | Ordem corrigida e uso de radicais (singular e plural) |
| Chunks sem título de seção | Caíam em "geral" | **Herdam a categoria** do chunk anterior |
| Busca | Só semântica | **Híbrida:** metadados + semântica + palavra-chave |
| Chave de API | No código | Guardada nos **Secrets do Colab** |

### Por que a busca híbrida?
Nos testes, a pergunta *"A dipirona pode causar sonolência?"* recebia **"não encontrei"**, mas a palavra estava na bula, num trecho sobre **superdosagem**. O modelo de embeddings não ligou a pergunta ao trecho. A busca por palavra-chave cobriu essa falha, e o agente passou a responder corretamente, com o contexto certo.

---

## ✅ Resultados dos testes

| Pergunta | Resposta do agente (resumo) | Resultado |
|---|---|---|
| Quais são as contraindicações da dipirona? | Alergia à dipirona ou a pirazolonas, problemas na medula óssea, broncoespasmo com analgésicos, porfiria, deficiência de G6PD, gravidez e amamentação, menores de 15 anos | ✅ |
| Qual é a posologia do paracetamol para adultos? | 325 a 500 mg a cada 3 horas, ou 325 a 650 mg a cada 4 horas, no máximo 4 g por dia | ✅ |
| A dipirona pode causar sonolência? | A bula cita sonolência entre os sintomas de **doses muito elevadas** | ✅ (depois da busca híbrida) |
| Posso tomar paracetamol com bebida alcoólica? | Não. O álcool aumenta os efeitos tóxicos do paracetamol | ✅ |
| Qual o preço da dipirona? *(pegadinha)* | "Não encontrei essa informação na bula." | ✅ não inventou |

---

## ▶️ Como executar

1. Abra o notebook `projeto2_rag_bulas.ipynb` no [Google Colab](https://colab.research.google.com/).
2. Gere uma chave gratuita do Gemini em [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
3. No Colab, clique no ícone de 🔑 (**Secrets**) e crie um secret com o nome `GOOGLE_API_KEY` e a sua chave como valor. Ative a opção **Acesso ao notebook**.
4. Envie os arquivos `dipirona.pdf` e `paracetamol.pdf` pela pasta 📁 do Colab.
5. Vá em **Ambiente de execução → Executar tudo**.

Para fazer novas perguntas:

```python
perguntar("Sua pergunta aqui", mostrar_trechos=True)
```

Use `mostrar_trechos=True` para ver de qual trecho e página da bula veio cada informação.

---

## ⚠️ Limitações

- A classificação das categorias é feita por palavras-chave e pode errar quando o título de uma seção é cortado entre dois chunks.
- O modelo de embeddings gratuito é menor que os modelos pagos, por isso a busca híbrida foi necessária.
- A base contém só duas bulas. Para outros medicamentos, é preciso adicionar os PDFs.

---

## ⚕️ Aviso

Este é um **projeto de estudo**. As respostas **não substituem a orientação de um médico ou farmacêutico**.

---

## 📚 Créditos

- Curso: *Arquiteturas RAG com LLMs: embeddings, busca semântica e criação de agentes com LangChain*, [Alura](https://www.alura.com.br/)
- Bulas: material do curso, também disponíveis no [Bulário Eletrônico da Anvisa](https://www.gov.br/anvisa/pt-br/sistemas/bulario-eletronico)
