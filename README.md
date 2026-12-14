# ⚽ FutStats AI — Análise Inteligente de Partidas de Futebol

Plataforma de análise esportiva baseada em dados oficiais da **StatsBomb (`statsbombpy`)** e **Modelos de Linguagem (Google Gemini)**, desenvolvida em **duas abordagens independentes**:
1. **API REST (`FastAPI` + `Pydantic` + `LLM`):** Endpoints estruturados para sumarização de partidas, perfis individuais de atletas e narração personalizada.
2. **Aplicação Interativa (`Streamlit` + `LangChain ReAct Agent` + `Tools`):** Painel analítico com filtros de eventos, gráficos comparativos e agente conversacional autônomo.

---

## 1. Arquitetura e Estrutura do Projeto

```text
football-match-ai/
├── api/
│   ├── __init__.py
│   ├── main.py              # Endpoints FastAPI (/match_summary, /player_profile, /match_narration)
│   └── schemas.py           # Validação de entradas e saídas com Pydantic
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Integração com StatsBombPy e cache de eventos
│   ├── stats_engine.py      # Extração de placar, gols, cartões, minutagem e estatísticas
│   ├── llm_services.py      # Sumarização, análise de scout e narração por estilo via Gemini
│   └── react_agent.py       # Agente ReAct (LangGraph/LangChain) e ferramentas (@tool)
├── tests/
│   └── test_pipeline.py     # Suíte automatizada de testes (StatsBomb, FastAPI e ReAct)
├── app.py                   # Interface web interativa em Streamlit
├── requirements.txt         # Dependências do projeto
├── .env.example             # Modelo de configuração da chave GOOGLE_API_KEY
└── README.md                # Documentação completa
```

---

## 2. Configuração do Ambiente e Execução

### Pré-requisitos
* Python 3.8 ou superior
* Chave de API do Google AI Studio (`GOOGLE_API_KEY`)

### Instalação
1. **Clone o repositório e acesse a pasta:**
   ```bash
   git clone https://github.com/carolinarcpassos/football-match-ai.git
   cd football-match-ai
   ```

2. **Crie e ative o ambiente virtual:**
   ```bash
   python -m venv .venv
   # Linux/macOS:
   source .venv/bin/activate
   # Windows:
   .venv\Scripts\activate
   ```

3. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure a variável de ambiente:**
   ```bash
   cp .env.example .env
   # Edite o arquivo .env e adicione sua GOOGLE_API_KEY
   ```

### Execução das Abordagens
* **Abordagem 1 — API FastAPI:**
  ```bash
  uvicorn api.main:app --reload --port 8000
  ```
  Documentação Swagger disponível em `http://localhost:8000/docs`.

* **Abordagem 2 — Interface Web Streamlit + Agente ReAct:**
  ```bash
  streamlit run app.py
  ```
  Interface disponível em `http://localhost:8501`.

* **Bateria de Testes Automatizados:**
  ```bash
  python -m tests.test_pipeline
  ```

---

## 3. Exemplos de Entrada e Saída das Funcionalidades

### A. Endpoint `POST /match_summary` (Sumarização com LLM)
**Entrada (JSON):**
```json
{
  "match_id": 3869685
}
```
**Saída (JSON):**
```json
{
  "match_id": 3869685,
  "time_a": "Argentina",
  "time_b": "France",
  "placar": { "Argentina": 3, "France": 3 },
  "placar_penaltis": { "Argentina": 4, "France": 2 },
  "sumario": "Argentina e França empataram em 3 a 3 em uma final histórica decidida nos pênaltis (4 a 2 para os argentinos). Os destaques ofensivos foram Lionel Messi, autor de dois gols, e Kylian Mbappé, que marcou um hat-trick pela França, além de Ángel Di María e Randal Kolo Muani."
}
```

### B. Endpoint `POST /player_profile` (Perfil Detalhado de Jogador)
**Entrada (JSON):**
```json
{
  "match_id": 3869685,
  "player_name": "Messi"
}
```
**Saída (JSON):**
```json
{
  "match_id": 3869685,
  "jogador": "Lionel Andrés Messi Cuccittini",
  "equipe": "Argentina",
  "minutos_jogados": 120,
  "gols": 2,
  "assistencias": 0,
  "passes_totais": 60,
  "passes_certos": 49,
  "precisao_passes_pct": 81.7,
  "finalizacoes_totais": 6,
  "finalizacoes_no_alvo": 4,
  "desarmes": 1,
  "interceptacoes": 0,
  "faltas_cometidas": 1,
  "analise_tecnica_llm": "Atuação decisiva ao longo dos 120 minutos, combinando alto volume de criação (49 passes certos com 81,7% de precisão) e eficiência nas conclusões, convertendo 2 gols em 4 finalizações no alvo."
}
```

### C. Endpoint `POST /match_narration` (Narração Personalizada)
**Entrada (JSON):**
```json
{
  "match_id": 3869685,
  "style": "humoristico"
}
```
**Saída (JSON):**
```json
{
  "match_id": 3869685,
  "estilo": "humoristico",
  "confronto": "Argentina x France",
  "narracao": "Segura o coração, torcedor! A Argentina abriu 2 a 0 com Messi e Di María e parecia que ia passear no parque, até Mbappé resolver acordar aos 80 minutos e empatar tudo em dois minutos..."
}
```

### D. Agente ReAct com LangChain (`Streamlit`)
* **Pergunta:** *"Quem deu mais passes na partida?"*
  * **Action:** `ranking_estatistico_partida(match_id=3869685, fundamento='passes')`
  * **Resposta:** *"O jogador com maior número de passes na partida foi Rodrigo De Paul (Argentina), com 96 passes tentados."*
* **Pergunta:** *"Qual jogador teve mais finalizações no primeiro tempo?"*
  * **Action:** `ranking_estatistico_partida(match_id=3869685, fundamento='finalizacoes', periodo=1)`
  * **Resposta:** *"No primeiro tempo, Ángel Di María e Julián Álvarez lideraram em finalizações na partida."*