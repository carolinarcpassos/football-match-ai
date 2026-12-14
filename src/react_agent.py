import json
from typing import Any, Dict, List, Optional
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from src.data_loader import obter_dados_brutos_partida
from src.llm_services import obter_cliente_llm
from src.stats_engine import gerar_perfil_jogador


@tool
def consultar_eventos_partida(
    match_id: int,
    tipo_evento: Optional[str] = None,
    periodo: Optional[int] = None,
    nome_jogador: Optional[str] = None,
) -> str:
    """Consulta eventos específicos de uma partida (ex.: 'Shot', 'Pass', 'Foul Committed', 'Substitution').
    Permite filtrar por período (1 = 1º tempo, 2 = 2º tempo, 3 = 1º tempo prorrogação, 4 = 2º tempo prorrogação)
    e/ou pelo nome do jogador. Retorna a contagem total e uma amostra dos lances encontrados.
    """
    try:
        df = obter_dados_brutos_partida(match_id)
        filtrado = df.copy()

        if periodo is not None:
            filtrado = filtrado[filtrado["period"] == periodo]

        if tipo_evento:
            termo_tipo = tipo_evento.strip().lower()
            filtrado = filtrado[filtrado["type"].str.lower().str.contains(termo_tipo, na=False)]

        if nome_jogador:
            termo_jog = nome_jogador.strip().lower()
            filtrado = filtrado[filtrado["player"].str.lower().str.contains(termo_jog, na=False)]

        amostra = []
        for _, row in filtrado.head(15).iterrows():
            amostra.append(
                {
                    "minuto": int(row.get("minute", 0)),
                    "periodo": int(row.get("period", 1)),
                    "equipe": row.get("team"),
                    "jogador": row.get("player"),
                    "tipo": row.get("type"),
                    "desfecho_finalizacao": row.get("shot_outcome")
                    if str(row.get("shot_outcome")) != "nan"
                    else None,
                }
            )

        resultado = {
            "match_id": match_id,
            "filtros_aplicados": {
                "tipo_evento": tipo_evento,
                "periodo": periodo,
                "nome_jogador": nome_jogador,
            },
            "total_eventos_encontrados": int(len(filtrado)),
            "amostra_primeiros_15": amostra,
        }
        return json.dumps(resultado, ensure_ascii=False)
    except Exception as exc:
        return f"Erro ao consultar eventos da partida: {str(exc)}"


@tool
def comparar_jogadores_partida(match_id: int, jogador_1: str, jogador_2: str) -> str:
    """Compara estatísticas completas (minutos, gols, assistências, passes, precisão,
    finalizações e desarmes) entre dois jogadores da mesma partida.
    """
    try:
        perfil_1 = gerar_perfil_jogador(match_id, jogador_1)
        perfil_2 = gerar_perfil_jogador(match_id, jogador_2)
        comparacao = {
            "match_id": match_id,
            "jogador_1": perfil_1,
            "jogador_2": perfil_2,
        }
        return json.dumps(comparacao, ensure_ascii=False)
    except Exception as exc:
        return f"Erro ao comparar jogadores: {str(exc)}"


@tool
def ranking_estatistico_partida(
    match_id: int,
    fundamento: str = "passes",
    periodo: Optional[int] = None,
) -> str:
    """Retorna o Top 5 jogadores com maior quantidade de um fundamento na partida,
    podendo filtrar por período (1 = 1º tempo, 2 = 2º tempo).
    Fundamentos aceitos: 'passes', 'passes_certos', 'finalizacoes', 'gols', 'desarmes', 'faltas'.
    """
    try:
        df = obter_dados_brutos_partida(match_id)
        if periodo is not None:
            df = df[df["period"] == periodo]
        else:
            df = df[df["period"] <= 4]

        chave = fundamento.strip().lower()
        if chave == "passes":
            sub = df[df["type"] == "Pass"]
        elif chave == "passes_certos":
            sub = df[(df["type"] == "Pass") & (df["pass_outcome"].isna())]
        elif chave == "finalizacoes":
            sub = df[df["type"] == "Shot"]
        elif chave == "gols":
            sub = df[(df["type"] == "Shot") & (df["shot_outcome"] == "Goal")]
        elif chave == "desarmes":
            sub = df[(df["type"] == "Duel") & (df["duel_type"] == "Tackle")]
        elif chave == "faltas":
            sub = df[df["type"] == "Foul Committed"]
        else:
            return (
                f"Erro: Fundamento '{fundamento}' não reconhecido. "
                "Use: 'passes', 'passes_certos', 'finalizacoes', 'gols', 'desarmes' ou 'faltas'."
            )

        contagem = sub["player"].dropna().value_counts().head(5)
        ranking = [
            {"posicao": idx, "jogador": jog, "quantidade": int(qtd)}
            for idx, (jog, qtd) in enumerate(contagem.items(), start=1)
        ]

        return json.dumps(
            {
                "match_id": match_id,
                "fundamento": chave,
                "periodo": periodo if periodo else "Partida completa (sem pênaltis)",
                "top_5": ranking,
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        return f"Erro ao gerar ranking estatístico: {str(exc)}"


SYSTEM_PROMPT_AGENT = """Você é o FutStats Agent, um especialista em análise de dados e scout de futebol conectado à base oficial StatsBomb.
Você atua seguindo rigorosamente o ciclo ReAct (Raciocinar -> Agir -> Observar):

1. RACIOCINAR (Thought): Leia a pergunta do usuário e o `match_id` informado no contexto. Determine qual ferramenta responde com precisão à dúvida.
2. AGIR (Action): Utilize as ferramentas disponíveis:
   - `ranking_estatistico_partida`: ideal para perguntas sobre líderes (ex.: "quem deu mais passes?", "quem finalizou mais no 1º tempo?").
   - `comparar_jogadores_partida`: ideal para comparar dois atletas lado a lado.
   - `consultar_eventos_partida`: ideal para listar ou contar lances específicos por período, tipo ou atleta.
3. OBSERVAR (Observation): Leia o JSON retornado pela ferramenta. Nunca invente números ou nomes de atletas.
4. RESPONDER: Entregue uma resposta clara, objetiva e embasada nos dados reais obtidos."""


class FootballReActAgent:
    """Encapsula o agente ReAct com LangChain/LangGraph, ferramentas StatsBomb e memória."""

    def __init__(self, model_name: str = "gemini-3.5-flash-lite"):
        self.llm = obter_cliente_llm(model_name=model_name)
        self.tools = [
            consultar_eventos_partida,
            comparar_jogadores_partida,
            ranking_estatistico_partida,
        ]
        self.memory = MemorySaver()
        self.executor = create_react_agent(
            model=self.llm,
            tools=self.tools,
            checkpointer=self.memory,
            prompt=SYSTEM_PROMPT_AGENT,
        )

    def perguntar(self, match_id: int, pergunta_usuario: str, session_id: str) -> Dict[str, Any]:
        """Executa a pergunta do usuário no contexto de uma partida e retorna a resposta final
        junto com o rastreamento detalhado dos passos ReAct (Actions e Observations).
        """
        config = {"configurable": {"thread_id": session_id}}
        estado_anterior = self.executor.get_state(config)
        qtd_previa = (
            len(estado_anterior.values.get("messages", []))
            if estado_anterior and estado_anterior.values
            else 0
        )

        prompt_contextualizado = f"[Partida ativa: match_id={match_id}]\nPergunta: {pergunta_usuario}"

        resultado = self.executor.invoke(
            {"messages": [HumanMessage(content=prompt_contextualizado)]},
            config=config,
        )

        mensagens_turno = resultado["messages"][qtd_previa:]
        passos_react: List[Dict[str, str]] = []
        resposta_final = ""

        for msg in mensagens_turno:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for call in msg.tool_calls:
                    passos_react.append(
                        {
                            "etapa": "Action (Ferramenta Acionada)",
                            "ferramenta": call["name"],
                            "detalhe": str(call["args"]),
                        }
                    )
            elif isinstance(msg, ToolMessage):
                passos_react.append(
                    {
                        "etapa": "Observation (Retorno da Ferramenta)",
                        "ferramenta": msg.name or "ferramenta",
                        "detalhe": str(msg.content),
                    }
                )
            elif isinstance(msg, AIMessage) and msg.content:
                if isinstance(msg.content, list):
                    resposta_final = "".join(
                        b.get("text", "") for b in msg.content if isinstance(b, dict)
                    )
                else:
                    resposta_final = str(msg.content)

        return {
            "resposta": resposta_final,
            "passos_react": passos_react,
        }