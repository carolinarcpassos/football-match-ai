import json
import os
from typing import Any, Dict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.stats_engine import extrair_eventos_principais, gerar_perfil_jogador

load_dotenv()

ESTILOS_NARRACAO = {
    "formal": (
        "Adote um tom jornalístico formal, objetivo, claro e imparcial, semelhante a uma "
        "crônica esportiva de grande veículo de imprensa."
    ),
    "humoristico": (
        "Adote um tom humorístico, bem-humorado, criativo e descontraído, usando metáforas "
        "divertidas de arquibancada e expressões típicas do futebol brasileiro, sem inventar lances."
    ),
    "tecnico": (
        "Adote um tom altamente técnico e tático de analista de desempenho, destacando "
        "eficiência ofensiva, momentos-chave dos períodos, disciplina tática e impacto dos protagonistas."
    ),
}


def obter_cliente_llm(model_name: str = "gemini-3.5-flash-lite") -> ChatGoogleGenerativeAI:
    """Instancia o cliente LLM do Google Gemini validando a presença da chave de API."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Variável GOOGLE_API_KEY não encontrada. Configure seu arquivo .env na raiz do projeto."
        )
    return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key)


def _extrair_texto_resposta(resposta_ai: Any) -> str:
    """Normaliza o conteúdo textual retornado pelo LangChain/Gemini."""
    conteudo = resposta_ai.content
    if isinstance(conteudo, list):
        return "".join(
            parte.get("text", "") for parte in conteudo if isinstance(parte, dict)
        ).strip()
    return str(conteudo).strip()


def sumarizar_partida_llm(match_id: int) -> Dict[str, Any]:
    """Extrai os eventos principais da partida e gera uma sumarização textual descritiva via LLM."""
    eventos = extrair_eventos_principais(match_id)
    llm = obter_cliente_llm()

    prompt_sistema = (
        "Você é um redator esportivo especializado em futebol. "
        "Com base exclusivamente no JSON de eventos reais da partida fornecido, escreva uma "
        "sumarização clara, fluida e amigável em português (1 a 2 parágrafos curtos), informando "
        "o placar final (incluindo pênaltis, se houver), autores dos gols, assistências e cartões relevantes. "
        "Nunca invente fatos ou nomes fora dos dados."
    )
    prompt_usuario = f"Dados estruturados da partida:\n{json.dumps(eventos, ensure_ascii=False)}"

    resposta = llm.invoke(
        [SystemMessage(content=prompt_sistema), HumanMessage(content=prompt_usuario)]
    )
    texto_sumario = _extrair_texto_resposta(resposta)

    return {
        "match_id": match_id,
        "time_a": eventos["time_a"],
        "time_b": eventos["time_b"],
        "placar": eventos["placar"],
        "placar_penaltis": eventos["placar_penaltis"],
        "sumario": texto_sumario,
        "eventos_principais": {
            "gols": eventos["gols"],
            "assistencias": eventos["assistencias"],
            "cartoes": eventos["cartoes"],
        },
    }


def analisar_perfil_jogador_llm(match_id: int, nome_jogador: str) -> Dict[str, Any]:
    """Combina as estatísticas objetivas do atleta com um parecer analítico gerado pelo LLM."""
    estatisticas = gerar_perfil_jogador(match_id, nome_jogador)
    llm = obter_cliente_llm()

    prompt_sistema = (
        "Você é um analista de desempenho de futebol (scout). "
        "Analise as estatísticas reais do jogador na partida e escreva um parecer técnico conciso "
        "(3 a 4 frases) destacando seus pontos fortes (volume de passes, precisão, poder de fogo "
        "ou contribuição defensiva). Baseie-se estritamente nos números fornecidos."
    )
    prompt_usuario = f"Estatísticas do jogador:\n{json.dumps(estatisticas, ensure_ascii=False)}"

    resposta = llm.invoke(
        [SystemMessage(content=prompt_sistema), HumanMessage(content=prompt_usuario)]
    )
    parecer = _extrair_texto_resposta(resposta)

    return {
        **estatisticas,
        "analise_tecnica_llm": parecer,
    }


def gerar_narracao_personalizada(match_id: int, estilo: str = "formal") -> Dict[str, Any]:
    """Gera uma narrativa personalizada dos eventos da partida no estilo escolhido
    (formal, humoristico ou tecnico).
    """
    chave_estilo = estilo.strip().lower()
    if chave_estilo not in ESTILOS_NARRACAO:
        raise ValueError(
            f"Estilo '{estilo}' inválido. Escolha entre: {', '.join(ESTILOS_NARRACAO.keys())}."
        )

    eventos = extrair_eventos_principais(match_id)
    llm = obter_cliente_llm()

    instrucao_estilo = ESTILOS_NARRACAO[chave_estilo]
    prompt_sistema = (
        f"Você é um narrador/cronista de futebol. {instrucao_estilo}\n"
        "Narre cronologicamente os principais acontecimentos da partida (gols, assistências, "
        "cartões e desfecho) em português, mantendo rigor total aos dados reais fornecidos."
    )
    prompt_usuario = f"Eventos da partida para narração:\n{json.dumps(eventos, ensure_ascii=False)}"

    resposta = llm.invoke(
        [SystemMessage(content=prompt_sistema), HumanMessage(content=prompt_usuario)]
    )
    narracao = _extrair_texto_resposta(resposta)

    return {
        "match_id": match_id,
        "estilo": chave_estilo,
        "confronto": f"{eventos['time_a']} x {eventos['time_b']}",
        "narracao": narracao,
    }