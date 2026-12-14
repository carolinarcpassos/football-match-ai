from fastapi import FastAPI, HTTPException
from api.schemas import (
    MatchNarrationRequest,
    MatchNarrationResponse,
    MatchSummaryRequest,
    MatchSummaryResponse,
    PlayerProfileRequest,
    PlayerProfileResponse,
)
from src.data_loader import listar_partidas_disponiveis
from src.llm_services import (
    analisar_perfil_jogador_llm,
    gerar_narracao_personalizada,
    sumarizar_partida_llm,
)
from src.stats_engine import listar_jogadores_partida

app = FastAPI(
    title="FutStats AI — API de Análise de Partidas de Futebol",
    description=(
        "API REST desenvolvida com FastAPI, StatsBombPy e Google Gemini para sumarização de "
        "partidas, geração de perfis de jogadores e narração personalizada."
    ),
    version="1.0.0",
)


@app.get("/", tags=["Status"])
def verificar_status():
    """Healthcheck da API."""
    return {"status": "online", "servico": "FutStats AI FastAPI"}


@app.get("/matches", tags=["Catálogo"])
def obter_partidas_sugeridas():
    """Lista IDs de partidas públicas da StatsBomb prontas para consulta."""
    return {"partidas": listar_partidas_disponiveis()}


@app.get("/matches/{match_id}/players", tags=["Catálogo"])
def obter_jogadores_da_partida(match_id: int):
    """Lista todos os jogadores escalados ou que entraram na partida informada."""
    try:
        jogadores = listar_jogadores_partida(match_id)
        return {"match_id": match_id, "total_jogadores": len(jogadores), "jogadores": jogadores}
    except ValueError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/match_summary", response_model=MatchSummaryResponse, tags=["Análise LLM"])
def endpoint_sumario_partida(payload: MatchSummaryRequest):
    """Identifica os eventos principais da partida e gera uma sumarização textual com LLM."""
    try:
        return sumarizar_partida_llm(payload.match_id)
    except ValueError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    except EnvironmentError as env_err:
        raise HTTPException(status_code=500, detail=str(env_err)) from env_err
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro ao gerar sumarização: {str(exc)}") from exc


@app.post("/player_profile", response_model=PlayerProfileResponse, tags=["Análise LLM"])
def endpoint_perfil_jogador(payload: PlayerProfileRequest):
    """Gera o perfil estatístico detalhado e análise técnica de um jogador na partida."""
    try:
        return analisar_perfil_jogador_llm(payload.match_id, payload.player_name)
    except ValueError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    except EnvironmentError as env_err:
        raise HTTPException(status_code=500, detail=str(env_err)) from env_err
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro ao gerar perfil: {str(exc)}") from exc


@app.post("/match_narration", response_model=MatchNarrationResponse, tags=["Análise LLM"])
def endpoint_narracao_partida(payload: MatchNarrationRequest):
    """Gera uma narração personalizada dos eventos da partida no estilo escolhido."""
    try:
        return gerar_narracao_personalizada(payload.match_id, payload.style)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    except EnvironmentError as env_err:
        raise HTTPException(status_code=500, detail=str(env_err)) from env_err
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro ao gerar narração: {str(exc)}") from exc