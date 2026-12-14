from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class MatchSummaryRequest(BaseModel):
    match_id: int = Field(..., gt=0, description="ID da partida na base StatsBomb", examples=[3869685])


class MatchSummaryResponse(BaseModel):
    match_id: int
    time_a: str
    time_b: str
    placar: Dict[str, int]
    placar_penaltis: Optional[Dict[str, int]] = None
    sumario: str
    eventos_principais: Dict[str, List[Dict[str, Any]]]


class PlayerProfileRequest(BaseModel):
    match_id: int = Field(..., gt=0, description="ID da partida na base StatsBomb", examples=[3869685])
    player_name: str = Field(..., min_length=2, description="Nome completo ou parcial do jogador", examples=["Messi"])


class PlayerProfileResponse(BaseModel):
    match_id: int
    jogador: str
    equipe: str
    minutos_jogados: int
    gols: int
    assistencias: int
    passes_totais: int
    passes_certos: int
    precisao_passes_pct: float
    finalizacoes_totais: int
    finalizacoes_no_alvo: int
    desarmes: int
    interceptacoes: int
    faltas_cometidas: int
    analise_tecnica_llm: str


class MatchNarrationRequest(BaseModel):
    match_id: int = Field(..., gt=0, description="ID da partida na base StatsBomb", examples=[3869685])
    style: Literal["formal", "humoristico", "tecnico"] = Field(
        default="formal",
        description="Estilo de narração desejado: 'formal', 'humoristico' ou 'tecnico'",
    )


class MatchNarrationResponse(BaseModel):
    match_id: int
    estilo: str
    confronto: str
    narracao: str