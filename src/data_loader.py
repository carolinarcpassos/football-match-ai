from functools import lru_cache
from typing import Dict, List
import pandas as pd
from statsbombpy import sb

# Catálogo de partidas públicas verificadas da StatsBomb Open Data
PARTIDAS_SUGERIDAS: Dict[int, str] = {
    3869685: "Copa do Mundo 2022 (Final) — Argentina 3 x 3 França (Pên. 4-2)",
    3869519: "Copa do Mundo 2022 (Semifinal) — Argentina 3 x 0 Croácia",
    3869552: "Copa do Mundo 2022 (Semifinal) — França 2 x 0 Marrocos",
    3869321: "Copa do Mundo 2022 (Quartas) — Holanda 2 x 2 Argentina (Pên. 3-4)",
    3750201: "Champions League 2018/19 (Final) — Tottenham 0 x 2 Liverpool",
    18245: "Champions League 2017/18 (Final) — Real Madrid 3 x 1 Liverpool",
}


def listar_partidas_disponiveis() -> List[Dict[str, object]]:
    """Retorna a lista de partidas sugeridas com ID e descrição do confronto."""
    return [
        {"match_id": mid, "descricao": desc}
        for mid, desc in PARTIDAS_SUGERIDAS.items()
    ]


@lru_cache(maxsize=16)
def obter_dados_brutos_partida(match_id: int) -> pd.DataFrame:
    """Recebe o ID de uma partida e retorna o DataFrame bruto de eventos via StatsBombPy.
    Utiliza cache em memória para acelerar consultas subsequentes na mesma partida.
    """
    if not isinstance(match_id, int) or match_id <= 0:
        raise ValueError("O ID da partida (match_id) deve ser um número inteiro positivo.")

    try:
        eventos_df = sb.events(match_id=match_id)
    except Exception as exc:
        raise RuntimeError(
            f"Não foi possível obter os dados da partida {match_id} na API StatsBomb: {str(exc)}"
        ) from exc

    if eventos_df is None or eventos_df.empty:
        raise ValueError(f"Nenhum evento encontrado para a partida ID {match_id}.")

    return eventos_df