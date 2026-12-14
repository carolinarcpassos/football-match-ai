from typing import Any, Dict, List
import pandas as pd
from src.data_loader import obter_dados_brutos_partida


def extrair_eventos_principais(match_id: int) -> Dict[str, Any]:
    """Identifica equipes, placar regulamentar (períodos 1 a 4), pênaltis (período 5),
    gols, assistências e cartões disciplinares de uma partida.
    """
    df = obter_dados_brutos_partida(match_id)

    equipes = [t for t in df["team"].dropna().unique().tolist()]
    if len(equipes) < 2:
        raise ValueError(f"Dados insuficientes para identificar as duas equipes na partida {match_id}.")

    time_a, time_b = equipes[0], equipes[1]
    placar = {time_a: 0, time_b: 0}
    penaltis = {time_a: 0, time_b: 0}

    gols: List[Dict[str, Any]] = []
    assistencias: List[Dict[str, Any]] = []
    cartoes: List[Dict[str, Any]] = []

    # 1. Identificação de Gols (finalizações com desfecho 'Goal' + gols contra)
    for _, row in df.iterrows():
        tipo = row.get("type")
        periodo = int(row.get("period", 1))
        minuto = int(row.get("minute", 0))
        equipe = row.get("team")
        jogador = row.get("player")

        if tipo == "Shot" and row.get("shot_outcome") == "Goal":
            if periodo <= 4:
                placar[equipe] = placar.get(equipe, 0) + 1
                gols.append(
                    {
                        "minuto": minuto,
                        "periodo": periodo,
                        "equipe": equipe,
                        "jogador": jogador,
                        "tipo_gol": "Normal",
                    }
                )
            elif periodo == 5:
                penaltis[equipe] = penaltis.get(equipe, 0) + 1

        elif tipo == "Own Goal Against":
            # Na modelagem StatsBomb, 'Own Goal Against' pertence ao time que sofreu o gol contra
            adversario = time_b if equipe == time_a else time_a
            if periodo <= 4:
                placar[adversario] = placar.get(adversario, 0) + 1
                gols.append(
                    {
                        "minuto": minuto,
                        "periodo": periodo,
                        "equipe": adversario,
                        "jogador": f"{jogador} (Gol Contra)",
                        "tipo_gol": "Gol Contra",
                    }
                )

        # 2. Assistências para gol
        if tipo == "Pass" and row.get("pass_goal_assist") is True and periodo <= 4:
            assistencias.append(
                {
                    "minuto": minuto,
                    "periodo": periodo,
                    "equipe": equipe,
                    "jogador": jogador,
                }
            )

        # 3. Cartões (em faltas cometidas ou mau comportamento)
        cartao_falta = row.get("foul_committed_card")
        cartao_conduta = row.get("bad_behaviour_card")
        cartao = cartao_falta if pd.notna(cartao_falta) else cartao_conduta
        if pd.notna(cartao):
            cartoes.append(
                {
                    "minuto": minuto,
                    "periodo": periodo,
                    "equipe": equipe,
                    "jogador": jogador,
                    "cartao": str(cartao),
                }
            )

    houve_penaltis = sum(penaltis.values()) > 0

    return {
        "match_id": match_id,
        "time_a": time_a,
        "time_b": time_b,
        "placar": placar,
        "houve_penaltis": houve_penaltis,
        "placar_penaltis": penaltis if houve_penaltis else None,
        "total_eventos_brutos": int(len(df)),
        "gols": gols,
        "assistencias": assistencias,
        "cartoes": cartoes,
    }


def listar_jogadores_partida(match_id: int) -> List[str]:
    """Retorna a lista ordenada de todos os jogadores que participaram da partida."""
    df = obter_dados_brutos_partida(match_id)
    jogadores = sorted(df["player"].dropna().unique().tolist())
    return jogadores


def _calcular_minutos_jogados(df: pd.DataFrame, nome_jogador: str) -> int:
    """Calcula a minutagem aproximada do atleta considerando escalação inicial e substituições."""
    df_tempo_normal = df[df["period"] <= 4]
    minuto_fim_jogo = int(df_tempo_normal["minute"].max()) if not df_tempo_normal.empty else 90
    minuto_fim_jogo = max(90, minuto_fim_jogo)

    titulares = set()
    starting_events = df[df["type"] == "Starting XI"]
    for _, row in starting_events.iterrows():
        tactics = row.get("tactics")
        if isinstance(tactics, dict) and "lineup" in tactics:
            for item in tactics["lineup"]:
                player_info = item.get("player", {})
                if isinstance(player_info, dict) and "name" in player_info:
                    titulares.add(player_info["name"])

    subs = df[df["type"] == "Substitution"]
    minuto_entrada = 0 if nome_jogador in titulares else None
    minuto_saida = minuto_fim_jogo

    for _, row in subs.iterrows():
        minuto_sub = int(row.get("minute", 0))
        if row.get("substitution_replacement") == nome_jogador and minuto_entrada is None:
            minuto_entrada = minuto_sub
        if row.get("player") == nome_jogador:
            minuto_saida = minuto_sub

    if minuto_entrada is None:
        eventos_atleta = df_tempo_normal[df_tempo_normal["player"] == nome_jogador]
        if eventos_atleta.empty:
            return 0
        minuto_entrada = int(eventos_atleta["minute"].min())
        minuto_saida = int(eventos_atleta["minute"].max())

    return max(1, minuto_saida - minuto_entrada)


def gerar_perfil_jogador(match_id: int, nome_jogador: str) -> Dict[str, Any]:
    """Calcula estatísticas individuais detalhadas de um jogador específico na partida."""
    df = obter_dados_brutos_partida(match_id)
    jogadores_validos = listar_jogadores_partida(match_id)

    # Busca flexível (exata ou parcial sem diferenciar maiúsculas/minúsculas)
    alvo_lower = nome_jogador.strip().lower()
    correspondencias = [j for j in jogadores_validos if j.lower() == alvo_lower]
    if not correspondencias:
        correspondencias = [j for j in jogadores_validos if alvo_lower in j.lower()]

    if not correspondencias:
        raise ValueError(
            f"Jogador '{nome_jogador}' não encontrado na partida {match_id}. "
            f"Exemplos disponíveis: {', '.join(jogadores_validos[:8])}..."
        )

    jogador_oficial = correspondencias[0]
    df_jogador = df[(df["player"] == jogador_oficial) & (df["period"] <= 4)]

    equipe = (
        df_jogador["team"].dropna().iloc[0]
        if not df_jogador["team"].dropna().empty
        else "Desconhecida"
    )

    # Passes (na StatsBomb, pass_outcome NaN significa passe completo)
    passes_df = df_jogador[df_jogador["type"] == "Pass"]
    passes_totais = int(len(passes_df))
    passes_certos = int(passes_df["pass_outcome"].isna().sum()) if passes_totais > 0 else 0
    precisao_passe = round((passes_certos / passes_totais) * 100.0, 1) if passes_totais > 0 else 0.0

    # Finalizações e Gols
    shots_df = df_jogador[df_jogador["type"] == "Shot"]
    finalizacoes_totais = int(len(shots_df))
    desfechos_no_alvo = {"Goal", "Saved", "Saved to Post"}
    finalizacoes_no_alvo = (
        int(shots_df["shot_outcome"].isin(desfechos_no_alvo).sum())
        if finalizacoes_totais > 0
        else 0
    )
    gols_marcados = (
        int((shots_df["shot_outcome"] == "Goal").sum()) if finalizacoes_totais > 0 else 0
    )
    assistencias = (
        int((passes_df["pass_goal_assist"] == True).sum())  # noqa: E712
        if "pass_goal_assist" in passes_df.columns and passes_totais > 0
        else 0
    )

    # Desarmes e Interceptações
    duels_df = df_jogador[df_jogador["type"] == "Duel"]
    desarmes = (
        int((duels_df["duel_type"] == "Tackle").sum())
        if "duel_type" in duels_df.columns and not duels_df.empty
        else 0
    )
    interceptacoes = int((df_jogador["type"] == "Interception").sum())
    faltas_cometidas = int((df_jogador["type"] == "Foul Committed").sum())
    minutos_jogados = _calcular_minutos_jogados(df, jogador_oficial)

    return {
        "match_id": match_id,
        "jogador": jogador_oficial,
        "equipe": equipe,
        "minutos_jogados": minutos_jogados,
        "gols": gols_marcados,
        "assistencias": assistencias,
        "passes_totais": passes_totais,
        "passes_certos": passes_certos,
        "precisao_passes_pct": precisao_passe,
        "finalizacoes_totais": finalizacoes_totais,
        "finalizacoes_no_alvo": finalizacoes_no_alvo,
        "desarmes": desarmes,
        "interceptacoes": interceptacoes,
        "faltas_cometidas": faltas_cometidas,
    }


def gerar_ranking_jogadores_partida(match_id: int) -> pd.DataFrame:
    """Gera uma tabela consolidada com as métricas principais de todos os jogadores da partida."""
    jogadores = listar_jogadores_partida(match_id)
    registros = [gerar_perfil_jogador(match_id, jog) for jog in jogadores]
    df_ranking = pd.DataFrame(registros)
    return df_ranking.sort_values(
        by=["gols", "assistencias", "passes_certos", "finalizacoes_totais"],
        ascending=False,
    ).reset_index(drop=True)