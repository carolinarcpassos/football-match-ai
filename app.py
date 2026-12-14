import uuid
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import PARTIDAS_SUGERIDAS, obter_dados_brutos_partida
from src.llm_services import (
    analisar_perfil_jogador_llm,
    gerar_narracao_personalizada,
    sumarizar_partida_llm,
)
from src.react_agent import FootballReActAgent
from src.stats_engine import (
    extrair_eventos_principais,
    gerar_perfil_jogador,
    gerar_ranking_jogadores_partida,
    listar_jogadores_partida,
)

# Dicionários de tradução da taxonomia oficial StatsBomb para Português
TRADUCAO_EVENTOS = {
    "50/50": "Disputa 50/50",
    "Bad Behaviour": "Mau Comportamento",
    "Ball Receipt*": "Recepção de Bola",
    "Ball Recovery": "Recuperação de Bola",
    "Block": "Bloqueio",
    "Carry": "Condução de Bola",
    "Clearance": "Corte / Rebatida",
    "Dispossessed": "Desarmado (Perda de Posse)",
    "Dribble": "Drible",
    "Dribbled Past": "Driblado",
    "Duel": "Duelo",
    "Error": "Erro",
    "Foul Committed": "Falta Cometida",
    "Foul Won": "Falta Sofrida",
    "Goal Keeper": "Ação do Goleiro",
    "Half End": "Fim de Período",
    "Half Start": "Início de Período",
    "Injury Stoppage": "Parada por Lesão",
    "Interception": "Interceptação",
    "Miscontrol": "Domínio Errado",
    "Offside": "Impedimento",
    "Own Goal Against": "Gol Contra (Sofrido)",
    "Own Goal For": "Gol Contra (A Favor)",
    "Pass": "Passe",
    "Player Off": "Saída de Jogador",
    "Player On": "Entrada de Jogador",
    "Pressure": "Pressão",
    "Referee Ball-Drop": "Bola ao Chão",
    "Shield": "Proteção de Bola",
    "Shot": "Finalização",
    "Starting XI": "Escalação Inicial",
    "Substitution": "Substituição",
    "Tactical Shift": "Alteração Tática",
}

TRADUCAO_DESFECHOS = {
    "Goal": "Gol",
    "Saved": "Defendida",
    "Saved to Post": "Defendida na Trave",
    "Saved Off Target": "Defendida (Fora)",
    "Off T": "Para Fora",
    "Blocked": "Bloqueada",
    "Wayward": "Sem Direção",
    "Post": "Na Trave",
    "Incomplete": "Incompleto",
    "Out": "Saiu pela Linha",
    "Pass Offside": "Impedimento",
    "Unknown": "Desconhecido",
    "Injury Clearance": "Parada por Lesão",
}

TRADUCAO_CARTOES = {
    "Yellow Card": "Cartão Amarelo",
    "Second Yellow": "Segundo Cartão Amarelo",
    "Red Card": "Cartão Vermelho",
}

# Mapeamento de seleções (nomes retornados pela StatsBomb) para códigos ISO de bandeiras
BANDEIRAS_ISO = {
    "Argentina": "ar",
    "Australia": "au",
    "Austria": "at",
    "Belgium": "be",
    "Bolivia": "bo",
    "Brazil": "br",
    "Cameroon": "cm",
    "Canada": "ca",
    "Chile": "cl",
    "Colombia": "co",
    "Costa Rica": "cr",
    "Croatia": "hr",
    "Czech Republic": "cz",
    "Denmark": "dk",
    "Ecuador": "ec",
    "England": "gb-eng",
    "France": "fr",
    "Germany": "de",
    "Ghana": "gh",
    "Hungary": "hu",
    "Iran": "ir",
    "Italy": "it",
    "Japan": "jp",
    "Mexico": "mx",
    "Morocco": "ma",
    "Netherlands": "nl",
    "Paraguay": "py",
    "Peru": "pe",
    "Poland": "pl",
    "Portugal": "pt",
    "Qatar": "qa",
    "Saudi Arabia": "sa",
    "Scotland": "gb-sct",
    "Senegal": "sn",
    "Serbia": "rs",
    "South Korea": "kr",
    "Spain": "es",
    "Sweden": "se",
    "Switzerland": "ch",
    "Tunisia": "tn",
    "Turkey": "tr",
    "Ukraine": "ua",
    "United States": "us",
    "Uruguay": "uy",
    "Venezuela": "ve",
    "Wales": "gb-wls",
}


def renderizar_time_com_bandeira(nome_time: str, alinhar_direita: bool = False) -> None:
    """Exibe o nome da equipe acompanhado da bandeira oficial (seleções) ou escudo (clubes)."""
    iso = BANDEIRAS_ISO.get(nome_time)
    justify = "flex-end" if alinhar_direita else "flex-start"

    if iso:
        url_bandeira = f"https://flagcdn.com/w80/{iso}.png"
        img_html = (
            f'<img src="{url_bandeira}" width="46" '
            f'style="border-radius: 4px; box-shadow: 0 1px 4px rgba(0,0,0,0.5);">'
        )
        conteudo = (
            f'<h3 style="margin: 0;">{nome_time}</h3>{img_html}'
            if alinhar_direita
            else f'{img_html}<h3 style="margin: 0;">{nome_time}</h3>'
        )
        st.markdown(
            f'<div style="display: flex; align-items: center; justify-content: {justify}; gap: 14px; padding-top: 8px;">'
            f"{conteudo}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<h3 style="text-align: {"right" if alinhar_direita else "left"}; margin: 0; padding-top: 8px;">'
            f"🛡️ {nome_time}</h3>",
            unsafe_allow_html=True,
        )


st.set_page_config(
    page_title="FutStats AI — Análise de Partidas de Futebol",
    page_icon="⚽",
    layout="wide",
)

st.title("⚽ FutStats AI — Análise Inteligente de Partidas de Futebol")
st.caption("Dados oficiais StatsBombPy + Google Gemini + Agente ReAct LangChain")

# Barra lateral: Seleção da partida por catálogo ou ID direto
with st.sidebar:
    st.header("🏟️ Seleção da Partida")
    modo_selecao = st.radio(
        "Como deseja selecionar a partida?",
        ["Catálogo StatsBomb", "Digitar Match ID manualmente"],
    )

    if modo_selecao == "Catálogo StatsBomb":
        match_id = st.selectbox(
            "Escolha uma partida:",
            options=list(PARTIDAS_SUGERIDAS.keys()),
            format_func=lambda mid: f"{mid} — {PARTIDAS_SUGERIDAS[mid]}",
        )
    else:
        match_id = int(
            st.number_input("Informe o Match ID (StatsBomb):", min_value=1, value=3869685, step=1)
        )

    st.divider()
    st.markdown(
        "**Funcionalidades Integradas:**\n"
        "- Sumarização descritiva via LLM\n"
        "- Narração (Formal, Humorística, Técnica)\n"
        "- Explorador dinâmico de eventos\n"
        "- Perfil e comparação gráfica de atletas\n"
        "- Agente ReAct conversacional"
    )

# Carregamento inicial dos dados básicos da partida selecionada
try:
    resumo_basico = extrair_eventos_principais(match_id)
    jogadores_partida = listar_jogadores_partida(match_id)
    df_bruto = obter_dados_brutos_partida(match_id)
except Exception as exc:
    st.error(f"Erro ao carregar a partida {match_id}: {str(exc)}")
    st.stop()

time_a = resumo_basico["time_a"]
time_b = resumo_basico["time_b"]
placar = resumo_basico["placar"]

# Cabeçalho visual com placar e bandeiras oficiais
col_a, col_placar, col_b = st.columns([2, 1, 2])
with col_a:
    renderizar_time_com_bandeira(time_a, alinhar_direita=False)
with col_placar:
    subtitulo_pen = ""
    if resumo_basico["houve_penaltis"]:
        pen = resumo_basico["placar_penaltis"]
        subtitulo_pen = (
            f"<p style='margin: 0; color: #aaa; font-style: italic;'>"
            f"(Pênaltis: {pen[time_a]} x {pen[time_b]})</p>"
        )
    st.markdown(
        f"<div style='text-align: center;'>"
        f"<h2 style='margin: 0;'>{placar[time_a]} x {placar[time_b]}</h2>"
        f"{subtitulo_pen}</div>",
        unsafe_allow_html=True,
    )
with col_b:
    renderizar_time_com_bandeira(time_b, alinhar_direita=True)

st.divider()

# Abas principais da aplicação
aba_resumo, aba_eventos, aba_jogadores, aba_agente = st.tabs(
    [
        "📝 Sumarização & Narração",
        "🔍 Explorador de Eventos",
        "📊 Perfil & Comparação de Jogadores",
        "🤖 Agente ReAct (LangChain)",
    ]
)

# -------------------------------------------------------------------------
# ABA 1: SUMARIZAÇÃO E NARRAÇÃO PERSONALIZADA (DISPOSIÇÃO VERTICAL)
# -------------------------------------------------------------------------
with aba_resumo:
    st.subheader("📝 Resumo Descritivo da Partida (LLM)")
    if st.button("✨ Gerar Sumarização da Partida", use_container_width=True):
        with st.spinner("Analisando eventos e gerando resumo..."):
            try:
                dados_sumario = sumarizar_partida_llm(match_id)
                st.success(dados_sumario["sumario"])
            except Exception as exc:
                st.error(str(exc))

    st.divider()

    st.subheader("🎙️ Narração Personalizada")
    estilo_escolhido = st.selectbox(
        "Escolha o estilo de narração:",
        options=["formal", "humoristico", "tecnico"],
        format_func=lambda e: {
            "formal": "🎙️ Formal (Jornalístico e Objetivo)",
            "humoristico": "😂 Humorístico (Descontraído e Criativo)",
            "tecnico": "📐 Técnico (Análise Tática Detalhada)",
        }[e],
    )
    if st.button("🎬 Gerar Narração", use_container_width=True):
        with st.spinner(f"Gerando narração no estilo {estilo_escolhido}..."):
            try:
                dados_narracao = gerar_narracao_personalizada(match_id, estilo_escolhido)
                st.info(dados_narracao["narracao"])
            except Exception as exc:
                st.error(str(exc))

    st.divider()

    st.subheader("⚽ Gols Registrados (Tempo Regulamentar / Prorrogação)")
    if resumo_basico["gols"]:
        df_gols = pd.DataFrame(resumo_basico["gols"]).rename(
            columns={
                "minuto": "Minuto",
                "periodo": "Período",
                "equipe": "Equipe",
                "jogador": "Jogador",
                "tipo_gol": "Tipo de Gol",
            }
        )
        st.dataframe(df_gols, use_container_width=True, hide_index=True)
    else:
        st.info("Nenhum gol marcado no tempo regulamentar.")

    st.divider()

    st.subheader("🟨🟥 Cartões Disciplinares")
    if resumo_basico["cartoes"]:
        df_cartoes = pd.DataFrame(resumo_basico["cartoes"])
        df_cartoes["cartao"] = df_cartoes["cartao"].map(
            lambda c: TRADUCAO_CARTOES.get(c, c)
        )
        df_cartoes = df_cartoes.rename(
            columns={
                "minuto": "Minuto",
                "periodo": "Período",
                "equipe": "Equipe",
                "jogador": "Jogador",
                "cartao": "Cartão",
            }
        )
        st.dataframe(df_cartoes, use_container_width=True, hide_index=True)
    else:
        st.info("Nenhum cartão registrado nesta partida.")

# -------------------------------------------------------------------------
# ABA 2: EXPLORADOR DE EVENTOS COM FILTROS AVANÇADOS (EM PORTUGUÊS)
# -------------------------------------------------------------------------
with aba_eventos:
    st.subheader("Filtros Dinâmicos de Eventos da Partida")
    f_col1, f_col2, f_col3 = st.columns(3)

    df_eventos_pt = df_bruto.copy()
    df_eventos_pt["tipo_pt"] = df_eventos_pt["type"].map(
        lambda t: TRADUCAO_EVENTOS.get(t, t) if pd.notna(t) else "Outro"
    )

    with f_col1:
        filtro_equipe = st.selectbox("Equipe:", ["Todas", time_a, time_b])
    with f_col2:
        tipos_disponiveis = ["Todos"] + sorted(df_eventos_pt["tipo_pt"].dropna().unique().tolist())
        filtro_tipo = st.selectbox("Tipo de Evento:", tipos_disponiveis)
    with f_col3:
        filtro_periodo = st.selectbox(
            "Período:",
            ["Todos", "1º Tempo (1)", "2º Tempo (2)", "Prorrogação (3-4)", "Pênaltis (5)"],
        )

    if filtro_equipe != "Todas":
        df_eventos_pt = df_eventos_pt[df_eventos_pt["team"] == filtro_equipe]
    if filtro_tipo != "Todos":
        df_eventos_pt = df_eventos_pt[df_eventos_pt["tipo_pt"] == filtro_tipo]
    if filtro_periodo == "1º Tempo (1)":
        df_eventos_pt = df_eventos_pt[df_eventos_pt["period"] == 1]
    elif filtro_periodo == "2º Tempo (2)":
        df_eventos_pt = df_eventos_pt[df_eventos_pt["period"] == 2]
    elif filtro_periodo == "Prorrogação (3-4)":
        df_eventos_pt = df_eventos_pt[df_eventos_pt["period"].isin([3, 4])]
    elif filtro_periodo == "Pênaltis (5)":
        df_eventos_pt = df_eventos_pt[df_eventos_pt["period"] == 5]

    st.metric("Total de Eventos Filtrados", len(df_eventos_pt))

    if "shot_outcome" in df_eventos_pt.columns:
        df_eventos_pt["shot_outcome"] = df_eventos_pt["shot_outcome"].map(
            lambda x: TRADUCAO_DESFECHOS.get(x, x) if pd.notna(x) else "-"
        )
    if "pass_outcome" in df_eventos_pt.columns:
        df_eventos_pt["pass_outcome"] = df_eventos_pt["pass_outcome"].map(
            lambda x: TRADUCAO_DESFECHOS.get(x, x) if pd.notna(x) else "Completo"
        )

    colunas_exibir = [
        c
        for c in ["minute", "second", "period", "team", "player", "tipo_pt", "shot_outcome", "pass_outcome"]
        if c in df_eventos_pt.columns
    ]
    df_exibicao = df_eventos_pt[colunas_exibir].head(200).rename(
        columns={
            "minute": "Minuto",
            "second": "Segundo",
            "period": "Período",
            "team": "Equipe",
            "player": "Jogador",
            "tipo_pt": "Tipo de Evento",
            "shot_outcome": "Desfecho Finalização",
            "pass_outcome": "Desfecho Passe",
        }
    )
    st.dataframe(df_exibicao, use_container_width=True, hide_index=True)

# -------------------------------------------------------------------------
# ABA 3: PERFIL INDIVIDUAL E COMPARAÇÃO GRÁFICA ENTRE JOGADORES
# -------------------------------------------------------------------------
with aba_jogadores:
    st.subheader("Perfil Detalhado de Jogador")
    jogador_selecionado = st.selectbox("Selecione o atleta:", jogadores_partida, index=0)
    gerar_parecer_ia = st.checkbox("Incluir parecer técnico via LLM", value=True)

    if st.button("📋 Carregar Perfil do Jogador"):
        with st.spinner("Consolidando estatísticas individuais..."):
            try:
                if gerar_parecer_ia:
                    perfil = analisar_perfil_jogador_llm(match_id, jogador_selecionado)
                    st.info(f"**Parecer Técnico (LLM):** {perfil['analise_tecnica_llm']}")
                else:
                    perfil = gerar_perfil_jogador(match_id, jogador_selecionado)

                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("Minutos", f"{perfil['minutos_jogados']}'")
                m2.metric("Gols / Assist.", f"{perfil['gols']} / {perfil['assistencias']}")
                m3.metric("Passes Certos", f"{perfil['passes_certos']}/{perfil['passes_totais']}")
                m4.metric("Precisão Passe", f"{perfil['precisao_passes_pct']}%")
                m5.metric(
                    "Finalizações (Alvo)",
                    f"{perfil['finalizacoes_totais']} ({perfil['finalizacoes_no_alvo']})",
                )
                m6.metric("Desarmes + Interc.", perfil["desarmes"] + perfil["interceptacoes"])
            except Exception as exc:
                st.error(str(exc))

    st.divider()
    st.subheader("Comparação Direta Entre Dois Jogadores")
    c_col1, c_col2 = st.columns(2)
    with c_col1:
        jog_comp_1 = st.selectbox("Jogador 1:", jogadores_partida, index=0, key="comp1")
    with c_col2:
        idx_default_2 = 1 if len(jogadores_partida) > 1 else 0
        jog_comp_2 = st.selectbox("Jogador 2:", jogadores_partida, index=idx_default_2, key="comp2")

    if st.button("⚔️ Comparar Jogadores"):
        stat_1 = gerar_perfil_jogador(match_id, jog_comp_1)
        stat_2 = gerar_perfil_jogador(match_id, jog_comp_2)

        rotulos_metricas = {
            "minutos_jogados": "Minutos Jogados",
            "gols": "Gols",
            "assistencias": "Assistências",
            "passes_certos": "Passes Certos",
            "finalizacoes_totais": "Finalizações Totais",
            "finalizacoes_no_alvo": "Finalizações no Alvo",
            "desarmes": "Desarmes",
            "interceptacoes": "Interceptações",
        }
        chaves = list(rotulos_metricas.keys())

        df_comp = pd.DataFrame(
            {
                "Métrica": [rotulos_metricas[m] for m in chaves],
                stat_1["jogador"]: [stat_1[m] for m in chaves],
                stat_2["jogador"]: [stat_2[m] for m in chaves],
            }
        )
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

        df_melted = df_comp.melt(id_vars="Métrica", var_name="Jogador", value_name="Valor")
        fig = px.bar(
            df_melted,
            x="Métrica",
            y="Valor",
            color="Jogador",
            barmode="group",
            title=f"Comparativo Estatístico: {stat_1['jogador']} vs {stat_2['jogador']}",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Ranking Geral da Partida (Top 10 por Participação e Passes)")
    df_rank = gerar_ranking_jogadores_partida(match_id).head(10)
    fig_rank = px.bar(
        df_rank,
        x="jogador",
        y="passes_certos",
        color="equipe",
        title="Top 10 Jogadores em Passes Certos na Partida",
        labels={"jogador": "Jogador", "passes_certos": "Passes Certos", "equipe": "Equipe"},
    )
    st.plotly_chart(fig_rank, use_container_width=True)

# -------------------------------------------------------------------------
# ABA 4: AGENTE CONVERSACIONAL REACT (LANGCHAIN + TOOLS)
# -------------------------------------------------------------------------
with aba_agente:
    st.subheader("🤖 Assistente Conversacional ReAct (StatsBomb + LangChain)")
    st.caption(
        "Exemplos de perguntas: *'Quem deu mais passes na partida?'*, "
        "*'Qual jogador teve mais finalizações no primeiro tempo?'* ou "
        "*'Compare Messi e Mbappé nesta partida.'*"
    )

    if "react_agent" not in st.session_state:
        try:
            st.session_state.react_agent = FootballReActAgent()
        except Exception as exc:
            st.error(str(exc))
            st.stop()

    if "chat_session_id" not in st.session_state:
        st.session_state.chat_session_id = str(uuid.uuid4())

    if "chat_historico" not in st.session_state:
        st.session_state.chat_historico = []

    if st.button("🗑️ Limpar Histórico do Agente"):
        st.session_state.chat_session_id = str(uuid.uuid4())
        st.session_state.chat_historico = []
        st.rerun()

    for item in st.session_state.chat_historico:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item.get("passos_react"):
                with st.expander("🔍 Rastrear Raciocínio ReAct (Actions & Observations)"):
                    for passo in item["passos_react"]:
                        st.markdown(f"**{passo['etapa']}** — `{passo['ferramenta']}`")
                        st.code(passo["detalhe"], language="json")

    if pergunta := st.chat_input("Faça uma pergunta estatística sobre a partida selecionada..."):
        st.session_state.chat_historico.append({"role": "user", "content": pergunta})
        with st.chat_message("user"):
            st.markdown(pergunta)

        with st.chat_message("assistant"):
            with st.spinner("Agente ReAct raciocinando e consultando ferramentas..."):
                try:
                    saida = st.session_state.react_agent.perguntar(
                        match_id=match_id,
                        pergunta_usuario=pergunta,
                        session_id=st.session_state.chat_session_id,
                    )
                    st.markdown(saida["resposta"])
                    if saida["passos_react"]:
                        with st.expander("🔍 Rastrear Raciocínio ReAct (Actions & Observations)"):
                            for passo in saida["passos_react"]:
                                st.markdown(f"**{passo['etapa']}** — `{passo['ferramenta']}`")
                                st.code(passo["detalhe"], language="json")

                    st.session_state.chat_historico.append(
                        {
                            "role": "assistant",
                            "content": saida["resposta"],
                            "passos_react": saida["passos_react"],
                        }
                    )
                except Exception as exc:
                    st.error(f"Erro na execução do agente: {str(exc)}")