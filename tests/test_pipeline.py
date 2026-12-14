import uuid
from fastapi.testclient import TestClient

from api.main import app
from src.llm_services import gerar_narracao_personalizada, sumarizar_partida_llm
from src.react_agent import FootballReActAgent
from src.stats_engine import extrair_eventos_principais, gerar_perfil_jogador


def executar_validacao_completa():
    match_id_teste = 3869685  # Final Copa do Mundo 2022: Argentina x França
    print("=" * 75)
    print(f"1. TESTANDO EXTRAÇÃO STATSBOMBPY (Match ID: {match_id_teste})")
    eventos = extrair_eventos_principais(match_id_teste)
    print(f"Confronto: {eventos['time_a']} x {eventos['time_b']} | Placar: {eventos['placar']}")

    print("\n2. TESTANDO PERFIL DE JOGADOR (Messi)")
    perfil = gerar_perfil_jogador(match_id_teste, "Messi")
    print(perfil)

    print("\n3. TESTANDO ENDPOINTS FASTAPI (TestClient)")
    client = TestClient(app)
    resp_summary = client.post("/match_summary", json={"match_id": match_id_teste})
    print("POST /match_summary -> HTTP", resp_summary.status_code)
    print("Sumário:", resp_summary.json()["sumario"])

    resp_player = client.post(
        "/player_profile", json={"match_id": match_id_teste, "player_name": "Mbappé"}
    )
    print("\nPOST /player_profile -> HTTP", resp_player.status_code)
    print("Parecer Mbappé:", resp_player.json()["analise_tecnica_llm"])

    print("\n4. TESTANDO NARRAÇÃO HUMORÍSTICA")
    narracao = gerar_narracao_personalizada(match_id_teste, estilo="humoristico")
    print(narracao["narracao"])

    print("\n5. TESTANDO AGENTE REACT LANGCHAIN")
    agente = FootballReActAgent()
    sessao = str(uuid.uuid4())
    for pergunta in [
        "Quem deu mais passes na partida?",
        "Qual jogador teve mais finalizações no primeiro tempo?",
    ]:
        print(f"\nPergunta: {pergunta}")
        res = agente.perguntar(match_id=match_id_teste, pergunta_usuario=pergunta, session_id=sessao)
        print("Passos ReAct:", len(res["passos_react"]))
        print("Resposta:", res["resposta"])


if __name__ == "__main__":
    executar_validacao_completa()