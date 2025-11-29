from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.callbacks import get_usage_metadata_callback
from typing import Literal

OPENAI_API_KEY = "CHAVE_AQUI"


@tool(parse_docstring=True)
def avaliar_sentimento(texto: str) -> str:
    """Avalia se o conteúdo de uma notícia é positivo ou negativo.

    Use esta ferramenta para analisar o sentimento de notícias ou textos.

    Args:
        texto: O texto da notícia a ser avaliada
    """
    texto_lower = texto.lower()

    palavras_positivas = [
        "sucesso",
        "vitória",
        "conquista",
        "crescimento",
        "melhoria",
        "progresso",
        "avanço",
        "recuperação",
        "lucro",
        "ganho",
        "benefício",
        "inovação",
        "excelente",
        "ótimo",
        "bom",
        "positivo",
        "feliz",
        "alegria",
        "celebração",
    ]

    palavras_negativas = [
        "crise",
        "fracasso",
        "derrota",
        "queda",
        "problema",
        "prejuízo",
        "perda",
        "desastre",
        "tragédia",
        "morte",
        "acidente",
        "violência",
        "crime",
        "corrupção",
        "escândalo",
        "negativo",
        "ruim",
        "péssimo",
        "declínio",
        "recessão",
        "desemprego",
        "falência",
    ]

    score_positivo = sum(1 for palavra in palavras_positivas if palavra in texto_lower)
    score_negativo = sum(1 for palavra in palavras_negativas if palavra in texto_lower)

    total = score_positivo + score_negativo

    if total == 0:
        return f"NEUTRO - Não foi possível determinar o sentimento do texto"

    percentual_positivo = (score_positivo / total) * 100
    percentual_negativo = (score_negativo / total) * 100

    if score_positivo > score_negativo:
        resultado = "POSITIVO"
    elif score_negativo > score_positivo:
        resultado = "NEGATIVO"
    else:
        resultado = "NEUTRO"

    return f"{resultado} - Análise: {percentual_positivo:.1f}% positivo, {percentual_negativo:.1f}% negativo (Score: +{score_positivo} -{score_negativo})"


def criar_agente():
    model = init_chat_model(
        model="gpt-4.1", model_provider="openai", api_key=OPENAI_API_KEY
    )

    busca_web = DuckDuckGoSearchRun()

    agent = create_agent(model=model, tools=[busca_web, avaliar_sentimento])

    return agent


def executar_consulta(pergunta: str):
    agent = criar_agente()

    with get_usage_metadata_callback() as callback:
        resultado = agent.invoke({"messages": [{"role": "user", "content": pergunta}]})

        print("\n\nRESULTADO:")

        mensagens = resultado.get("messages", [])
        if mensagens:
            ultima_mensagem = mensagens[-1]
            print(ultima_mensagem.content)

        print("\n\nTOKENS USADOS:")

        usage_data = callback.usage_metadata
        total_input = 0
        total_output = 0
        total_geral = 0

        for modelo, metricas in usage_data.items():
            input_tokens = metricas.get("input_tokens", 0)
            output_tokens = metricas.get("output_tokens", 0)
            total_tokens = metricas.get("total_tokens", 0)

            total_input += input_tokens
            total_output += output_tokens
            total_geral += total_tokens

            print(f"\n  - Tokens de entrada: {input_tokens}")
            print(f"  - Tokens de saída: {output_tokens}")
            print(f"  - Total: {total_tokens}")


def main():
    while True:
        topico = input(
            "Digite o tópico da notícia ou peça para analisar o sentimento: "
        )

        try:
            executar_consulta("notícias de " + topico)
        except Exception as e:
            print(f"\nErro ao processar consulta: {str(e)}\n")


if __name__ == "__main__":
    main()
