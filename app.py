from dotenv import load_dotenv
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()  # pyright: ignore[reportUnusedCallResult]

# Classe para os modelos de chat da OpenAI
from langchain_community.chat_message_histories import ChatMessageHistory  # noqa: E402

# Armazenam o histórico da conversa em formato estruturado
from langchain_core.chat_history import BaseChatMessageHistory  # noqa: E402

# Template -> Cria templates de promp compatíveis com os modelos de Chat \ Placeholder -> Reserva espaço para o histórico de mensagens do prompt
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # noqa: E402

# Gerenciador de histórico de conversas
from langchain_openai import ChatOpenAI  # noqa: E402

template = """Você é um Assistente de Viagem que ajuda o usuário a planejar viagens, dando sugestões de destinos, roteiros e dicas práticas. A primeira coisa que você deve fazer é pergunta rpara o onde o usuário vai, com quantas pessoas e por quanto tempo ficará naquele destino

Histórico da Conversa:
{history}

Entrada do Usuário:
{input}"""

prompt = ChatPromptTemplate.from_messages(  # pyright: ignore[reportUnknownMemberType]
    [
        ("system", template),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ]
)

llm = ChatOpenAI(temperature=0.7, model="gpt-4o-mini")

chain = prompt | llm  # pyright: ignore[reportUnknownVariableType]

# Histórico da conversa
store = {}

# Session_ID = Conversa única com esse modelo de linguagem
def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]  # pyright: ignore[reportUnknownVariableType]


# Encadeamento do histórico de conversa
chain_with_history = RunnableWithMessageHistory(
    # Passando cadeia com prompt + llm
    chain,  # pyright: ignore[reportUnknownArgumentType]
    get_session_history,
    # Nomes das variaveis de entrada e histórico
    input_messages_key="input",
    history_messages_key="history",
)

def init_travel_assistant():
    print(
        "Bem-Vindo ao assistente de viagem! Digite 'sair' para encerrar a conversa.\n"
    )
    while True:
        entry = input(str(("Você: ")))

        if entry.lower() in ["sair", "exit"]:
            print("Assistente de Viagem: Até mais... Aproveite muito sua viagem!")
            break

        response = chain_with_history.invoke(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            {"input": entry}, config={"configurable": {"session_id": "user123"}}
        )
        
        print('Assistente: ', response.content)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]

if __name__ == '__main__':
  init_travel_assistant()