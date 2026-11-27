"""Every piece of text the harness core sends to the model.

These strings are in Portuguese on purpose: they are part of the experimental protocol that produced the results in
the paper, and translating them would change what the model reads (and therefore the measurements). They are kept
byte-for-byte identical to the measured runs; `tests/test_protocol_text.py` pins them. Everything else in the
repository is in English. Each constant has an English gloss in its comment.
"""

# The turn limit was reached: "answer now with your best final answer, without calling tools."
FINAL_ANSWER_REQUEST = ("Você chegou ao limite de turnos. Responda agora com a sua melhor resposta final, sem chamar "
                        "ferramentas.")
# The last answer was empty: "continue: call a tool or give the final answer."
CONTINUE_REQUEST = ("Sua última resposta veio vazia. Continue: chame uma ferramenta ou dê a resposta final.")
# The last answer hit the token limit before any text: "think less and answer directly."
TRUNCATED_REQUEST = ("Sua última resposta foi cortada no limite de tokens antes de qualquer texto. Pense menos e "
                     "responda de forma direta: chame uma ferramenta ou dê a resposta final.")
# Appended to a tool result when the exact same call was already made: "change your approach."
REPETITION_WARNING = ("\n\nAVISO DO HARNESS: você já executou exatamente este mesmo código antes, com o mesmo "
                      "resultado. Mude a abordagem.")
# "Before giving the final answer, call the tool {tool} with the full code of your kernel."
REQUIRE_TOOL = ("Antes de dar a resposta final, chame a ferramenta {tool} com o código completo do seu kernel.")
# "The harness checked your final answer and it did not pass. {message} Fix it and answer again with the full kernel."
ANSWER_FAILED_CHECK = ("O harness verificou sua resposta final e ela não passou.\n{message}\nCorrija e responda de "
                       "novo com o kernel completo.")

# Tool-call errors returned to the model (a tool never crashes the harness).
TOOL_UNKNOWN = "ERRO: a ferramenta '{name}' não existe. Ferramentas disponíveis: {available}."
TOOL_BAD_JSON = "ERRO: os argumentos não são um JSON válido: {raw}"
TOOL_MISSING_ARGS = "ERRO: faltam argumentos obrigatórios: {missing}."
TOOL_INVALID_ARGS = "ERRO: argumentos inválidos para '{name}': {error}"
TOOL_RAISED = "ERRO ao executar '{name}': {kind}: {error}"

# Markers inserted when long output is shortened ("... N characters omitted ...", "... N traceback lines omitted ...").
CHARS_OMITTED = "\n[... {n} caracteres omitidos ...]\n"
TRACEBACK_LINES_OMITTED = "\n[... {n} linhas do traceback omitidas ...]\n"

# Tools-in-the-prompt mode (servers without native tool calling): instructions appended to the system prompt and
# the prefix of tool results sent back as user messages.
TEXT_TOOLS_HEADER = ["", "", "Ferramentas disponíveis. Para usar uma, responda SOMENTE com um JSON numa linha, no "
                     "formato", '{"name": "<nome>", "arguments": {<argumentos>}}', "e espere o resultado. Ferramentas:"]
TEXT_TOOLS_ITEM = "- {name}: {description} Argumentos (JSON Schema): {schema}"
TEXT_TOOL_RESULT = "Resultado da ferramenta:\n{content}"

# File names that show up in tracebacks the model reads ("code.py", "candidate.py").
SCRIPT_FILE = "codigo.py"
CANDIDATE_FILE = "candidato.py"
