"""English version of `harness/prompts_pt.py`, for the prompt-language experiment (HARNESS_PROMPT_LANG=en).
Same constants, same placeholders; a test checks that both modules define the same names."""

FINAL_ANSWER_REQUEST = "You have reached the turn limit. Answer now with your best final answer, without calling tools."
CONTINUE_REQUEST = "Your last reply was empty. Continue: call a tool or give the final answer."
TRUNCATED_REQUEST = ("Your last reply was cut off at the token limit before any text. Think less and answer directly: "
                     "call a tool or give the final answer.")
REPETITION_WARNING = ("\n\nHARNESS WARNING: you already ran exactly this code before, with the same result. "
                      "Change your approach.")
REQUIRE_TOOL = "Before giving the final answer, call the tool {tool} with the complete code of your kernel."
ANSWER_FAILED_CHECK = ("The harness checked your final answer and it did not pass.\n{message}\nFix it and answer "
                       "again with the complete kernel.")

TOOL_UNKNOWN = "ERROR: the tool '{name}' does not exist. Available tools: {available}."
TOOL_BAD_JSON = "ERROR: the arguments are not valid JSON: {raw}"
TOOL_MISSING_ARGS = "ERROR: missing required arguments: {missing}."
TOOL_INVALID_ARGS = "ERROR: invalid arguments for '{name}': {error}"
TOOL_RAISED = "ERROR while running '{name}': {kind}: {error}"

CHARS_OMITTED = "\n[... {n} characters omitted ...]\n"
TRACEBACK_LINES_OMITTED = "\n[... {n} traceback lines omitted ...]\n"

TEXT_TOOLS_HEADER = ["", "", "Available tools. To use one, reply ONLY with a JSON object on one line, in the format",
                     '{"name": "<name>", "arguments": {<arguments>}}', "and wait for the result. Tools:"]
TEXT_TOOLS_ITEM = "- {name}: {description} Arguments (JSON Schema): {schema}"
TEXT_TOOL_RESULT = "Tool result:\n{content}"

SCRIPT_FILE = "code.py"
CANDIDATE_FILE = "candidate.py"
