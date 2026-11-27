"""Loads run traces with one English schema, whatever version of the harness wrote them.

Traces recorded before 27 Nov 2026 were written by the Portuguese version of the code: Portuguese keys ("nota",
"parou_por", "eventos"...), Portuguese values ("resposta_final", "erro_compilacao"...) and Portuguese run labels in
the folder names ("tudo", "colaso"...). They are the data behind the paper, so they are not rewritten; `normalize`
translates them on load, and `load` accepts the English label and also finds the folders that use the old one.
The conversation itself (`messages`) is what the model saw and is never translated.

    from experiments.traces import load
    runs = load("nemotron-cascade-2-30b", "full")    # {"<split>/<task id>": trace}
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN_SPLITS = frozenset({"teste_tamanho", "teste_estrutura", "teste_estilo"})

# English run label -> label used in the folder names of the older runs.
LEGACY_LABELS = {
    "ref": "colaso", "ref_exec": "e1cola", "full": "tudo", "full_noverify": "semverif", "full_nostop": "semparada",
    "full_noclean": "semlimpar", "full_noref": "tudosemcola", "full_autocheck": "autotudo", "ref_autocheck": "autocolaso",
    "base_autocheck": "autobase", "full_repeat": "tudorep", "full_binary": "tudobin", "full640": "tudo640",
    "fewshot_full": "fewshottudo", "fewshot_autocheck": "fewshotauto", "full_noqiskit": "tudosemqiskit",
    "full_compile": "tudocompila", "full_require": "exigir", "real_cascade": "cascatareal",
    "real_cascade640": "cascatareal640", "exec": "e1", "stop_clean": "e3e4", "verify": "e2",
}
ENGLISH_LABELS = {v: k for k, v in LEGACY_LABELS.items()}

_TOP = {"tarefa": "task", "conjunto": "split", "nota": "score", "resposta_final": "final_answer",
        "parou_por": "stop_reason", "turnos": "turns", "chamadas_ferramenta": "tool_calls",
        "tokens_entrada": "input_tokens", "tokens_saida": "output_tokens", "segundos": "seconds", "eventos": "events",
        "mensagens": "messages", "primeiro_estagio": "first_stage"}
_SCORE = {"correto": "correct", "fidelidade": "fidelity", "fidelidades": "fidelities", "erro": "error"}
_CONFIG = {"modelo": "model", "sem_ferramentas": "no_tools", "verificar": "verify", "parada": "stopping",
           "limpar": "clean", "cola": "reference", "max_turnos": "max_turns", "autoverificar": "autocheck",
           "exemplos": "examples", "exigir_verificacao": "require_verify"}
_EVENT = {"turno": "turn", "tipo": "type", "erro": "error", "infraestrutura": "infrastructure", "nome": "name",
          "argumentos": "arguments", "repetida": "repeated", "saida": "output", "segundos": "seconds",
          "acao": "action", "mensagem": "message", "passou": "passed", "texto": "text", "chamadas": "calls",
          "formato_recuperado": "recovered_format", "motivo_fim": "finish_reason", "novas_tentativas": "retries",
          "raciocinio_chars": "reasoning_chars", "tokens_entrada": "input_tokens", "tokens_saida": "output_tokens"}
_CALL = {"nome": "name", "argumentos": "arguments"}
_STOP = {"erro_modelo": "model_error", "limite_turnos": "turn_limit", "resposta_final": "final_answer",
         "resposta_forcada": "forced_answer"}
_EVENT_TYPE = {"modelo": "model", "ferramenta": "tool", "erro_modelo": "model_error"}
_ACTION = {"pediu_continuar": "asked_to_continue", "pediu_resposta_final": "asked_for_final_answer",
           "resposta_cortada": "truncated_answer", "verificou_resposta": "checked_answer",
           "exigiu_ferramenta": "required_tool"}
_STATUS = {"erro_sintaxe": "syntax_error", "erro_compilacao": "compile_error", "erro_execucao": "runtime_error",
           "sem_kernel": "no_kernel", "exige_argumentos": "needs_arguments", "assinatura_errada": "wrong_signature",
           "falha_processo": "process_failure", "memoria": "memory"}
_VERIFY_LEVEL = {"binario": "binary", "fidelidade": "fidelity", "compila": "compile"}


def _keys(d: dict, mapping: dict) -> dict:
    return {mapping.get(k, k): v for k, v in d.items()}


def normalize(trace: dict) -> dict:
    """Returns the trace with English keys and values. Traces already in English are returned unchanged."""
    if "nota" not in trace:
        return trace
    t = _keys(trace, _TOP)
    t["stop_reason"] = _STOP.get(t["stop_reason"], t["stop_reason"])
    t["score"] = _keys(t["score"], _SCORE)
    t["score"]["status"] = _STATUS.get(t["score"].get("status"), t["score"].get("status"))
    if t.get("config"):
        t["config"] = _keys(t["config"], _CONFIG)
        t["config"]["verify"] = _VERIFY_LEVEL.get(t["config"].get("verify"), t["config"].get("verify"))
        t["config"].setdefault("language", "pt")
    events = []
    for e in t.get("events", []):
        e = _keys(e, _EVENT)
        e["type"] = _EVENT_TYPE.get(e["type"], e["type"])
        if "action" in e:
            e["action"] = _ACTION.get(e["action"], e["action"])
        if "calls" in e:
            e["calls"] = [_keys(c, _CALL) for c in e["calls"]]
        events.append(e)
    t["events"] = events
    return t


def read(path: str | Path) -> dict:
    return normalize(json.loads(Path(path).read_text()))


def folders(model: str, label: str, root: str | Path = ROOT / "traces") -> list[Path]:
    """Run folders for a model and an English label (also matching the older Portuguese label)."""
    labels = {label, LEGACY_LABELS.get(label, label)}
    return sorted(Path(p) for lab in labels for p in glob.glob(str(Path(root) / f"2026*-{model}-{lab}")))


def load(model: str, label: str, splits=MAIN_SPLITS, root: str | Path = ROOT / "traces",
         keep_model_errors: bool = False) -> dict[str, dict]:
    """{"<split>/<task id>": trace} for every task in the given splits. Later runs of the same task replace earlier
    ones. Runs interrupted by a model or server error are left out (they never count against the agent)."""
    out = {}
    for folder in folders(model, label, root):
        for f in sorted(folder.glob("*.json")):
            t = read(f)
            if t.get("split") in splits and (keep_model_errors or t["stop_reason"] != "model_error"):
                out[t["split"] + "/" + t["task"]] = t
    return out


def label_of(folder: Path) -> str:
    """English label of a run folder (the text after the last "-")."""
    raw = folder.name.split("-")[-1]
    return ENGLISH_LABELS.get(raw, raw)
