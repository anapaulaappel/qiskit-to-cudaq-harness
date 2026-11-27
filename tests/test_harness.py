"""Plumbing tests, without a real model."""
import pytest

import harness.loop as loop
from domains.porting.tools import RUN_PYTHON
from domains.porting.tasks import load
from domains.porting.verifier.verify import verify
from harness.executor import run_python
from harness.tools import Tool, run_call, truncate
from harness.model import ModelConfig, Reply, _calls_in_text


def test_executor_ok_and_error():
    assert run_python("print(1+1)").stdout.strip() == "2"
    r = run_python("raise ValueError('x')")
    assert r.status == "error" and "ValueError" in r.stderr


def test_executor_timeout_and_memory():
    assert run_python("import time; time.sleep(30)", timeout=2).status == "timeout"
    hog = "b=[]\nimport time\nfor i in range(40):\n    b.append(bytearray(100*2**20)); time.sleep(0.05)\n"
    assert run_python(hog, limit_mb=1024).status == "memory"


def test_tool_never_crashes():
    # the messages checked here are protocol text the model reads (Portuguese, see harness/prompts_pt.py)
    f = Tool("add", "add", {"type": "object", "required": ["a", "b"]}, lambda a, b: str(a + b))
    t = {"add": f}
    assert run_call(t, "add", {"a": 1, "b": 2}) == "3"
    assert "não existe" in run_call(t, "subtract", {})
    assert "faltam" in run_call(t, "add", {"a": 1})
    assert "JSON válido" in run_call(t, "add", {"_format_error": "{a:"})
    assert "argumentos inválidos" in run_call(t, "add", {"a": 1, "b": "x"})      # TypeError
    t["div"] = Tool("div", "divide", {"type": "object", "required": ["a"]}, lambda a: str(1 / a))
    assert "ERRO ao executar" in run_call(t, "div", {"a": 0})                    # ZeroDivisionError


def test_truncate_keeps_start_and_end():
    s = truncate("A" * 3000 + "FIM", 100)
    assert s.startswith("A") and s.endswith("FIM") and "omitidos" in s


def test_call_written_in_text_is_recovered():
    txt = 'Vou testar: {"name": "executar_python", "arguments": {"codigo": "print(1)"}}'
    c = _calls_in_text(txt, {"executar_python"})
    assert c and c[0]["arguments"] == {"codigo": "print(1)"}
    assert not _calls_in_text(txt, {"outra"})


@pytest.fixture(scope="module")
def task():
    return load("teste_tamanho", 1)[0]


def test_verifier_accepts_reference_and_rejects_wrong(task):
    assert verify(task, "```python\n" + task["cudaq"] + "```")["correct"]
    wrong = "```python\nimport cudaq\n@cudaq.kernel\ndef kernel():\n    q = cudaq.qvector(%d)\n```" % task["n"]
    n = verify(task, wrong)
    assert n["status"] == "ok" and not n["correct"]
    assert verify(task, "I do not know")["correct"] is False


def test_loop_with_fake_model(task, monkeypatch):
    """Fake model: on turn 1 it asks to run the reference kernel; on turn 2 it answers with it."""
    script = [
        Reply("", [{"id": "c1", "name": "executar_python",
                       "arguments": {"codigo": task["cudaq"] + "\nprint(len(cudaq.get_state(kernel)))"}}],
                 {"role": "assistant", "content": ""}),
        Reply("```python\n" + task["cudaq"] + "```", [], {"role": "assistant", "content": "final"}),
    ]
    monkeypatch.setattr(loop, "chat", lambda m, f, c: script.pop(0))
    r = loop.run_agent("sis", task["prompt"], [RUN_PYTHON], ModelConfig())
    assert r.stop_reason == "final_answer" and r.turns == 2 and r.tool_calls == 1
    output = next(e for e in r.events if e["type"] == "tool")["output"]
    assert "status: ok" in output and str(2 ** task["n"]) in output
    assert verify(task, r.final_answer)["correct"]


def _r(texto="", chamadas=None):
    return Reply(texto, chamadas or [], {"role": "assistant", "content": texto})


def test_forced_answer_at_limit(task, monkeypatch):
    call = [{"id": "c", "name": "executar_python", "arguments": {"codigo": "print(1)"}}]
    script = [_r("", call), _r("", call), _r("```python\n" + task["cudaq"] + "```")]
    seen = []
    def fake(m, f, c):
        seen.append(f)
        return script.pop(0)
    monkeypatch.setattr(loop, "chat", fake)
    cfg = loop.LoopConfig(max_turns=2, force_final_answer=True)
    r = loop.run_agent("s", "t", [RUN_PYTHON], ModelConfig(), cfg)
    assert r.stop_reason == "forced_answer" and seen[-1] is None      # the final request goes without tools
    assert verify(task, r.final_answer)["correct"]


def test_empty_turn_asks_to_continue(monkeypatch):
    script = [_r(""), _r("answer")]
    monkeypatch.setattr(loop, "chat", lambda m, f, c: script.pop(0))
    r = loop.run_agent("s", "t", [RUN_PYTHON], ModelConfig(), loop.LoopConfig(max_empty_turns=1))
    assert r.final_answer == "answer" and any(e.get("action") == "asked_to_continue" for e in r.events)


def test_repetition_warns(monkeypatch):
    call = [{"id": "c", "name": "executar_python", "arguments": {"codigo": "print(1)"}}]
    script = [_r("", call), _r("", call), _r("done")]
    monkeypatch.setattr(loop, "chat", lambda m, f, c: script.pop(0))
    r = loop.run_agent("s", "t", [RUN_PYTHON], ModelConfig(), loop.LoopConfig(detect_repetition=True))
    outputs = [e for e in r.events if e["type"] == "tool"]
    assert not outputs[0]["repeated"] and outputs[1]["repeated"] and "AVISO DO HARNESS" in outputs[1]["output"]


def test_clean_strips_ansi_paths_and_shortens_traceback():
    from harness.tools import clean
    s = "\x1b[1mTraceback (most recent call last):\n" + "\n".join(
        f'  File "/var/folders/70/x/T/tmp1/codigo.py", line {i}' for i in range(20)) + "\nNameError: y"
    out = clean(s)
    assert "\x1b" not in out and "/var/folders" not in out and "omitidas" in out and out.endswith("NameError: y")


def test_verify_tool_levels(task):
    from domains.porting.tools import verify_tool
    empty = "import cudaq\n@cudaq.kernel\ndef kernel():\n    q = cudaq.qvector(%d)\n" % task["n"]
    fid = verify_tool(task, "fidelity").function(codigo=empty)
    binary_msg = verify_tool(task, "binary").function(codigo=empty)
    assert "NÃO PASSOU" in fid and "fidelidade" in fid
    assert "NÃO PASSOU" in binary_msg and "fidelidade" not in binary_msg
    assert verify_tool(task).function(codigo=task["cudaq"]).startswith("PASSOU")


def test_style_split_reference_uses_canonical_circuit():
    style = [t for t in load("teste_estilo") if "qc =" not in t["qiskit"]][0]   # renamed variable
    assert verify(style, style["completion"])["correct"]


def test_transient_error_retries(monkeypatch):
    import harness.model as mod
    failures = {"n": 0}
    def post(cfg, corpo):
        if failures["n"] < 2:
            failures["n"] += 1
            raise mod.TransientError("timed out")
        return {"choices": [{"message": {"content": "ok"}}]}
    monkeypatch.setattr(mod, "_post", post)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    r = mod.chat([{"role": "user", "content": "oi"}], None, mod.ModelConfig(retries=3))
    assert r.text == "ok" and r.retries == 2


def test_truncated_reply_is_not_final(monkeypatch):
    truncated = Reply("", [], {"role": "assistant", "content": ""}, finish_reason="length")
    script = [truncated, _r("```python\nimport cudaq\n```")]
    monkeypatch.setattr(loop, "chat", lambda m, f, c: script.pop(0))
    r = loop.run_agent("s", "t", [RUN_PYTHON], ModelConfig(), loop.LoopConfig())
    assert r.stop_reason == "final_answer" and "```" in r.final_answer
    assert any(e.get("action") == "truncated_answer" for e in r.events)


def test_tools_in_prompt_mode_converts_history():
    from harness.model import _to_text_mode
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "T"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function",
             "function": {"name": "executar_python", "arguments": '{"codigo": "print(1)"}'}}]},
            {"role": "tool", "tool_call_id": "c", "content": "status: ok"}]
    out = _to_text_mode(msgs, [RUN_PYTHON.to_api()])
    assert "executar_python" in out[0]["content"] and '"name"' in out[0]["content"]
    assert out[2] == {"role": "assistant", "content": '{"name": "executar_python", "arguments": {"codigo": "print(1)"}}'}
    assert out[3]["role"] == "user" and "status: ok" in out[3]["content"]
    assert all("tool_calls" not in m for m in out)


def test_automatic_final_answer_check(monkeypatch):
    script = [_r("```python\nwrong\n```"), _r("```python\nright\n```")]
    monkeypatch.setattr(loop, "chat", lambda m, f, c: script.pop(0))
    cfg = loop.LoopConfig(check_answer=lambda resp: ("right" in resp, "NÃO PASSOU: estado diferente"))
    r = loop.run_agent("s", "t", [], ModelConfig(), cfg)
    assert "right" in r.final_answer and r.turns == 2
    actions = [e for e in r.events if e.get("action") == "checked_answer"]
    assert [a["passed"] for a in actions] == [False, True]


def test_hard_tasks_load_statement_and_verify_reference():
    hard = load("teste_converter_hard", 2)
    assert all("prompt" in t and "args" in t for t in hard)
    t = hard[0]
    n = verify(t, "```python\n" + t["cudaq"] + "```")
    assert n["correct"] and len(n["fidelities"]) == len(t["args"])
    no_params = "```python\nimport cudaq\n@cudaq.kernel\ndef kernel():\n    q = cudaq.qvector(3)\n```"
    assert verify(t, no_params)["status"] == "wrong_signature"
    q = load("teste_qedc", 1)[0]                     # QED-C has no reference CUDA-Q kernel
    from domains.porting.verifier.verify import reference_state
    psi = reference_state(q)
    assert "prompt" in q and len(psi) == 2 ** q["n"]
    empty = "```python\nimport cudaq\n@cudaq.kernel\ndef kernel():\n    q = cudaq.qvector(%d)\n```" % q["n"]
    assert verify(q, empty)["status"] == "ok" and not verify(q, empty)["correct"]


def test_require_tool_before_answer(monkeypatch):
    call = [{"id": "c", "name": "verificar_kernel", "arguments": {"codigo": "x"}}]
    script = [_r("answer without verifying"), _r("", call), _r("final answer")]
    monkeypatch.setattr(loop, "chat", lambda m, f, c: script.pop(0))
    fake_tool = Tool("verificar_kernel", "v", {"type": "object", "required": ["codigo"]}, lambda codigo: "PASSOU")
    r = loop.run_agent("s", "t", [fake_tool], ModelConfig(), loop.LoopConfig(require_tool="verificar_kernel"))
    assert r.final_answer == "final answer" and any(e.get("action") == "required_tool" for e in r.events)


def test_weak_verifier_does_not_reveal_state(task):
    from domains.porting.tools import verify_tool
    empty = "import cudaq\n@cudaq.kernel\ndef kernel():\n    q = cudaq.qvector(%d)\n" % task["n"]
    msg = verify_tool(task, "compile").function(codigo=empty)
    assert "compila e roda" in msg and "PASSOU" not in msg and "fidelidade" not in msg
    assert "não roda" in verify_tool(task, "compile").function(codigo="import cudaq\nx = (")


def test_pythonic_call_in_text_is_recovered():
    from harness.model import _pythonic_calls
    params = {"executar_python": ["codigo"], "verificar_kernel": ["codigo"]}
    c = _pythonic_calls('[executar_python("print(1)")]', params)
    assert c and c[0]["name"] == "executar_python" and c[0]["arguments"] == {"codigo": "print(1)"}
    c = _pythonic_calls('Let me check. [verificar_kernel(codigo="import cudaq\\nx = (1)")]', params)
    assert c and c[0]["arguments"] == {"codigo": "import cudaq\nx = (1)"}
    assert not _pythonic_calls("The kernel uses x(q[0]) and executar_python is a tool.", params)
    assert not _pythonic_calls("[outra(1)]", params)
