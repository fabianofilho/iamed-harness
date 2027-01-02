"""Registro de tarefas (`tasks/*.yaml`) testado com arquivos pequenos em tmp_path."""

from __future__ import annotations

from pathlib import Path

import pytest

from iamed_harness.registry import TaskError, get_task, list_tasks
from iamed_harness.schemas import TaskSpec

# Copiado de tasks/mcq_baseline.yaml, com o `name` preenchido por teste.
YAML_BASELINE = """\
name: {name}
description: Linha de base. Uma passada, temperatura zero, dataset autoral em pt-BR.
dataset: data/seed_ptbr.jsonl
prompt: prompts/mcq_answer.j2
grader: exact_choice
sampling:
  repetitions: 1
  temperature: 0.0
  max_tokens: 300
subgroup_fields:
  - especialidade
  - dificuldade
"""

# Mesma forma, adaptado para ser distinguivel da linha de base.
YAML_CALOR = """\
name: mcq_calor
description: Tres repeticoes com temperatura alta, para medir variancia.
dataset: data/seed_ptbr_calor.jsonl
prompt: prompts/mcq_answer.j2
grader: regex
grader_options:
  pattern: "([A-E])"
sampling:
  repetitions: 3
  temperature: 0.7
  max_tokens: 256
subgroup_fields:
  - especialidade
"""


def _escrever(diretorio: Path, nome: str, conteudo: str) -> Path:
    caminho = diretorio / nome
    caminho.write_text(conteudo, encoding="utf-8")
    return caminho


def _duas_tarefas(tmp_path: Path) -> Path:
    """Grava duas tarefas validas, deliberadamente fora da ordem alfabetica."""
    _escrever(tmp_path, "mcq_calor.yaml", YAML_CALOR)
    _escrever(tmp_path, "mcq_baseline.yaml", YAML_BASELINE.format(name="mcq_baseline"))
    return tmp_path


def _baseline_com(substituir: str, por: str) -> str:
    conteudo = YAML_BASELINE.format(name="mcq_baseline")
    assert substituir in conteudo
    return conteudo.replace(substituir, por)


def test_lista_duas_tarefas_validas_em_ordem_alfabetica(tmp_path):
    tarefas = list_tasks(_duas_tarefas(tmp_path))
    assert [t.name for t in tarefas] == ["mcq_baseline", "mcq_calor"]
    assert all(isinstance(t, TaskSpec) for t in tarefas)


def test_tarefa_valida_e_parseada_por_inteiro(tmp_path):
    baseline, calor = list_tasks(_duas_tarefas(tmp_path))
    assert baseline.description.startswith("Linha de base")
    assert baseline.dataset == "data/seed_ptbr.jsonl"
    assert baseline.prompt == "prompts/mcq_answer.j2"
    assert baseline.grader == "exact_choice"
    assert baseline.grader_options == {}
    assert baseline.sampling.repetitions == 1
    assert baseline.sampling.temperature == 0.0
    assert baseline.sampling.max_tokens == 300
    assert baseline.subgroup_fields == ["especialidade", "dificuldade"]
    assert calor.grader == "regex"
    assert calor.grader_options == {"pattern": "([A-E])"}
    assert calor.sampling.repetitions == 3
    assert calor.sampling.temperature == 0.7
    assert calor.sampling.max_tokens == 256
    assert calor.subgroup_fields == ["especialidade"]


def test_diretorio_inexistente_levanta_task_error(tmp_path):
    inexistente = tmp_path / "nao_existe"
    with pytest.raises(TaskError, match="diretorio de tarefas nao encontrado") as exc:
        list_tasks(inexistente)
    assert str(inexistente) in str(exc.value)


def test_diretorio_sem_yaml_levanta_task_error(tmp_path):
    # Ha ate um arquivo .yml, mas o registro so enxerga *.yaml
    _escrever(tmp_path, "leia.yml", "name: ignorado\n")
    with pytest.raises(TaskError, match="nenhuma tarefa em") as exc:
        list_tasks(tmp_path)
    assert str(tmp_path) in str(exc.value)


def test_yaml_quebrado_levanta_task_error_citando_o_arquivo(tmp_path):
    caminho = _escrever(tmp_path, "quebrado.yaml", "name: [sem_fechar\n")
    with pytest.raises(TaskError, match="YAML invalido") as exc:
        list_tasks(tmp_path)
    assert str(caminho) in str(exc.value)


@pytest.mark.parametrize(
    "conteudo", ["- um\n- dois\n", "so um texto\n", ""], ids=["lista", "escalar", "vazio"]
)
def test_topo_que_nao_e_mapeamento_levanta_task_error(tmp_path, conteudo):
    caminho = _escrever(tmp_path, "errado.yaml", conteudo)
    with pytest.raises(TaskError, match="esperado um mapeamento no topo") as exc:
        list_tasks(tmp_path)
    assert str(caminho) in str(exc.value)


@pytest.mark.parametrize(
    ("substituir", "por", "campo"),
    [
        (
            "grader: exact_choice\n",
            "grader: exact_choice\ncampo_desconhecido: sim\n",
            "campo_desconhecido",
        ),
        ("grader: exact_choice", "grader: chute", "grader"),
        ("dataset: data/seed_ptbr.jsonl\n", "", "dataset"),
        ("repetitions: 1", "repetitions: 0", "sampling.repetitions"),
    ],
    ids=["campo-desconhecido", "grader-invalido", "obrigatorio-faltando", "campo-aninhado"],
)
def test_campo_invalido_levanta_task_error_citando_o_arquivo(tmp_path, substituir, por, campo):
    caminho = _escrever(tmp_path, "mcq_baseline.yaml", _baseline_com(substituir, por))
    with pytest.raises(TaskError, match="tarefa invalida") as exc:
        list_tasks(tmp_path)
    mensagem = str(exc.value)
    assert str(caminho) in mensagem
    assert f"{campo}:" in mensagem


def test_name_diferente_do_nome_do_arquivo_levanta_task_error(tmp_path):
    caminho = _escrever(tmp_path, "outro_nome.yaml", YAML_BASELINE.format(name="mcq_baseline"))
    with pytest.raises(TaskError, match="nao bate com o nome do arquivo") as exc:
        list_tasks(tmp_path)
    mensagem = str(exc.value)
    assert str(caminho) in mensagem
    assert "'mcq_baseline'" in mensagem
    assert "'outro_nome'" in mensagem


def test_get_task_devolve_a_tarefa_pedida(tmp_path):
    diretorio = _duas_tarefas(tmp_path)
    # O diretorio tambem pode vir como string
    tarefa = get_task("mcq_calor", str(diretorio))
    assert tarefa.name == "mcq_calor"
    assert tarefa.grader == "regex"
    assert tarefa.sampling.repetitions == 3
    assert get_task("mcq_baseline", diretorio).grader == "exact_choice"


def test_get_task_inexistente_lista_as_disponiveis(tmp_path):
    diretorio = _duas_tarefas(tmp_path)
    with pytest.raises(TaskError) as exc:
        get_task("nao_existe", diretorio)
    mensagem = str(exc.value)
    assert "tarefa 'nao_existe' nao existe" in mensagem
    assert "Disponiveis: mcq_baseline, mcq_calor" in mensagem


def test_get_task_com_arquivo_invalido_levanta_task_error(tmp_path):
    caminho = _escrever(tmp_path, "quebrado.yaml", "name: quebrado\ngrader: chute\n")
    with pytest.raises(TaskError, match="tarefa invalida") as exc:
        get_task("quebrado", tmp_path)
    assert str(caminho) in str(exc.value)


@pytest.mark.parametrize(
    "nome",
    ["../x", "a/b", "a\\b", "..", ".", "a..b", ""],
    ids=[
        "ponto-ponto-barra",
        "barra",
        "barra-invertida",
        "ponto-ponto",
        "ponto",
        "ponto-ponto-no-meio",
        "vazio",
    ],
)
def test_get_task_recusa_nome_com_caminho(tmp_path, nome):
    diretorio = _duas_tarefas(tmp_path)
    with pytest.raises(TaskError, match="nome de tarefa invalido") as exc:
        get_task(nome, diretorio)
    assert repr(nome) in str(exc.value)


def test_get_task_nao_le_yaml_fora_do_diretorio_de_tarefas(tmp_path):
    diretorio = tmp_path / "tasks"
    diretorio.mkdir()
    # YAML valido, mas gravado acima do diretorio de tarefas
    _escrever(tmp_path, "fora.yaml", YAML_BASELINE.format(name="fora"))
    # Sem a trava, tasks/../fora.yaml resolve para esse arquivo e seria lido
    with pytest.raises(TaskError, match="nome de tarefa invalido"):
        get_task("../fora", diretorio)
