"""Quebra por subgrupo conferida contra contagens feitas à mão.

Todos os números abaixo foram obtidos com papel e caneta antes de rodar o
código. Se um teste quebrar, o suspeito é a implementação, não o valor esperado.
"""

from __future__ import annotations

from iamed_harness.metrics.subgroup import compute_subgroups
from iamed_harness.schemas import Item, MetadataValue, Prediction


def _item(item_id: str, metadata: dict[str, MetadataValue] | None = None) -> Item:
    return Item(
        id=item_id,
        question="Qual é a conduta?",
        choices={"A": "primeira", "B": "segunda"},
        answer="A",
        metadata=metadata or {},
    )


def _pred(item_id: str, correct: bool | None) -> Prediction:
    """`correct=None` é uma predição que falhou, sem resposta utilizável."""
    escolha = None if correct is None else "A" if correct else "B"
    return Prediction(
        item_id=item_id,
        run_id="r",
        repetition=0,
        raw_response="{}",
        parsed_choice=escolha,
        confidence=None,
        correct=correct,
        latency_ms=1.0,
        error="resposta vazia" if correct is None else None,
    )


def test_um_campo_com_dois_valores():
    # Quatro itens, uma repetição, campo "especialidade". A entrada vem em ordem
    # reversa de propósito, para obrigar a ordenação por valor.
    #
    #   i1 cardio acertou   i2 cardio acertou
    #   i3 neuro  falhou    i4 neuro  errou
    #
    #   cardio: n=2, n_correct=2, n_failed=0, accuracy=2/2=1.0
    #   neuro:  n=2, n_correct=0, n_failed=1, accuracy=0/2=0.0
    items = {
        "i1": _item("i1", {"especialidade": "cardio"}),
        "i2": _item("i2", {"especialidade": "cardio"}),
        "i3": _item("i3", {"especialidade": "neuro"}),
        "i4": _item("i4", {"especialidade": "neuro"}),
    }
    preds = [_pred("i4", False), _pred("i3", None), _pred("i2", True), _pred("i1", True)]
    rows = compute_subgroups(preds, items, ["especialidade"])

    assert [(r.value, r.n, r.n_correct, r.n_failed, r.accuracy) for r in rows] == [
        ("cardio", 2, 2, 0, 1.0),
        ("neuro", 2, 0, 1, 0.0),
    ]


def test_item_sem_o_campo_e_ignorado():
    # i2 não tem metadata e i3 tem metadata sem o campo. Só i1 entra na quebra.
    items = {
        "i1": _item("i1", {"dificuldade": "alta"}),
        "i2": _item("i2"),
        "i3": _item("i3", {"outro": "x"}),
    }
    preds = [_pred("i1", True), _pred("i2", True), _pred("i3", False)]
    rows = compute_subgroups(preds, items, ["dificuldade"])

    assert [(r.value, r.n) for r in rows] == [("alta", 1)]


def test_item_ausente_do_dicionario_e_ignorado():
    # i3 tem predição mas não está em `items`: não entra em nenhum balde.
    items = {
        "i1": _item("i1", {"dificuldade": "alta"}),
        "i2": _item("i2", {"dificuldade": "alta"}),
    }
    preds = [_pred("i1", True), _pred("i2", False), _pred("i3", True)]
    rows = compute_subgroups(preds, items, ["dificuldade"])

    assert [(r.value, r.n, r.n_correct) for r in rows] == [("alta", 2, 1)]


def test_valor_numerico_no_metadata_vira_texto():
    # `str(valor)` é aplicado antes de agrupar: 2024 (int) e "2024" (str) caem no
    # mesmo balde, cuja chave é o texto "2024". Um float vira "7.5".
    items = {
        "i1": _item("i1", {"ano": 2024, "nota": 7.5}),
        "i2": _item("i2", {"ano": "2024", "nota": 7.5}),
    }
    preds = [_pred("i1", True), _pred("i2", False)]
    rows = compute_subgroups(preds, items, ["ano", "nota"])

    assert [(r.field, r.value, r.n) for r in rows] == [("ano", "2024", 2), ("nota", "7.5", 2)]
    assert all(isinstance(r.value, str) for r in rows)


def test_dois_campos_geram_linhas_na_ordem_de_campo_e_de_valor():
    # A ordem dos campos é a da configuração, aqui deliberadamente não alfabética.
    # Dentro de cada campo, os valores vêm ordenados.
    #
    #   dificuldade:   alta (i1), baixa (i2, i3)
    #   especialidade: cardio (i1, i2), neuro (i3)
    items = {
        "i1": _item("i1", {"especialidade": "cardio", "dificuldade": "alta"}),
        "i2": _item("i2", {"especialidade": "cardio", "dificuldade": "baixa"}),
        "i3": _item("i3", {"especialidade": "neuro", "dificuldade": "baixa"}),
    }
    preds = [_pred("i3", True), _pred("i2", True), _pred("i1", True)]
    rows = compute_subgroups(preds, items, ["dificuldade", "especialidade"])

    assert [(r.field, r.value, r.n) for r in rows] == [
        ("dificuldade", "alta", 1),
        ("dificuldade", "baixa", 2),
        ("especialidade", "cardio", 2),
        ("especialidade", "neuro", 1),
    ]


def test_lista_de_predicoes_vazia_devolve_lista_vazia():
    items = {"i1": _item("i1", {"especialidade": "cardio"})}
    assert compute_subgroups([], items, ["especialidade"]) == []


def test_sem_campos_configurados_devolve_lista_vazia():
    items = {"i1": _item("i1", {"especialidade": "cardio"})}
    assert compute_subgroups([_pred("i1", True)], items, []) == []
