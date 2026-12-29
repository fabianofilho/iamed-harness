"""Variância entre repetições conferida contra valores calculados à mão.

Todos os números abaixo foram obtidos com papel e caneta antes de rodar o
código. Se um teste quebrar, o suspeito é a implementação, não o valor esperado.
"""

from __future__ import annotations

import math

import pytest

from iamed_harness.metrics.variance import compute_variance, resposta_modal
from iamed_harness.schemas import Prediction


def _pred(
    item_id: str, repetition: int, choice: str | None, correct: bool | None = None
) -> Prediction:
    """Predição mínima. `choice=None` representa resposta não parseada."""
    falhou = choice is None
    return Prediction(
        item_id=item_id,
        run_id="r",
        repetition=repetition,
        raw_response="{}",
        parsed_choice=choice,
        confidence=None,
        correct=correct,
        latency_ms=1.0,
        error="resposta não parseada" if falhou else None,
    )


def test_unica_repeticao_devolve_none():
    preds = [_pred("q1", 0, "A", True), _pred("q2", 0, "B", False)]
    assert compute_variance(preds) is None


def test_lista_vazia_devolve_none():
    assert compute_variance([]) is None


def test_itens_estaveis_e_instaveis():
    # Três itens, três repetições. A entrada vem embaralhada de propósito.
    #
    #   q1: A, B, B  -> dois rótulos, modal com 2 de 3, instável
    #   q2: C, C, C  -> um rótulo, agreement 3/3, estável
    #   q3: A, B, C  -> empate de três, modal com 1 de 3, instável
    #
    #   flip_rate      = 2 instáveis / 3 itens = 2/3
    #   mean_agreement = (2/3 + 3/3 + 1/3) / 3 = 2/3
    #   itens_instaveis em ordem de id = ["q1", "q3"]
    preds = [
        _pred("q2", 0, "C", True),
        _pred("q3", 2, "C", False),
        _pred("q1", 1, "B", False),
        _pred("q3", 0, "A", True),
        _pred("q1", 2, "B", False),
        _pred("q2", 2, "C", True),
        _pred("q3", 1, "B", False),
        _pred("q1", 0, "A", True),
        _pred("q2", 1, "C", True),
    ]
    m = compute_variance(preds)

    assert m is not None
    assert m.repetitions == 3
    assert m.n_items == 3
    assert m.flip_rate == pytest.approx(2 / 3)
    assert m.mean_agreement == pytest.approx(2 / 3)
    assert m.itens_instaveis == ["q1", "q3"]


def test_acuracia_por_repeticao_e_desvio_padrao_calculados_a_mao():
    # Dois itens (gabaritos A e B), três repetições, entrada fora de ordem.
    #
    #   item a: A, A, B  (erra na repetição 2)
    #   item b: B, A, A  (erra nas repetições 1 e 2)
    #
    #   rep 0: a acerta, b acerta  -> 2/2 = 1.0
    #   rep 1: a acerta, b erra    -> 1/2 = 0.5
    #   rep 2: a erra,   b erra    -> 0/2 = 0.0
    #
    #   média das acurácias = (1.0 + 0.5 + 0.0) / 3 = 0.5
    #   desvios ao quadrado = (0.5)^2 + (0.0)^2 + (-0.5)^2 = 0.5
    #   variância populacional (ddof=0) = 0.5 / 3 = 1/6
    #   desvio-padrão = sqrt(1/6) = 0.408248...
    #   (o desvio amostral, ddof=1, daria sqrt(0.5 / 2) = 0.5)
    #
    # Os dois itens mudam de resposta: flip_rate 1.0 e agreement 2/3 em cada.
    preds = [
        _pred("a", 2, "B", False),
        _pred("b", 2, "A", False),
        _pred("a", 0, "A", True),
        _pred("b", 0, "B", True),
        _pred("a", 1, "A", True),
        _pred("b", 1, "A", False),
    ]
    m = compute_variance(preds)

    assert m is not None
    assert [(r.repetition, r.n) for r in m.accuracy_por_repeticao] == [(0, 2), (1, 2), (2, 2)]
    assert [r.accuracy for r in m.accuracy_por_repeticao] == [1.0, 0.5, 0.0]
    assert m.accuracy_std == pytest.approx(math.sqrt(1 / 6), abs=1e-9)
    assert m.flip_rate == 1.0
    assert m.mean_agreement == pytest.approx(2 / 3)
    assert m.itens_instaveis == ["a", "b"]


def test_predicao_sem_resposta_conta_como_rotulo_proprio():
    # `parsed_choice=None` vira o rótulo "<falha>". Ele não é ignorado (senão q1
    # seria estável) nem vira um rótulo diferente a cada vez (senão o agreement
    # de q2 seria 1/3 em vez de 2/3).
    #
    #   q1: A, <falha>, A        -> dois rótulos, modal com 2 de 3, instável
    #   q2: <falha>, <falha>, A  -> dois rótulos, modal com 2 de 3, instável
    #
    #   flip_rate = 2/2 = 1.0
    #   mean_agreement = (2/3 + 2/3) / 2 = 2/3
    preds = [
        _pred("q1", 0, "A", True),
        _pred("q2", 0, None),
        _pred("q1", 1, None),
        _pred("q2", 1, None),
        _pred("q1", 2, "A", True),
        _pred("q2", 2, "A", True),
    ]
    m = compute_variance(preds)

    assert m is not None
    assert m.itens_instaveis == ["q1", "q2"]
    assert m.flip_rate == 1.0
    assert m.mean_agreement == pytest.approx(2 / 3)


def test_resposta_modal_devolve_a_mais_frequente():
    preds = [
        _pred("q1", 0, "B", True),
        _pred("q1", 1, "A", False),
        _pred("q1", 2, "B", True),
        _pred("q1", 3, "B", True),
    ]
    assert resposta_modal(preds) == "B"


def test_resposta_modal_trata_falta_de_resposta_como_rotulo_proprio():
    preds = [_pred("q1", 0, None), _pred("q1", 1, None), _pred("q1", 2, "A", True)]
    assert resposta_modal(preds) == "<falha>"


def test_resposta_modal_sem_predicoes_levanta_value_error():
    with pytest.raises(ValueError, match="vazia"):
        resposta_modal([])
