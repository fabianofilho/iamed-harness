"""Provedor Anthropic testado sem rede, trocando o cliente do SDK por um objeto falso."""

from __future__ import annotations

from functools import partial

import httpx
import pytest
from anthropic import APIConnectionError, APIStatusError, RateLimitError
from anthropic.types import Message, TextBlock, ToolUseBlock, Usage

from iamed_harness.providers import ProviderError, get_provider
from iamed_harness.providers.anthropic import AnthropicProvider

PROMPT = "Qual a conduta?"
MODELO = "modelo-falso"


class _MessagesFalso:
    """O que `AnthropicProvider.complete` chama: `messages.create`, async."""

    def __init__(self, resposta: Message | None, erro: Exception | None) -> None:
        self._resposta = resposta
        self._erro = erro
        self.chamadas: list[dict[str, object]] = []

    async def create(self, **corpo: object) -> Message:
        self.chamadas.append(corpo)
        if self._erro is not None:
            raise self._erro
        assert self._resposta is not None
        return self._resposta


class _ClienteFalso:
    def __init__(self, resposta: Message | None, erro: Exception | None) -> None:
        self.messages = _MessagesFalso(resposta, erro)


def _provider(
    resposta: Message | None = None, erro: Exception | None = None
) -> tuple[AnthropicProvider, _ClienteFalso]:
    """Provider com o cliente do SDK ja trocado. O cliente real nunca e criado."""
    assert (resposta is None) != (erro is None), "passe resposta ou erro, nunca os dois"
    provider = AnthropicProvider(api_key="chave-de-teste")
    cliente = _ClienteFalso(resposta=resposta, erro=erro)
    provider._cliente = cliente  # type: ignore[assignment]
    return provider, cliente


def _texto(texto: str) -> TextBlock:
    return TextBlock(type="text", text=texto)


def _ferramenta() -> ToolUseBlock:
    return ToolUseBlock(type="tool_use", id="ferramenta_1", name="buscar", input={"q": "x"})


def _mensagem(*blocos: TextBlock | ToolUseBlock) -> Message:
    return Message(
        id="msg_teste",
        content=list(blocos),
        model=MODELO,
        role="assistant",
        stop_reason="end_turn",
        stop_sequence=None,
        type="message",
        usage=Usage(input_tokens=3, output_tokens=2),
    )


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://api.anthropic.invalid/v1/messages")


def _response(status: int) -> httpx.Response:
    return httpx.Response(status, request=_request())


def _rate_limit() -> RateLimitError:
    return RateLimitError("lento demais", response=_response(429), body={"type": "error"})


def _conexao() -> APIConnectionError:
    return APIConnectionError(request=_request())


def _status(status: int) -> APIStatusError:
    return APIStatusError("falhou", response=_response(status), body={"type": "error"})


async def _completar(provider: AnthropicProvider) -> str:
    return await provider.complete(PROMPT, model=MODELO, temperature=0.25, max_tokens=64, variant=0)


def test_sem_chave_levanta_provider_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        AnthropicProvider()


def test_chave_vazia_no_ambiente_conta_como_sem_chave(monkeypatch):
    # .env copiado do .env.example chega com a variavel definida e vazia
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        AnthropicProvider()


def test_chave_pelo_argumento(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    provider = AnthropicProvider(api_key="chave-argumento")
    assert provider._api_key == "chave-argumento"


def test_chave_pelo_ambiente(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "chave-ambiente")
    provider = AnthropicProvider()
    assert provider._api_key == "chave-ambiente"


def test_argumento_vence_o_ambiente(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "chave-ambiente")
    provider = AnthropicProvider(api_key="chave-argumento")
    assert provider._api_key == "chave-argumento"


def test_cliente_do_sdk_e_criado_sob_demanda_com_a_chave(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    provider = AnthropicProvider(api_key="chave-argumento")
    # Nada e criado no __init__: o cliente so aparece na primeira chamada
    assert provider._cliente is None
    # Montar o objeto do SDK nao dispara requisicao alguma
    cliente = provider._get_cliente()
    assert cliente.api_key == "chave-argumento"
    assert provider._get_cliente() is cliente


def test_fabrica_sem_chave_levanta_provider_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        get_provider("anthropic")


def test_fabrica_com_chave_devolve_o_provedor_anthropic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "chave-ambiente")
    provider = get_provider("anthropic")
    assert isinstance(provider, AnthropicProvider)
    assert provider.name == "anthropic"


async def test_complete_devolve_o_texto_da_resposta():
    provider, _ = _provider(resposta=_mensagem(_texto('{"answer": "B", "confidence": 90}')))
    assert await _completar(provider) == '{"answer": "B", "confidence": 90}'


async def test_complete_junta_blocos_de_texto_e_ignora_os_de_outro_tipo():
    provider, _ = _provider(resposta=_mensagem(_texto("Resposta: "), _ferramenta(), _texto("B")))
    assert await _completar(provider) == "Resposta: B"


@pytest.mark.parametrize("blocos", [[_ferramenta()], []], ids=["so-ferramenta", "sem-blocos"])
async def test_resposta_sem_bloco_de_texto_e_erro_nao_retentavel(blocos):
    provider, _ = _provider(resposta=_mensagem(*blocos))
    with pytest.raises(ProviderError, match="sem bloco de texto") as exc:
        await _completar(provider)
    assert exc.value.retryable is False


@pytest.mark.parametrize(
    ("fabricar_erro", "fragmento", "retryable"),
    [
        (_rate_limit, "rate limit", True),
        (_conexao, "falha de conexao", True),
        (partial(_status, 500), "erro HTTP 500", True),
        (partial(_status, 400), "erro HTTP 400", False),
    ],
    ids=["rate-limit", "conexao", "http-500", "http-400"],
)
async def test_erro_do_sdk_vira_provider_error_com_retryable(fabricar_erro, fragmento, retryable):
    erro = fabricar_erro()
    provider, _ = _provider(erro=erro)
    with pytest.raises(ProviderError, match=fragmento) as exc:
        await _completar(provider)
    assert exc.value.retryable is retryable
    # A excecao original fica como causa, para quem for depurar
    assert exc.value.__cause__ is erro


async def test_corpo_da_chamada_leva_modelo_tokens_temperatura_e_mensagem():
    provider, cliente = _provider(resposta=_mensagem(_texto("B")))
    await _completar(provider)
    assert len(cliente.messages.chamadas) == 1
    corpo = cliente.messages.chamadas[0]
    assert corpo["model"] == MODELO
    assert corpo["max_tokens"] == 64
    assert corpo["temperature"] == 0.25
    assert corpo["messages"] == [{"role": "user", "content": PROMPT}]
